"""
Comfyui Attention Selector

Simple attention backend selector for ComfyUI.

Supported backends:
- basic: Basic einsum-based attention
- sub_quad: Sub-quadratic attention (memory efficient)
- split: Split attention (for low VRAM)
- pytorch: PyTorch's scaled_dot_product_attention (SDPA)
- xformers: xFormers memory efficient attention
- sage: SageAttention (latest unified API v1.0.6+, supports HND/NHD layouts, smooth_k)
- flash: Flash Attention (requires flash-attn package)

Note: The old SageAttention APIs (sage_cuda, sage_triton, sage_fp8_*, sage3) have been
deprecated in favor of the unified sageattn() API which automatically selects the optimal
implementation based on your GPU and tensor shapes.
"""

import torch
from comfy.ldm.modules.attention import wrap_attn


# ============================================================================
# Backend availability checks
# ============================================================================

def check_xformers_available():
    try:
        import xformers
        return True
    except ImportError:
        return False


def check_sage_available():
    """Check if SageAttention (latest unified API) is available."""
    try:
        from sageattention import sageattn
        return True
    except ImportError:
        return False


def check_flash_available():
    try:
        from flash_attn import flash_attn_func
        return True
    except ImportError:
        return False


def get_gpu_compute_capability():
    if not torch.cuda.is_available():
        return None
    try:
        device = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device)
        return (props.major, props.minor)
    except:
        return None


def get_available_backends():
    """Get list of all available attention backends."""
    backends = ["basic", "sub_quad", "split", "pytorch"]

    if check_xformers_available():
        backends.append("xformers")

    if check_sage_available():
        backends.append("sage")

    if check_flash_available():
        backends.append("flash")

    return backends


# ============================================================================
# Attention wrappers
# ============================================================================

def get_attention_function(backend):
    """Get the attention function for a backend."""
    from comfy.ldm.modules import attention as comfy_attn

    if backend == "basic":
        return comfy_attn.attention_basic
    elif backend == "sub_quad":
        return comfy_attn.attention_sub_quad
    elif backend == "split":
        return comfy_attn.attention_split
    elif backend == "pytorch":
        return comfy_attn.attention_pytorch
    elif backend == "xformers":
        return comfy_attn.attention_xformers
    elif backend == "sage":
        """SageAttention latest API (v2.x / latest from GitHub)
        
        Supports multiple implementations:
        - sageattn: Auto-selects best implementation based on GPU compute capability
        - sageattn_qk_int8_pv_fp16_cuda: SM80 (A100, A30, A40, RTX30xx)
        - sageattn_qk_int8_pv_fp16_triton: SM86 (RTX30xx laptop, some datacenter GPUs)
        - sageattn_qk_int8_pv_fp8_cuda: SM89 (RTX40xx)
        - sageattn_qk_int8_pv_fp8_cuda_sm90: SM90 (H100, H200)
        - sageattn_qk_int8_pv_fp8_cuda (sm120/sm121): B200, GB200
        
        Features:
        - INT8 quantization for Q and K matrices
        - FP8/FP16 PV accumulation for better performance
        - smooth_k option for improved accuracy
        - Support for HND and NHD tensor layouts
        - Support for head_dim 64/96/128
        """
        from sageattention import sageattn, sageattn_varlen
        from sageattention import sageattn_qk_int8_pv_fp16_triton
        from sageattention import sageattn_qk_int8_pv_fp16_cuda
        from sageattention import sageattn_qk_int8_pv_fp8_cuda
        try:
            from sageattention import sageattn_qk_int8_pv_fp8_cuda_sm90
            HAS_SM90 = True
        except ImportError:
            HAS_SM90 = False

        @wrap_attn
        def sage_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            in_dtype = v.dtype
            # SageAttention supports float16, bfloat16
            # Convert to float16/bfloat16 for better performance if using float32
            if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
                # Prefer bfloat16 if available and input is bfloat32, otherwise use float16
                target_dtype = torch.bfloat16 if q.dtype == torch.bfloat32 else torch.float16
                q, k, v = q.to(target_dtype), k.to(target_dtype), v.to(target_dtype)
            
            if skip_reshape:
                # HND layout: [batch, heads, seq_len, head_dim]
                tensor_layout = "HND"
                b, _, _, dim_head = q.shape
            else:
                # NHD layout: [batch, seq_len, heads, head_dim]
                tensor_layout = "NHD"
                b, _, dim_total = q.shape
                dim_head = dim_total // heads
                q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))
            
            # Call sageattn with appropriate parameters
            # smooth_k=True by default for better accuracy
            # pv_accum_dtype options: "fp32", "fp32+fp32", "fp32+fp16"
            # - "fp32": Full FP32 accumulation (slower but most accurate)
            # - "fp32+fp32": FP32 accumulation with periodic buffer flush (balanced)
            # - "fp32+fp16": FP16 accumulation added to FP32 buffer (fastest)
            try:
                # Try with smooth_k and pv_accum_dtype parameters (latest API)
                out = sageattn(
                    q, k, v, 
                    is_causal=False, 
                    tensor_layout=tensor_layout, 
                    smooth_k=True,
                    pv_accum_dtype="fp32+fp32"  # Good balance of speed and accuracy
                ).to(in_dtype)
            except TypeError:
                # Fallback for older versions that don't support pv_accum_dtype
                out = sageattn(q, k, v, is_causal=False, tensor_layout=tensor_layout, smooth_k=True).to(in_dtype)
            
            if tensor_layout == "HND":
                if skip_output_reshape:
                    return out
                return out.transpose(1, 2).reshape(b, -1, heads * dim_head)
            else:
                if skip_output_reshape:
                    return out.transpose(1, 2)
                return out.reshape(b, -1, heads * dim_head)
        return sage_attn

    elif backend == "flash":
        from flash_attn import flash_attn_func

        @wrap_attn
        def flash_attn_wrapper(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            if skip_reshape:
                q_t = q.transpose(1, 2).contiguous()
                k_t = k.transpose(1, 2).contiguous()
                v_t = v.transpose(1, 2).contiguous()
                out = flash_attn_func(q_t, k_t, v_t, dropout_p=0.0, causal=False)
                if skip_output_reshape:
                    return out.transpose(1, 2)
                return out.transpose(1, 2).contiguous()
            else:
                b, _, dim_total = q.shape
                dim_head = dim_total // heads
                q = q.view(b, -1, heads, dim_head)
                k = k.view(b, -1, heads, dim_head)
                v = v.view(b, -1, heads, dim_head)
                out = flash_attn_func(q, k, v, dropout_p=0.0, causal=False)
                if skip_output_reshape:
                    return out.transpose(1, 2)
                return out.reshape(b, -1, heads * dim_head)
        return flash_attn_wrapper

    return None


def apply_attention_backend(backend, model):
    """Apply attention backend to model via optimized_attention_override."""
    attn_func = get_attention_function(backend)
    if attn_func is None:
        return False

    def attention_override(func, *args, **kwargs):
        return attn_func.__wrapped__(*args, **kwargs)

    model.model_options["transformer_options"]["optimized_attention_override"] = attention_override
    return True


# ============================================================================
# ComfyUI Node
# ============================================================================

class AttentionSelector:
    """
    Simple attention backend selector.

    Inputs:
    - model: Model to apply attention to (optional)
    - attention_backend: Select attention backend to use

    Outputs:
    - model: Model with attention applied (if input provided)
    """

    ALL_BACKENDS = [
        "pytorch",
        "xformers",
        "sage",
        "flash",
        "basic",
        "sub_quad",
        "split",
    ]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "attention_backend": (cls.ALL_BACKENDS, {"default": "pytorch"}),
            },
            "optional": {
                "model": ("MODEL",),
            },
        }

    RETURN_TYPES = ("MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "apply_attention"
    CATEGORY = "model_patches/optimization"

    def apply_attention(self, attention_backend="pytorch", model=None):
        available = get_available_backends()

        if attention_backend not in available:
            print(f"[Attention] {attention_backend} not available, using pytorch")
            attention_backend = "pytorch"

        # Apply to model
        if model is not None:
            model_clone = model.clone()
            if apply_attention_backend(attention_backend, model_clone):
                print(f"[Attention] Applied {attention_backend} to model")
            else:
                print(f"[Attention] Failed to apply {attention_backend} to model")
        else:
            model_clone = None

        return (model_clone,)


# Node registration
NODE_CLASS_MAPPINGS = {
    "AttentionSelector": AttentionSelector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "AttentionSelector": "Attention Selector",
}
