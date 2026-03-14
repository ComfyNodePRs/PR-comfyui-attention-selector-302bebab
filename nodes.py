"""
Comfyui Attention Selector

Simple attention backend selector for ComfyUI.

Supported backends:
- basic: Basic einsum-based attention
- sub_quad: Sub-quadratic attention (memory efficient)
- split: Split attention (for low VRAM)
- pytorch: PyTorch's scaled_dot_product_attention (SDPA)
- xformers: xFormers memory efficient attention
- sage_auto: SageAttention auto mode
- sage_cuda: SageAttention CUDA (qk_int8_pv_fp16)
- sage_triton: SageAttention Triton (qk_int8_pv_fp16)
- sage_fp8_cuda: SageAttention CUDA fp8
- sage_fp8_cuda_fast: SageAttention CUDA fp8 optimized
- sage3: SageAttention 3 (Blackwell GPUs)
- flash: Flash Attention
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
    try:
        from sageattention import sageattn
        return True
    except ImportError:
        return False


def check_sage_cuda_available():
    try:
        from sageattention import sageattn_qk_int8_pv_fp16_cuda
        return True
    except ImportError:
        return False


def check_sage_triton_available():
    try:
        from sageattention import sageattn_qk_int8_pv_fp16_triton
        return True
    except ImportError:
        return False


def check_sage_fp8_available():
    try:
        from sageattention import sageattn_qk_int8_pv_fp8_cuda
        return True
    except ImportError:
        return False


def check_sage3_available():
    try:
        from sageattn3 import sageattn3_blackwell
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
        backends.append("sage_auto")
    if check_sage_cuda_available():
        backends.append("sage_cuda")
    if check_sage_triton_available():
        backends.append("sage_triton")

    cc = get_gpu_compute_capability()
    if check_sage_fp8_available():
        if cc and (cc[0] > 8 or (cc[0] == 8 and cc[1] >= 9)):
            backends.append("sage_fp8_cuda")
            backends.append("sage_fp8_cuda_fast")

    if check_sage3_available():
        if cc and cc[0] >= 10:
            backends.append("sage3")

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

    elif backend == "sage_auto":
        from sageattention import sageattn

        @wrap_attn
        def sage_auto_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            in_dtype = v.dtype
            if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
                q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
            if skip_reshape:
                b, _, _, dim_head = q.shape
                tensor_layout = "HND"
            else:
                b, _, dim_total = q.shape
                dim_head = dim_total // heads
                q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))
                tensor_layout = "NHD"
            out = sageattn(q, k, v, is_causal=False, tensor_layout=tensor_layout).to(in_dtype)
            if tensor_layout == "HND":
                if skip_output_reshape:
                    return out
                return out.transpose(1, 2).reshape(b, -1, heads * dim_head)
            else:
                if skip_output_reshape:
                    return out.transpose(1, 2)
                return out.reshape(b, -1, heads * dim_head)
        return sage_auto_attn

    elif backend == "sage_cuda":
        from sageattention import sageattn_qk_int8_pv_fp16_cuda

        @wrap_attn
        def sage_cuda_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            in_dtype = v.dtype
            if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
                q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
            if skip_reshape:
                b, _, _, dim_head = q.shape
                tensor_layout = "HND"
            else:
                b, _, dim_total = q.shape
                dim_head = dim_total // heads
                q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))
                tensor_layout = "NHD"
            out = sageattn_qk_int8_pv_fp16_cuda(q, k, v, is_causal=False, pv_accum_dtype="fp32", tensor_layout=tensor_layout).to(in_dtype)
            if tensor_layout == "HND":
                if skip_output_reshape:
                    return out
                return out.transpose(1, 2).reshape(b, -1, heads * dim_head)
            else:
                if skip_output_reshape:
                    return out.transpose(1, 2)
                return out.reshape(b, -1, heads * dim_head)
        return sage_cuda_attn

    elif backend == "sage_triton":
        from sageattention import sageattn_qk_int8_pv_fp16_triton

        @wrap_attn
        def sage_triton_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            in_dtype = v.dtype
            if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
                q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
            if skip_reshape:
                b, _, _, dim_head = q.shape
                tensor_layout = "HND"
            else:
                b, _, dim_total = q.shape
                dim_head = dim_total // heads
                q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))
                tensor_layout = "NHD"
            out = sageattn_qk_int8_pv_fp16_triton(q, k, v, is_causal=False, tensor_layout=tensor_layout).to(in_dtype)
            if tensor_layout == "HND":
                if skip_output_reshape:
                    return out
                return out.transpose(1, 2).reshape(b, -1, heads * dim_head)
            else:
                if skip_output_reshape:
                    return out.transpose(1, 2)
                return out.reshape(b, -1, heads * dim_head)
        return sage_triton_attn

    elif backend == "sage_fp8_cuda":
        from sageattention import sageattn_qk_int8_pv_fp8_cuda

        @wrap_attn
        def sage_fp8_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            in_dtype = v.dtype
            if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
                q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
            if skip_reshape:
                b, _, _, dim_head = q.shape
                tensor_layout = "HND"
            else:
                b, _, dim_total = q.shape
                dim_head = dim_total // heads
                q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))
                tensor_layout = "NHD"
            out = sageattn_qk_int8_pv_fp8_cuda(q, k, v, is_causal=False, pv_accum_dtype="fp32+fp32", tensor_layout=tensor_layout).to(in_dtype)
            if tensor_layout == "HND":
                if skip_output_reshape:
                    return out
                return out.transpose(1, 2).reshape(b, -1, heads * dim_head)
            else:
                if skip_output_reshape:
                    return out.transpose(1, 2)
                return out.reshape(b, -1, heads * dim_head)
        return sage_fp8_attn

    elif backend == "sage_fp8_cuda_fast":
        from sageattention import sageattn_qk_int8_pv_fp8_cuda

        @wrap_attn
        def sage_fp8_fast_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            in_dtype = v.dtype
            if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
                q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
            if skip_reshape:
                b, _, _, dim_head = q.shape
                tensor_layout = "HND"
            else:
                b, _, dim_total = q.shape
                dim_head = dim_total // heads
                q, k, v = (t.view(b, -1, heads, dim_head) for t in (q, k, v))
                tensor_layout = "NHD"
            out = sageattn_qk_int8_pv_fp8_cuda(q, k, v, is_causal=False, pv_accum_dtype="fp32+fp16", tensor_layout=tensor_layout).to(in_dtype)
            if tensor_layout == "HND":
                if skip_output_reshape:
                    return out
                return out.transpose(1, 2).reshape(b, -1, heads * dim_head)
            else:
                if skip_output_reshape:
                    return out.transpose(1, 2)
                return out.reshape(b, -1, heads * dim_head)
        return sage_fp8_fast_attn

    elif backend == "sage3":
        from sageattn3 import sageattn3_blackwell

        @wrap_attn
        def sage3_attn(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
            in_dtype = v.dtype
            if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
                q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
            if skip_reshape:
                out = sageattn3_blackwell(q, k, v, is_causal=False).to(in_dtype)
                if skip_output_reshape:
                    return out
                b = out.shape[0]
                return out.transpose(1, 2).reshape(b, -1, heads * q.shape[-1])
            else:
                b, _, dim_total = q.shape
                dim_head = dim_total // heads
                q = q.view(b, -1, heads, dim_head).permute(0, 2, 1, 3).contiguous()
                k = k.view(b, -1, heads, dim_head).permute(0, 2, 1, 3).contiguous()
                v = v.view(b, -1, heads, dim_head).permute(0, 2, 1, 3).contiguous()
                out = sageattn3_blackwell(q, k, v, is_causal=False).to(in_dtype)
                if skip_output_reshape:
                    return out
                return out.permute(0, 2, 1, 3).reshape(b, -1, heads * dim_head)
        return sage3_attn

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
        "sage_auto",
        "sage_cuda",
        "sage_triton",
        "sage_fp8_cuda",
        "sage_fp8_cuda_fast",
        "sage3",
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
