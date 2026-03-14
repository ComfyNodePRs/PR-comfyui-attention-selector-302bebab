Comfyui Attention Selector



Simple attention backend selector for ComfyUI.



Supported backends:

\- basic: Basic einsum-based attention

\- sub\_quad: Sub-quadratic attention (memory efficient)

\- split: Split attention (for low VRAM)

\- pytorch: PyTorch's scaled\_dot\_product\_attention (SDPA)

\- xformers: xFormers memory efficient attention

\- sage\_auto: SageAttention auto mode

\- sage\_cuda: SageAttention CUDA (qk\_int8\_pv\_fp16)

\- sage\_triton: SageAttention Triton (qk\_int8\_pv\_fp16)

\- sage\_fp8\_cuda: SageAttention CUDA fp8

\- sage\_fp8\_cuda\_fast: SageAttention CUDA fp8 optimized

\- sage3: SageAttention 3 (Blackwell GPUs)

\- flash: Flash Attention







https://github.com/huagusam/comfyui-attention-selector.git







\## License



MIT License - see \[LICENSE](LICENSE)



\## Credits



\- \[SageAttention](https://github.com/thu-ml/SageAttention) - THU-ML

\- \[Flash Attention](https://github.com/Dao-AILab/flash-attention) - Dao-AILab

\- \[xFormers](https://github.com/facebookresearch/xformers) - Meta

\- \[ComfyUI Attention Optimizer](https://github.com/D-Ogi/ComfyUI-Attention-Optimizer) - D-Ogi

