"""Optional low-VRAM placement for single-GPU generation."""

from contextlib import ExitStack

import torch

from .modeling_dory2 import Dory2ForCausalLM
from .weights import resolve_checkpoint_files


def _install_nvfp4(model, files):
    from safetensors import safe_open

    try:
        from .nvfp4 import NVFP4Linear
    except ImportError as error:
        raise ImportError("Packed NVFP4 generation requires Triton") from error

    # Read the original bytes, never requantize BF16 weights. Keep small
    # projections dense, where launch overhead outweighs bandwidth savings.
    with ExitStack() as stack:
        handles = {}
        for path in files:
            handle = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
            handles.update(dict.fromkeys(handle.keys(), handle))

        def tensor(key):
            return handles[key].get_tensor(key)

        replaced = 0
        for name, layer in list(model.named_modules()):
            if not isinstance(layer, torch.nn.Linear) or layer.bias is not None:
                continue
            key = name + ".weight"
            if (
                key + "_scale_2" not in handles
                or layer.in_features % 1024
                or layer.weight.numel() < 2**21
            ):
                continue
            projection = NVFP4Linear(
                tensor(key), tensor(key + "_scale"), tensor(key + "_scale_2")
            )
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, projection)
            replaced += 1
        if not replaced:
            raise ValueError("No compatible NVFP4 projections in this checkpoint")


def _offload(model, device, count):
    # Only MLPs cross devices, so the attention masks and caches stay on CUDA.
    base = model.model
    mlps = [
        base.layers[i].mixer
        for i in model.config.input_layer_indices
        if base.layers[i].layer_type == "mlp"
    ]
    if not 0 <= count <= len(mlps):
        raise ValueError(f"cpu_mlp_layers must be between 0 and {len(mlps)}")
    offloaded = set(mlps[:count])

    def to_cpu(module, args):
        return (args[0].cpu(),)

    def to_gpu(module, args, result):
        return result.to(device)

    # Token IDs and logits stay on the embedding device, as generate expects.
    base.embed_tokens.register_forward_hook(to_gpu)
    model.lm_head.register_forward_pre_hook(to_cpu)
    for name, child in base.named_children():
        if name not in ("embed_tokens", "layers"):
            child.to(device)
    for layer in base.layers:
        if layer.mixer in offloaded:
            layer.norm.to(device)
            layer.mixer.register_forward_pre_hook(to_cpu)
            layer.mixer.register_forward_hook(to_gpu)
        else:
            layer.to(device)


def load_for_generation(
    checkpoint, *, device="cuda", packed_nvfp4=False, cpu_mlp_layers=None,
    local_files_only=False,
):
    """Load an eval-only BF16 model with optional packed CUDA or CPU offload."""
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("This generation helper requires CUDA")
    if packed_nvfp4 and cpu_mlp_layers is not None:
        raise ValueError("Choose either packed NVFP4 or CPU offload")
    model = Dory2ForCausalLM.from_pretrained(
        checkpoint, device="cpu", dtype="bf16", local_files_only=local_files_only
    )
    if packed_nvfp4:
        files = resolve_checkpoint_files(checkpoint, local_files_only=True)
        _install_nvfp4(model, files)
    if cpu_mlp_layers is not None:
        _offload(model, device, cpu_mlp_layers)
    else:
        model.to(device)
    return model.requires_grad_(False).eval()
