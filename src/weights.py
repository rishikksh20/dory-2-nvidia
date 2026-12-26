from __future__ import annotations

import copy
import glob
import json
import os
from contextlib import ExitStack
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import torch

from .configuration_dory2 import Dory2Config

_DTYPE_NAMES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float64": torch.float64,
    "fp64": torch.float64,
    "double": torch.float64,
}


def resolve_dtype(dtype: Any) -> Optional[torch.dtype]:
    if dtype is None:
        return None
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        name = dtype.strip().lower()
        if name in ("auto", ""):
            return None
        if name.startswith("torch."):
            name = name[len("torch.") :]
        if name in _DTYPE_NAMES:
            return _DTYPE_NAMES[name]
    raise ValueError(f"Unsupported dtype: {dtype!r}")


def _read_index_shards(index_path: str) -> List[str]:
    with open(index_path, "r", encoding="utf-8") as handle:
        index = json.load(handle)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid safetensors index file: {index_path}")
    base = os.path.dirname(os.path.abspath(index_path))
    shards: List[str] = []
    seen = set()
    for filename in weight_map.values():
        if filename in seen:
            continue
        seen.add(filename)
        shard_path = os.path.join(base, filename)
        if not os.path.isfile(shard_path):
            raise FileNotFoundError(
                f"Checkpoint shard not found: {shard_path}"
            )
        shards.append(shard_path)
    return shards


def resolve_checkpoint_files(
    source: Any,
    *,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
    subfolder: str = "",
) -> List[str]:
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
    else:
        raise TypeError("source must be a path, repo id, glob, or mapping")
    has_glob = any(char in path for char in "*?[")
    if has_glob and not os.path.exists(path):
        matches = sorted(
            match
            for match in glob.glob(path)
            if os.path.isfile(match)
            and (
                match.endswith(".safetensors")
                or match.endswith(".bin")
                or match.endswith(".pt")
                or match.endswith(".pth")
            )
        )
        if not matches:
            raise FileNotFoundError(f"No checkpoint files matched {path!r}")
        return matches
    if not os.path.exists(path):
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise FileNotFoundError(
                f"Checkpoint path not found: {path}. Install huggingface_hub "
                "to download remote checkpoints."
            ) from exc
        download_kwargs: Dict[str, Any] = {
            "repo_id": path,
            "local_files_only": local_files_only,
        }
        if cache_dir is not None:
            download_kwargs["cache_dir"] = cache_dir
        if revision is not None:
            download_kwargs["revision"] = revision
        if token is not None:
            download_kwargs["token"] = token
        download_kwargs["allow_patterns"] = [
            "*.safetensors",
            "*.safetensors.index.json",
            "*.json",
            "*.bin",
            "*.bin.index.json",
            "*.pt",
            "*.pth",
        ]
        path = snapshot_download(**download_kwargs)
    base = os.path.join(path, subfolder) if subfolder else path
    if os.path.isfile(base):
        if base.endswith(".json"):
            return _read_index_shards(base)
        return [base]
    if not os.path.isdir(base):
        raise FileNotFoundError(f"Checkpoint location not found: {base}")
    for index_name in (
        "model.safetensors.index.json",
        "pytorch_model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ):
        index_path = os.path.join(base, index_name)
        if os.path.isfile(index_path):
            return _read_index_shards(index_path)
    for single_name in ("model.safetensors", "pytorch_model.bin"):
        single_path = os.path.join(base, single_name)
        if os.path.isfile(single_path):
            return [single_path]
    safetensors_files = sorted(
        glob.glob(os.path.join(base, "*.safetensors"))
    )
    if safetensors_files:
        return safetensors_files
    bin_files = sorted(glob.glob(os.path.join(base, "*.bin")))
    if bin_files:
        return bin_files
    raise FileNotFoundError(f"No checkpoint files found in {base}")


@torch.no_grad()
def _unpack_weight(name, target, weight, scale, global_scale):
    """Decode NVIDIA's block-scaled matrices directly into dense model storage."""
    if target.ndim != 2:
        raise ValueError(f"Expected a matrix for {name}")
    rows, width = target.shape
    nvfp4 = weight.dtype == torch.uint8
    block = 16 if nvfp4 else 32
    packed_width = width // 2 if nvfp4 else width
    if (
        width % block
        or weight.shape != (rows, packed_width)
        or scale.shape != (rows, width // block)
    ):
        raise ValueError(f"Invalid packed weight or scale shape for {name}")
    if nvfp4:
        if (
            scale.dtype != torch.float8_e4m3fn
            or global_scale is None
            or global_scale.numel() != 1
        ):
            raise ValueError(f"Invalid NVFP4 scales for {name}")
        # E2M1 stores the first element in the low nibble.
        positive = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=weight.device)
        values = torch.cat((positive, -positive))
        codes = torch.arange(256, device=weight.device)
        pairs = torch.stack((values[codes % 16], values[codes // 16]), dim=1)
    elif scale.dtype != torch.uint8 or global_scale is not None:
        raise ValueError(f"Invalid MXFP8 scales for {name}")

    # Bound scratch space even for the 131072-row vocabulary projection.
    for start in range(0, rows, 512):
        chunk = slice(start, start + 512)
        if nvfp4:
            data = pairs[weight[chunk].long()]
            factors = scale[chunk].float() * global_scale.float().reshape(())
        else:
            data = weight[chunk].float()
            factors = torch.exp2(scale[chunk].float() - 127)  # E8M0
        dense = data.reshape(-1, width // block, block) * factors.unsqueeze(-1)
        target[chunk].copy_(dense.reshape(-1, width))


def _load_torch_file(path: str) -> Dict[str, torch.Tensor]:
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(path, map_location="cpu")
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint {path} does not contain a state dict")
    return state


def load_weights(
    model: torch.nn.Module,
    source: Any,
    *,
    strict: bool = True,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
    subfolder: str = "",
) -> Tuple[List[str], List[str]]:
    targets = model.state_dict()
    loaded = set()
    unexpected: List[str] = []

    def load_group(keys, get_tensor):
        keys = set(keys)
        consumed = set()
        for name in sorted(keys.intersection(targets)):
            target = targets[name]
            if target.is_meta:
                raise ValueError(f"Cannot load weights into meta tensor {name}")
            tensor = get_tensor(name)
            if not isinstance(tensor, torch.Tensor):
                tensor = torch.as_tensor(tensor)
            if tensor.dtype not in (torch.uint8, torch.float8_e4m3fn):
                if tensor.shape != target.shape:
                    raise ValueError(
                        f"Shape mismatch for {name}: checkpoint has {tuple(tensor.shape)}, "
                        f"model expects {tuple(target.shape)}"
                    )
                target.copy_(tensor)
                loaded.add(name)
                continue
            scale = name + "_scale"
            global_scale = name + "_scale_2"
            if scale not in keys:
                raise ValueError(f"Missing quantization scale {scale}")
            _unpack_weight(
                name, target, tensor, get_tensor(scale),
                get_tensor(global_scale) if global_scale in keys else None,
            )
            consumed.add(scale)
            if global_scale in keys:
                consumed.add(global_scale)
            loaded.add(name)
        unexpected.extend(keys.difference(targets, consumed))

    if isinstance(source, Mapping):
        load_group(source, source.__getitem__)
    else:
        files = resolve_checkpoint_files(
            source,
            cache_dir=cache_dir,
            revision=revision,
            token=token,
            local_files_only=local_files_only,
            subfolder=subfolder,
        )
        # Scales may be in another shard. Keep handles open without reading
        # the full checkpoint into a second state dict.
        with ExitStack() as stack:
            handles = {}
            for file_path in files:
                if not file_path.endswith(".safetensors"):
                    state = _load_torch_file(file_path)
                    load_group(state, state.__getitem__)
                    continue
                try:
                    from safetensors import safe_open
                except ImportError as exc:
                    raise ImportError(
                        "safetensors is required to load safetensors "
                        "checkpoints"
                    ) from exc
                handle = stack.enter_context(
                    safe_open(file_path, framework="pt", device="cpu")
                )
                handles.update(dict.fromkeys(handle.keys(), handle))
            load_group(handles, lambda name: handles[name].get_tensor(name))

    missing = sorted(set(targets) - loaded)
    unexpected = sorted(set(unexpected))
    if strict and (missing or unexpected):
        messages = []
        if missing:
            messages.append(
                "Missing key(s) in checkpoint: " + ", ".join(missing)
            )
        if unexpected:
            messages.append(
                "Unexpected key(s) in checkpoint: " + ", ".join(unexpected)
            )
        raise RuntimeError("; ".join(messages))
    return missing, unexpected


def _parse_max_shard_size(max_shard_size: Any) -> Optional[int]:
    if max_shard_size is None:
        return None
    if isinstance(max_shard_size, bool):
        raise ValueError("max_shard_size must be a positive size")
    if isinstance(max_shard_size, (int, float)):
        value = int(max_shard_size)
        if value <= 0:
            raise ValueError("max_shard_size must be positive")
        return value
    if isinstance(max_shard_size, str):
        text = max_shard_size.strip().upper()
        units = {
            "B": 1,
            "KB": 1024,
            "MB": 1024**2,
            "GB": 1024**3,
            "TB": 1024**4,
        }
        number = ""
        unit = ""
        for char in text:
            if char.isdigit() or char == ".":
                number += char
            else:
                unit += char
        if not number:
            raise ValueError(f"Invalid max_shard_size: {max_shard_size!r}")
        if unit in ("", "B"):
            multiplier = 1
        elif unit in units:
            multiplier = units[unit]
        else:
            raise ValueError(f"Invalid max_shard_size: {max_shard_size!r}")
        value = int(float(number) * multiplier)
        if value <= 0:
            raise ValueError("max_shard_size must be positive")
        return value
    raise ValueError(f"Invalid max_shard_size: {max_shard_size!r}")


def _split_state_dict_for_shards(
    tensors: Dict[str, torch.Tensor], max_bytes: int
) -> List[Dict[str, torch.Tensor]]:
    shards: List[Dict[str, torch.Tensor]] = []
    current: Dict[str, torch.Tensor] = {}
    current_bytes = 0
    for name, tensor in tensors.items():
        tensor_bytes = tensor.numel() * tensor.element_size()
        if current and current_bytes + tensor_bytes > max_bytes:
            shards.append(current)
            current = {}
            current_bytes = 0
        current[name] = tensor
        current_bytes += tensor_bytes
    if current:
        shards.append(current)
    return shards


def save_pretrained(
    model: torch.nn.Module,
    save_directory: str,
    *,
    safe_serialization: bool = True,
    max_shard_size: Optional[Any] = None,
    **kwargs: Any,
) -> str:
    save_directory = os.fspath(save_directory)
    os.makedirs(save_directory, exist_ok=True)
    config = getattr(model, "config", None)
    if isinstance(config, Dory2Config):
        # Exported parameters are dense, even when the original was packed.
        config = copy.copy(config)
        config.per_tensor_quantization = None
        config.save_pretrained(save_directory)
    state_dict = model.state_dict()
    cpu_tensors: Dict[str, torch.Tensor] = {}
    seen_ptrs = set()
    for name, tensor in state_dict.items():
        value = tensor.detach().cpu().contiguous()
        ptr = value.data_ptr()
        if ptr in seen_ptrs:
            value = value.clone()
            ptr = value.data_ptr()
        seen_ptrs.add(ptr)
        cpu_tensors[name] = value
    shard_bytes = _parse_max_shard_size(max_shard_size)
    shards = (
        _split_state_dict_for_shards(cpu_tensors, shard_bytes)
        if shard_bytes is not None
        else [cpu_tensors]
    )
    if safe_serialization:
        try:
            from safetensors.torch import save_file
        except ImportError as exc:
            raise ImportError(
                "safetensors is required for safe_serialization"
            ) from exc
    if len(shards) == 1:
        if safe_serialization:
            save_file(
                shards[0],
                os.path.join(save_directory, "model.safetensors"),
                metadata={"format": "pt"},
            )
        else:
            torch.save(
                shards[0], os.path.join(save_directory, "pytorch_model.bin")
            )
        return save_directory
    total = len(shards)
    weight_map: Dict[str, str] = {}
    total_size = 0
    for shard_index, shard in enumerate(shards, start=1):
        if safe_serialization:
            filename = (
                f"model-{shard_index:05d}-of-{total:05d}.safetensors"
            )
            save_file(
                shard,
                os.path.join(save_directory, filename),
                metadata={"format": "pt"},
            )
        else:
            filename = f"pytorch_model-{shard_index:05d}-of-{total:05d}.bin"
            torch.save(shard, os.path.join(save_directory, filename))
        for name, tensor in shard.items():
            weight_map[name] = filename
            total_size += tensor.numel() * tensor.element_size()
    index_name = (
        "model.safetensors.index.json"
        if safe_serialization
        else "pytorch_model.bin.index.json"
    )
    index = {
        "metadata": {"total_size": total_size},
        "weight_map": weight_map,
    }
    with open(
        os.path.join(save_directory, index_name), "w", encoding="utf-8"
    ) as handle:
        json.dump(index, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return save_directory


def from_pretrained(
    model_cls,
    pretrained_model_name_or_path: str,
    *,
    config: Optional[Any] = None,
    dtype: Optional[Any] = None,
    torch_dtype: Optional[Any] = None,
    device: Optional[Any] = None,
    strict: bool = True,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
    subfolder: str = "",
    **kwargs: Any,
):
    load_kwargs = {
        "cache_dir": cache_dir,
        "revision": revision,
        "token": token,
        "local_files_only": local_files_only,
        "subfolder": subfolder,
    }
    if config is None:
        config = Dory2Config.from_pretrained(
            pretrained_model_name_or_path,
            **{
                key: value
                for key, value in load_kwargs.items()
                if value not in (None, False, "")
            },
        )
    elif isinstance(config, Mapping):
        config = Dory2Config.from_dict(dict(config))
    elif isinstance(config, (str, os.PathLike)):
        config = Dory2Config.from_pretrained(os.fspath(config))
    ignored_kwargs = {
        "trust_remote_code",
        "low_cpu_mem_usage",
        "use_safetensors",
        "weights_only",
        "max_shard_size",
        "safe_serialization",
    }
    config_overrides = {
        key: value
        for key, value in kwargs.items()
        if key not in ignored_kwargs
    }
    if config_overrides:
        config.update(config_overrides)
    resolved_dtype = resolve_dtype(
        dtype if dtype is not None else torch_dtype
    )
    if resolved_dtype is None and config.dtype is not None:
        resolved_dtype = resolve_dtype(config.dtype)
    if strict:
        # Every parameter will be overwritten. Avoid allocating a 4B FP32
        # model before casting it to the checkpoint dtype.
        with torch.device("meta"):
            model = model_cls(config)
        target_device = device if device is not None else "cpu"
        model.to(dtype=resolved_dtype).to_empty(device=target_device)
        if config.tie_word_embeddings:
            model.tie_weights()
    else:
        # Missing parameters must retain their normal initialization.
        model = model_cls(config).to(device=device, dtype=resolved_dtype)
    load_weights(
        model,
        pretrained_model_name_or_path,
        strict=strict,
        cache_dir=cache_dir,
        revision=revision,
        token=token,
        local_files_only=local_files_only,
        subfolder=subfolder,
    )
    model._name_or_path = os.fspath(pretrained_model_name_or_path)
    config._name_or_path = model._name_or_path
    model.eval()
    return model
