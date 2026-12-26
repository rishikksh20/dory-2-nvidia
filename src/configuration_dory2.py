from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, List, Optional

DORY2_LAYER_TYPES = ("linear_attention", "full_attention", "mlp")
DORY2_RECURRENT_KV_CACHE_MODES = ("per_loop", "last_loop")
DORY2_DEFAULT_LAYER_PATTERN = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"

LEGACY_CONFIG_FIELDS = frozenset(
    {
        "hybrid_layer_pattern",
        "num_input_layers",
        "num_recurrent_layers",
        "num_output_layers",
        "num_loops",
        "max_loops",
        "kv_cache_loops",
        "loop_cond_dim",
        "loop_cond_max_loops",
        "loop_cond_lowrank_dim",
        "loop_cond_input_mix",
    }
)

_MODEL_FIELDS = (
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "layer_types",
    "n_input_layers",
    "n_recurrent_layers",
    "n_output_layers",
    "n_recurrent_loops",
    "recurrent_kv_cache_mode",
    "per_tensor_quantization",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "hidden_act",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "linear_num_key_heads",
    "linear_key_head_dim",
    "linear_conv_kernel_dim",
    "linear_num_householder",
    "loop_conditioning_hidden_size",
    "loop_conditioning_max_loops",
    "loop_adapter_rank",
    "loop_input_mixing",
    "rms_norm_eps",
    "max_position_embeddings",
    "tie_word_embeddings",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
)

_INT_FIELDS = (
    "vocab_size",
    "hidden_size",
    "num_hidden_layers",
    "n_input_layers",
    "n_recurrent_layers",
    "n_output_layers",
    "n_recurrent_loops",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "intermediate_size",
    "linear_num_value_heads",
    "linear_value_head_dim",
    "linear_num_key_heads",
    "linear_key_head_dim",
    "linear_conv_kernel_dim",
    "linear_num_householder",
    "loop_conditioning_hidden_size",
    "loop_conditioning_max_loops",
    "loop_adapter_rank",
    "max_position_embeddings",
)

_DOWNLOAD_KWARGS = frozenset(
    {
        "cache_dir",
        "force_download",
        "resume_download",
        "proxies",
        "token",
        "use_auth_token",
        "local_files_only",
        "revision",
        "subfolder",
    }
)


def _serialize_dtype(dtype: Any) -> Any:
    if dtype is None or isinstance(dtype, str):
        return dtype
    name = str(dtype)
    if "." in name:
        name = name.rsplit(".", 1)[-1]
    return name


class Dory2Config:
    model_type = "dory2"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, **kwargs: Any) -> None:
        raw = dict(kwargs)
        legacy = LEGACY_CONFIG_FIELDS.intersection(raw)
        if legacy:
            names = ", ".join(sorted(legacy))
            raise ValueError(
                f"Convert legacy configs to the canonical field names: {names}"
            )

        requested_model_type = raw.pop("model_type", None)
        if requested_model_type is not None and requested_model_type != "dory2":
            raise ValueError(
                f"Expected model_type 'dory2', got {requested_model_type!r}"
            )
        self.architectures = list(raw.pop("architectures", ["Dory2ForCausalLM"]))
        dtype = raw.pop("dtype", None)
        torch_dtype = raw.pop("torch_dtype", None)
        if dtype is None:
            dtype = torch_dtype
        self.dtype = dtype
        self.use_cache = raw.pop("use_cache", True)
        self.initializer_range = raw.pop("initializer_range", 0.02)
        self._name_or_path = raw.pop("_name_or_path", "")
        self.transformers_version = raw.pop("transformers_version", None)

        defaults: Dict[str, Any] = {
            "vocab_size": 131072,
            "hidden_size": 3072,
            "num_hidden_layers": 52,
            "layer_types": None,
            "n_input_layers": 14,
            "n_recurrent_layers": 24,
            "n_output_layers": 14,
            "n_recurrent_loops": 4,
            "recurrent_kv_cache_mode": "per_loop",
            "per_tensor_quantization": None,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 12288,
            "hidden_act": "relu2",
            "linear_num_value_heads": 96,
            "linear_value_head_dim": 32,
            "linear_num_key_heads": 8,
            "linear_key_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_num_householder": 3,
            "loop_conditioning_hidden_size": 256,
            "loop_conditioning_max_loops": 4,
            "loop_adapter_rank": 256,
            "loop_input_mixing": True,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 262144,
            "tie_word_embeddings": False,
            "bos_token_id": 1,
            "eos_token_id": 11,
            "pad_token_id": 11,
        }

        for name in _MODEL_FIELDS:
            value = raw.pop(name, defaults[name])
            if name == "layer_types" and value is None:
                kinds = {
                    "M": "linear_attention",
                    "*": "full_attention",
                    "-": "mlp",
                }
                value = [
                    kinds[kind] for kind in DORY2_DEFAULT_LAYER_PATTERN
                ]
            setattr(self, name, value)

        self._extra_fields: Dict[str, Any] = {}
        for key, value in raw.items():
            self._extra_fields[key] = value
            setattr(self, key, value)

        self._validate_types()
        self.layer_types = list(self.layer_types)
        self.validate_layer_type()
        self.validate_architecture()
        self.validate_per_tensor_quantization()

    def _validate_types(self) -> None:
        for name in _INT_FIELDS:
            value = getattr(self, name)
            if type(value) is not int:
                raise ValueError(f"{name} must be an int, got {value!r}")
        for name in ("loop_input_mixing", "tie_word_embeddings", "use_cache"):
            value = getattr(self, name)
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a bool, got {value!r}")
        eps = self.rms_norm_eps
        if isinstance(eps, bool) or not isinstance(eps, (int, float)):
            raise ValueError(f"rms_norm_eps must be a number, got {eps!r}")
        self.rms_norm_eps = float(eps)
        if not isinstance(self.initializer_range, (int, float)) or isinstance(
            self.initializer_range, bool
        ):
            raise ValueError(
                f"initializer_range must be a number, got {self.initializer_range!r}"
            )
        self.initializer_range = float(self.initializer_range)
        if not isinstance(self.hidden_act, str):
            raise ValueError(f"hidden_act must be a string, got {self.hidden_act!r}")
        if not isinstance(self.recurrent_kv_cache_mode, str):
            raise ValueError(
                "recurrent_kv_cache_mode must be per_loop or last_loop"
            )
        if not isinstance(self.layer_types, (list, tuple)):
            raise ValueError("layer_types must have num_hidden_layers entries")
        if self.per_tensor_quantization is not None and not isinstance(
            self.per_tensor_quantization, dict
        ):
            raise ValueError("per_tensor_quantization must be a dict or None")
        if self.per_tensor_quantization is not None:
            self.per_tensor_quantization = copy.deepcopy(
                self.per_tensor_quantization
            )

    def validate_layer_type(self) -> None:
        if (
            self.layer_types is None
            or len(self.layer_types) != self.num_hidden_layers
        ):
            raise ValueError("layer_types must have num_hidden_layers entries")
        invalid = set(self.layer_types) - set(DORY2_LAYER_TYPES)
        if invalid:
            raise ValueError(
                "Dory2.0 layers must be linear_attention, full_attention, or mlp"
            )

    def validate_architecture(self) -> None:
        partitions = (
            self.n_input_layers,
            self.n_recurrent_layers,
            self.n_output_layers,
        )
        if min(partitions) < 0 or sum(partitions) != self.num_hidden_layers:
            raise ValueError(
                "Dory2.0 layer partitions must sum to num_hidden_layers"
            )
        if self.n_recurrent_layers < 1 or self.n_recurrent_loops < 1:
            raise ValueError(
                "n_recurrent_layers and n_recurrent_loops must be positive"
            )
        if self.recurrent_kv_cache_mode not in DORY2_RECURRENT_KV_CACHE_MODES:
            raise ValueError("recurrent_kv_cache_mode must be per_loop or last_loop")
        dimensions = (
            self.hidden_size,
            self.intermediate_size,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.linear_num_value_heads,
            self.linear_value_head_dim,
            self.linear_num_key_heads,
            self.linear_key_head_dim,
            self.linear_num_householder,
            self.loop_conditioning_hidden_size,
            self.loop_conditioning_max_loops,
        )
        if min(dimensions) <= 0 or self.vocab_size <= 0:
            raise ValueError("Dory2.0 dimensions must be positive")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads"
            )
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError(
                "linear_num_value_heads must be divisible by linear_num_key_heads"
            )
        if self.linear_conv_kernel_dim not in (2, 3, 4):
            raise ValueError("linear_conv_kernel_dim must be 2, 3, or 4")
        if self.loop_conditioning_hidden_size % 2 or self.loop_adapter_rank < 0:
            raise ValueError(
                "Loop conditioning size must be even and adapter rank nonnegative"
            )
        if self.hidden_act != "relu2" or self.rms_norm_eps <= 0:
            raise ValueError("Dory2.0 requires relu2 and positive rms_norm_eps")
        if self.max_position_embeddings <= 0:
            raise ValueError("max_position_embeddings must be positive")

    def validate_per_tensor_quantization(self) -> None:
        marker = self.per_tensor_quantization
        if marker is None:
            return
        if not isinstance(marker, dict):
            raise ValueError(
                "per_tensor_quantization requires a dict with version and allocation"
            )
        version = marker.get("version")
        allocation = marker.get("allocation")
        if (
            type(version) is not int
            or version != 1
            or not isinstance(allocation, str)
            or not allocation
        ):
            raise ValueError(
                "per_tensor_quantization requires version 1 and an allocation filename"
            )

    @property
    def torch_dtype(self) -> Any:
        return self.dtype

    @property
    def head_size(self) -> int:
        return self.head_dim

    @property
    def is_hybrid(self) -> bool:
        return True

    @property
    def input_layer_indices(self) -> range:
        return range(0, self.n_input_layers)

    @property
    def recurrent_layer_indices(self) -> range:
        start = self.n_input_layers
        return range(start, start + self.n_recurrent_layers)

    @property
    def output_layer_indices(self) -> range:
        start = self.n_input_layers + self.n_recurrent_layers
        return range(start, self.num_hidden_layers)

    def is_recurrent_layer(self, layer_idx: int) -> bool:
        start = self.n_input_layers
        return start <= layer_idx < start + self.n_recurrent_layers

    def update(self, config_dict: Dict[str, Any]) -> None:
        merged = self.to_dict()
        merged.update(config_dict)
        fresh = type(self)(**merged)
        self.__dict__.update(fresh.__dict__)

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "architectures": list(self.architectures),
            "bos_token_id": self.bos_token_id,
            "dtype": _serialize_dtype(self.dtype),
            "eos_token_id": copy.deepcopy(self.eos_token_id),
            "head_dim": self.head_dim,
            "hidden_act": self.hidden_act,
            "hidden_size": self.hidden_size,
            "initializer_range": self.initializer_range,
            "intermediate_size": self.intermediate_size,
            "layer_types": list(self.layer_types),
            "linear_conv_kernel_dim": self.linear_conv_kernel_dim,
            "linear_key_head_dim": self.linear_key_head_dim,
            "linear_num_householder": self.linear_num_householder,
            "linear_num_key_heads": self.linear_num_key_heads,
            "linear_num_value_heads": self.linear_num_value_heads,
            "linear_value_head_dim": self.linear_value_head_dim,
            "loop_adapter_rank": self.loop_adapter_rank,
            "loop_conditioning_hidden_size": self.loop_conditioning_hidden_size,
            "loop_conditioning_max_loops": self.loop_conditioning_max_loops,
            "loop_input_mixing": self.loop_input_mixing,
            "max_position_embeddings": self.max_position_embeddings,
            "model_type": self.model_type,
            "n_input_layers": self.n_input_layers,
            "n_output_layers": self.n_output_layers,
            "n_recurrent_layers": self.n_recurrent_layers,
            "n_recurrent_loops": self.n_recurrent_loops,
            "num_attention_heads": self.num_attention_heads,
            "num_hidden_layers": self.num_hidden_layers,
            "num_key_value_heads": self.num_key_value_heads,
            "pad_token_id": self.pad_token_id,
            "per_tensor_quantization": copy.deepcopy(
                self.per_tensor_quantization
            ),
            "recurrent_kv_cache_mode": self.recurrent_kv_cache_mode,
            "rms_norm_eps": self.rms_norm_eps,
            "tie_word_embeddings": self.tie_word_embeddings,
            "use_cache": self.use_cache,
            "vocab_size": self.vocab_size,
        }
        if self.transformers_version is not None:
            result["transformers_version"] = self.transformers_version
        result.update(copy.deepcopy(self._extra_fields))
        return result

    def to_json_string(self, use_diff: bool = True) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_dict(
        cls, config_dict: Dict[str, Any], **kwargs: Any
    ) -> "Dory2Config":
        if not isinstance(config_dict, dict):
            raise ValueError("config_dict must be a dict")
        data = copy.deepcopy(config_dict)
        model_type = data.pop("model_type", "dory2")
        if model_type != "dory2":
            raise ValueError(f"Expected model_type 'dory2', got {model_type!r}")
        data.update(kwargs)
        return cls(**data)

    @classmethod
    def from_json_file(cls, json_file: str) -> "Dory2Config":
        with open(json_file, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return cls.from_dict(data)

    @classmethod
    def from_pretrained(
        cls, pretrained_model_name_or_path: str, **kwargs: Any
    ) -> "Dory2Config":
        path = os.fspath(pretrained_model_name_or_path)
        download_kwargs = {}
        subfolder = kwargs.pop("subfolder", "") or ""
        for key in list(kwargs):
            if key in _DOWNLOAD_KWARGS:
                value = kwargs.pop(key)
                if key == "use_auth_token" and "token" not in download_kwargs:
                    download_kwargs["token"] = value
                elif key in {
                    "cache_dir",
                    "force_download",
                    "proxies",
                    "token",
                    "local_files_only",
                    "revision",
                }:
                    download_kwargs[key] = value
        if os.path.isdir(path):
            config_file = os.path.join(path, subfolder, "config.json")
        elif os.path.isfile(path):
            config_file = path
        else:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise FileNotFoundError(
                    f"Config path not found: {path}. Install huggingface_hub to "
                    "load remote configs."
                ) from exc
            filename = "config.json"
            if subfolder:
                filename = f"{subfolder}/config.json"
            config_file = hf_hub_download(
                repo_id=path, filename=filename, **download_kwargs
            )
        if not os.path.isfile(config_file):
            raise FileNotFoundError(f"Config file not found: {config_file}")
        config = cls.from_json_file(config_file)
        config._name_or_path = path
        if kwargs:
            config.update(kwargs)
            config._name_or_path = path
        return config

    def save_pretrained(
        self, save_directory: str, push_to_hub: bool = False, **kwargs: Any
    ) -> str:
        if push_to_hub:
            raise NotImplementedError("push_to_hub is not supported")
        os.makedirs(save_directory, exist_ok=True)
        config_file = os.path.join(save_directory, "config.json")
        with open(config_file, "w", encoding="utf-8") as handle:
            handle.write(self.to_json_string())
        return save_directory

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.to_dict()!r})"

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Dory2Config):
            return NotImplemented
        return self.to_dict() == other.to_dict()
