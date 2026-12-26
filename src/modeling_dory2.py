from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cache import Dory2Cache, padding_mask
from .conditioning import (
    Dory2LoopConditioner,
    Dory2LoopConditioning,
    Dory2LoopSeam,
    Dory2LoopTable,
    Dory2SeamVectors,
    Dory2SublayerVectors,
    Dory2StateUpdate,
)
from .configuration_dory2 import Dory2Config
from .gdp import Dory2GatedDeltaProduct
from .generation import Dory2GenerationMixin
from .layers import Dory2Attention, Dory2MLP, Dory2RMSNorm


@dataclass
class Dory2BaseModelOutput:
    last_hidden_state: torch.Tensor
    past_key_values: Optional[Dory2Cache] = None
    hidden_states: Optional[Tuple[torch.Tensor, ...]] = None

    @property
    def cache(self) -> Optional[Dory2Cache]:
        return self.past_key_values


@dataclass
class Dory2CausalLMOutput:
    logits: torch.Tensor
    past_key_values: Optional[Dory2Cache] = None
    loss: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None

    @property
    def cache(self) -> Optional[Dory2Cache]:
        return self.past_key_values


@dataclass
class _DecodePlan:
    """Conditioning for the fixed per-row budgets of a single generate call."""

    active: Tuple[torch.Tensor, ...]
    seams: Tuple[Dory2SeamVectors, ...]
    layers: Dict[Tuple[int, int], Dory2SublayerVectors]


class Dory2DecoderLayer(nn.Module):
    def __init__(self, config: Dory2Config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.layer_type = config.layer_types[layer_idx]
        self.norm = Dory2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if self.layer_type == "linear_attention":
            self.mixer = Dory2GatedDeltaProduct(config)
        elif self.layer_type == "full_attention":
            self.mixer = Dory2Attention(config)
        elif self.layer_type == "mlp":
            self.mixer = Dory2MLP(config)
        else:
            raise ValueError(f"Unsupported layer type {self.layer_type!r}")
        if layer_idx >= config.n_input_layers:
            self.loop_conditioning = Dory2LoopConditioning(config)
        else:
            self.loop_conditioning = None

    @property
    def is_attention(self) -> bool:
        return self.layer_type == "full_attention"

    @property
    def is_recurrent(self) -> bool:
        return self.config.is_recurrent_layer(self.layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: Optional[Dory2Cache] = None,
        layer_idx: Optional[int] = None,
        loop_idx: int = 0,
        cond: Optional[Dory2SublayerVectors] = None,
        active: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if layer_idx is None:
            layer_idx = self.layer_idx
        residual = hidden_states
        hidden_states = self.norm(hidden_states)
        if cond is not None:
            hidden_states = self.loop_conditioning.modulate(hidden_states, cond)
        if self.layer_type == "mlp":
            hidden_states = self.mixer(hidden_states)
        elif self.layer_type == "full_attention":
            hidden_states = self.mixer(
                hidden_states,
                cache=cache,
                layer_idx=layer_idx,
                loop_idx=loop_idx,
                active=active,
            )
        else:
            hidden_states = self.mixer(
                hidden_states,
                cache=cache,
                layer_idx=layer_idx,
                loop_idx=loop_idx,
            )
        if cond is not None:
            hidden_states = hidden_states * cond.gate
        return residual + hidden_states


class Dory2Model(nn.Module):
    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                Dory2DecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm_f = Dory2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.loop_conditioner = Dory2LoopConditioner(
            config.loop_conditioning_hidden_size
        )
        self.loop_seam = Dory2LoopSeam(config)
        self.state_update = Dory2StateUpdate(config)
        self.loop_table = Dory2LoopTable(
            config.n_recurrent_loops,
            config.loop_conditioning_max_loops,
        )
        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.initializer_range
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, Dory2RMSNorm):
                nn.init.ones_(module.weight)
        with torch.no_grad():
            for module in self.modules():
                if isinstance(module, Dory2LoopConditioning):
                    for parameter in module.parameters():
                        parameter.zero_()
            for submodule in (
                self.loop_seam.entry_gamma,
                self.loop_seam.entry_beta,
                self.loop_seam.exit_gate,
            ):
                for parameter in submodule.parameters():
                    parameter.zero_()
            if self.loop_seam.input_mix is not None:
                for parameter in self.loop_seam.input_mix.parameters():
                    parameter.zero_()
            for parameter in self.state_update.parameters():
                parameter.zero_()

    def init_weights(self) -> None:
        self._init_weights()

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def _normalize_loop_counts(
        self,
        loop_counts,
        batch: int,
        seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        max_loops = self.config.n_recurrent_loops
        if loop_counts is None:
            return torch.full(
                (batch, seq_len),
                max_loops,
                dtype=torch.long,
                device=device,
            )
        if isinstance(loop_counts, bool):
            raise ValueError("loop_counts must be integers")
        if isinstance(loop_counts, int):
            counts = torch.full(
                (batch, seq_len),
                loop_counts,
                dtype=torch.long,
                device=device,
            )
        else:
            tensor = torch.as_tensor(loop_counts)
            if tensor.dtype == torch.bool or tensor.is_floating_point():
                raise ValueError("loop_counts must be integers")
            tensor = tensor.to(device=device, dtype=torch.long)
            if tensor.ndim == 0:
                counts = tensor.expand(batch, seq_len).clone()
            elif tensor.ndim == 1:
                if tensor.shape[0] == 1:
                    counts = tensor.view(1, 1).expand(batch, seq_len)
                elif batch > 1 and tensor.shape[0] == batch:
                    counts = tensor.view(batch, 1).expand(batch, seq_len)
                elif tensor.shape[0] == seq_len:
                    counts = tensor.view(1, seq_len).expand(batch, seq_len)
                else:
                    raise ValueError(
                        f"loop_counts shape {tuple(tensor.shape)} is "
                        f"incompatible with batch={batch}, seq_len={seq_len}"
                    )
            elif tensor.ndim == 2:
                if tuple(tensor.shape) != (batch, seq_len):
                    raise ValueError(
                        f"loop_counts shape {tuple(tensor.shape)} does not "
                        f"match (batch={batch}, seq_len={seq_len})"
                    )
                counts = tensor
            else:
                raise ValueError("loop_counts must be scalar, 1D, or 2D")
        if counts.numel() and int(counts.min()) < 1:
            raise ValueError("loop_counts must be at least 1")
        if counts.numel() and int(counts.max()) > max_loops:
            raise ValueError(
                f"loop_counts cannot exceed n_recurrent_loops={max_loops}"
            )
        return counts

    def _loop_plan(self, loop_counts, num_loops, batch, seq_len, device, mask=None):
        """Use the batch maximum unless an explicit execution budget is set.

        For streaming chunks with varying depths, pass the same num_loops
        across chunks so deeper loops build their history from the start.
        """
        if num_loops is not None:
            if isinstance(num_loops, bool) or not isinstance(num_loops, int):
                raise ValueError("num_loops must be an integer")
            if not 1 <= num_loops <= self.config.n_recurrent_loops:
                raise ValueError(
                    f"num_loops must be in [1, {self.config.n_recurrent_loops}]"
                )
        counts = self._normalize_loop_counts(
            num_loops if loop_counts is None else loop_counts, batch, seq_len, device
        )
        if mask is not None and mask.any():
            counts = counts.masked_fill(~mask, 1)
        max_count = int(counts.max().item()) if counts.numel() else 1
        if num_loops is not None and num_loops < max_count:
            raise ValueError(
                f"num_loops={num_loops} is smaller than the largest "
                f"loop count {max_count}"
            )
        return counts, num_loops or max_count

    def _compute_condition_table(self) -> torch.Tensor:
        vectors = []
        for spec in self.loop_table.specs:
            vectors.append(
                self.loop_conditioner(spec.progress, spec.budget)
            )
        return torch.stack(vectors, dim=0)

    def _gather_condition_rows(
        self, table: torch.Tensor, rows: torch.Tensor
    ) -> torch.Tensor:
        flat = table.index_select(0, rows.reshape(-1))
        return flat.view(*rows.shape, table.shape[-1])

    def _prepare_decode(self, counts: torch.Tensor, num_loops: int) -> _DecodePlan:
        # Generation already validated the budgets. The last valid prompt
        # token determines each row's budget for all subsequent tokens.
        table = self._compute_condition_table()
        counts = counts.to(table.device)
        base = self.loop_table.offset_table(device=table.device)[counts]
        active, seams, layers = [], [], {}
        for step in range(num_loops):
            active.append(counts > step)
            rows = base + torch.clamp(counts - 1, max=step)
            cond = self._gather_condition_rows(table, rows)
            seams.append(self.loop_seam.vectors(cond, step))
            for idx in self.config.recurrent_layer_indices:
                layers[step, idx] = self.layers[idx].loop_conditioning.vectors(cond)
        cond = self._gather_condition_rows(table, base + counts)
        for idx in self.config.output_layer_indices:
            layers[0, idx] = self.layers[idx].loop_conditioning.vectors(cond)
        return _DecodePlan(tuple(active), tuple(seams), layers)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[Dory2Cache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        cache: Optional[Dory2Cache] = None,
        use_cache: Optional[bool] = None,
        loop_counts=None,
        num_loops: Optional[int] = None,
        return_dict: Optional[bool] = None,
        _decode_plan: Optional[_DecodePlan] = None,
        **kwargs: Any,
    ):
        if return_dict is None:
            return_dict = True
        if cache is None:
            cache = past_key_values
        if use_cache is None:
            use_cache = self.config.use_cache
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Provide only one of input_ids or inputs_embeds")
        if input_ids is None and inputs_embeds is None:
            raise ValueError("input_ids or inputs_embeds is required")
        squeeze_batch = False
        if input_ids is not None:
            if not isinstance(input_ids, torch.Tensor):
                input_ids = torch.as_tensor(input_ids)
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
                squeeze_batch = True
            if input_ids.ndim != 2:
                raise ValueError("input_ids must have shape [B, T] or [T]")
            hidden_states = self.embed_tokens(input_ids)
        else:
            if not isinstance(inputs_embeds, torch.Tensor):
                raise ValueError("inputs_embeds must be a torch.Tensor")
            if inputs_embeds.ndim == 2:
                inputs_embeds = inputs_embeds.unsqueeze(0)
                squeeze_batch = True
            if inputs_embeds.ndim != 3:
                raise ValueError("inputs_embeds must have shape [B, T, H]")
            if inputs_embeds.shape[-1] != self.config.hidden_size:
                raise ValueError(
                    "inputs_embeds hidden size does not match config"
                )
            hidden_states = inputs_embeds
        batch, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        if cache is not None and not isinstance(cache, Dory2Cache):
            raise TypeError("cache must be a Dory2Cache instance")
        mask = padding_mask(
            attention_mask, batch, seq_len, device,
            cache.seen_tokens if cache is not None else 0,
        )
        if mask is not None and mask.all():
            mask = None
        if _decode_plan is None:
            normalized_counts, resolved_num_loops = self._loop_plan(
                loop_counts, num_loops, batch, seq_len, device, mask
            )
        else:
            resolved_num_loops = len(_decode_plan.active)
        # A temporary cache carries the mask to both kinds of token mixer.
        temporary_cache = cache is None and not use_cache and mask is not None
        if cache is None and (use_cache or temporary_cache):
            cache = Dory2Cache(self.config)
        if cache is not None:
            cache.start_chunk(batch, seq_len, mask)

        if _decode_plan is None:
            condition_table = self._compute_condition_table()
            offsets = self.loop_table.offset_table(device=device)
            base_rows = offsets[normalized_counts]
            output_rows = base_rows + normalized_counts

        for layer_idx in self.config.input_layer_indices:
            hidden_states = self.layers[layer_idx](
                hidden_states,
                cache=cache,
                layer_idx=layer_idx,
                loop_idx=0,
            )
        input_h = hidden_states
        state = hidden_states

        for loop_idx in range(resolved_num_loops):
            if _decode_plan is None:
                active = normalized_counts > loop_idx
                loop_rows = base_rows + torch.clamp(normalized_counts - 1, max=loop_idx)
                cond_vectors = self._gather_condition_rows(condition_table, loop_rows)
                seam_vectors = self.loop_seam.vectors(cond_vectors, loop_idx)
            else:
                active = _decode_plan.active[loop_idx]
                seam_vectors = _decode_plan.seams[loop_idx]
            loop_input = state + input_h
            x = loop_input
            if loop_idx > 0:
                x = self.loop_seam.entry(loop_input, input_h, seam_vectors)
            for layer_idx in self.config.recurrent_layer_indices:
                layer = self.layers[layer_idx]
                layer_cond = (
                    layer.loop_conditioning.vectors(cond_vectors)
                    if _decode_plan is None else _decode_plan.layers[loop_idx, layer_idx]
                )
                x = layer(
                    x,
                    cache=cache,
                    layer_idx=layer_idx,
                    loop_idx=loop_idx,
                    cond=layer_cond,
                    active=active,
                )
            new_state = self.state_update(state, x, loop_input)
            new_state = self.loop_seam.exit(
                state, new_state, seam_vectors
            )
            state = torch.where(active.unsqueeze(-1), new_state, state)

        if _decode_plan is None:
            output_cond_vectors = self._gather_condition_rows(condition_table, output_rows)
        x = state
        for layer_idx in self.config.output_layer_indices:
            layer = self.layers[layer_idx]
            layer_cond = (
                layer.loop_conditioning.vectors(output_cond_vectors)
                if _decode_plan is None else _decode_plan.layers[0, layer_idx]
            )
            x = layer(
                x,
                cache=cache,
                layer_idx=layer_idx,
                loop_idx=0,
                cond=layer_cond,
            )
        x = self.norm_f(x)
        if cache is not None:
            cache.finish_chunk()
        if temporary_cache:
            cache = None
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0)
        if squeeze_batch:
            x = x.squeeze(0)
        if not return_dict:
            return x, cache
        return Dory2BaseModelOutput(
            last_hidden_state=x, past_key_values=cache
        )


class Dory2ForCausalLM(Dory2GenerationMixin, nn.Module):
    def __init__(self, config: Dory2Config) -> None:
        super().__init__()
        self.config = config
        self.model = Dory2Model(config)
        self.lm_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        else:
            nn.init.normal_(
                self.lm_head.weight,
                mean=0.0,
                std=config.initializer_range,
            )

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, value: nn.Module) -> None:
        self.lm_head = value

    def tie_weights(self) -> None:
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[Dory2Cache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        cache: Optional[Dory2Cache] = None,
        loop_counts=None,
        num_loops: Optional[int] = None,
        return_dict: Optional[bool] = None,
        _logit_positions: Optional[torch.Tensor] = None,
        _decode_plan: Optional[_DecodePlan] = None,
        **kwargs: Any,
    ):
        if return_dict is None:
            return_dict = True
        if cache is not None and past_key_values is None:
            past_key_values = cache
        model_output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            loop_counts=loop_counts,
            num_loops=num_loops,
            return_dict=True,
            _decode_plan=_decode_plan,
        )
        hidden_states = model_output.last_hidden_state
        projected = hidden_states
        if _logit_positions is not None and labels is None:
            # Only generate() requests this. Keep full logits for training.
            rows = torch.arange(hidden_states.size(0), device=hidden_states.device)
            projected = hidden_states[rows, _logit_positions.to(rows.device)].unsqueeze(1)
        logits = self.lm_head(projected)
        loss = None
        if labels is not None:
            if not isinstance(labels, torch.Tensor):
                labels = torch.as_tensor(labels)
            labels = labels.to(logits.device)
            if labels.shape != logits.shape[:-1]:
                raise ValueError(
                    "labels shape must match input_ids/logits shape"
                )
            if attention_mask is None:
                shift_logits = logits[..., :-1, :].float()
                shift_labels = labels[..., 1:]
            else:
                # Predict the next valid token, including across padding gaps.
                mask = torch.as_tensor(attention_mask, device=logits.device)
                mask = mask.reshape(-1, mask.shape[-1])[:, -logits.shape[-2]:].bool()
                rows, cols = mask.nonzero(as_tuple=True)
                adjacent = rows[1:] == rows[:-1]
                shift_logits = logits.reshape(*mask.shape, -1)[
                    rows[:-1][adjacent], cols[:-1][adjacent]
                ].float()
                shift_labels = labels.reshape(mask.shape)[
                    rows[1:][adjacent], cols[1:][adjacent]
                ]
            if shift_labels.numel() == 0 or (shift_labels == -100).all():
                loss = logits.sum() * 0.0
            else:
                loss = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.shape[-1]),
                    shift_labels.reshape(-1).to(shift_logits.device),
                    ignore_index=-100,
                )
        if not return_dict:
            if labels is not None:
                return (loss, logits, model_output.past_key_values)
            return (logits, model_output.past_key_values)
        return Dory2CausalLMOutput(
            logits=logits,
            past_key_values=model_output.past_key_values,
            loss=loss,
            hidden_states=hidden_states,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.Tensor,
        past_key_values: Optional[Dory2Cache] = None,
        loop_counts=None,
        num_loops: Optional[int] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        if past_key_values is not None and past_key_values._batch_size is not None:
            input_ids = input_ids[:, -1:]
            if isinstance(loop_counts, torch.Tensor) and loop_counts.ndim == 2:
                loop_counts = loop_counts[:, -1:]
        return {
            "input_ids": input_ids,
            "attention_mask": kwargs.get("attention_mask"),
            "past_key_values": past_key_values,
            "loop_counts": loop_counts,
            "num_loops": num_loops,
            "use_cache": True,
        }

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str, **kwargs: Any):
        from .weights import from_pretrained

        return from_pretrained(
            cls, pretrained_model_name_or_path, **kwargs
        )

    def save_pretrained(
        self,
        save_directory: str,
        safe_serialization: bool = True,
        **kwargs: Any,
    ) -> str:
        from .weights import save_pretrained

        return save_pretrained(
            self,
            save_directory,
            safe_serialization=safe_serialization,
            **kwargs,
        )
