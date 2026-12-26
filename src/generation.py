from __future__ import annotations

from typing import Any, List, Optional, Set

import torch
import torch.nn.functional as F

from .cache import Dory2Cache, padding_mask


def sample_next_token(
    logits: torch.Tensor,
    *,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, vocab]")
    if not do_sample:
        return torch.argmax(logits, dim=-1)
    if temperature is None:
        temperature = 1.0
    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    logits = logits.float() / float(temperature)
    if top_k is not None and top_k > 0:
        k = min(int(top_k), logits.shape[-1])
        top_values, top_indices = torch.topk(logits, k, dim=-1)
        filtered = torch.full_like(logits, float("-inf"))
        filtered.scatter_(1, top_indices, top_values)
        logits = filtered
    if top_p is not None and top_p < 1.0:
        if top_p <= 0.0:
            raise ValueError(f"top_p must be positive, got {top_p}")
        sorted_logits, sorted_indices = torch.sort(
            logits, descending=True, dim=-1
        )
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > float(top_p)
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        sampled = torch.multinomial(
            probs, num_samples=1, generator=generator
        )
        return sorted_indices.gather(1, sampled).squeeze(-1)
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)


def _normalize_eos(eos_token_id) -> List[int]:
    if eos_token_id is None:
        return []
    if isinstance(eos_token_id, (list, tuple, set)):
        return [int(token) for token in eos_token_id]
    return [int(eos_token_id)]


class Dory2GenerationMixin:
    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: Optional[int] = None,
        max_length: Optional[int] = None,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None,
        eos_token_id=None,
        pad_token_id: Optional[int] = None,
        loop_counts=None,
        num_loops: Optional[int] = None,
        use_cache: bool = True,
        generator: Optional[torch.Generator] = None,
        min_new_tokens: int = 0,
        **kwargs: Any,
    ) -> torch.Tensor:
        if input_ids is None:
            raise ValueError("input_ids is required for generate")
        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.as_tensor(input_ids)
        squeeze_batch = input_ids.ndim == 1
        if squeeze_batch:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [B, T] or [T]")
        batch_size, prompt_len = input_ids.shape
        if max_new_tokens is None:
            if max_length is not None:
                max_new_tokens = int(max_length) - prompt_len
            else:
                max_new_tokens = 20
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative")
        if min_new_tokens < 0:
            raise ValueError("min_new_tokens must be nonnegative")
        if max_new_tokens == 0:
            return input_ids.squeeze(0).clone() if squeeze_batch else input_ids.clone()

        config = self.config
        if eos_token_id is None:
            eos_token_id = getattr(config, "eos_token_id", None)
        eos_ids = _normalize_eos(eos_token_id)
        eos_set: Set[int] = set(eos_ids)
        if pad_token_id is None:
            pad_token_id = getattr(config, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = eos_ids[0] if eos_ids else 0

        device = input_ids.device
        model_device = next(self.parameters()).device
        if device != model_device:
            input_ids = input_ids.to(model_device)
            device = model_device

        model = self.model
        mask = padding_mask(attention_mask, batch_size, prompt_len, device)
        counts_initial, resolved_num_loops = model._loop_plan(
            loop_counts, num_loops, batch_size, prompt_len, device, mask
        )
        decode_counts = counts_initial[:, -1:].contiguous()
        last = torch.full((batch_size,), prompt_len - 1, dtype=torch.long, device=device)
        if mask is not None:
            if not mask.any(dim=1).all():
                raise ValueError("attention_mask must include a token in every prompt")
            positions = torch.arange(prompt_len, device=device).expand_as(mask)
            last = positions.masked_fill(~mask, -1).max(dim=1).values
            decode_counts = counts_initial.gather(1, last[:, None])
        sequence_counts = counts_initial
        sequences = input_ids
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        cache: Optional[Dory2Cache] = Dory2Cache(config) if use_cache else None

        decode_plan = None
        for step in range(max_new_tokens):
            if use_cache:
                if step == 0:
                    output = self(
                        input_ids=sequences,
                        attention_mask=mask,
                        _logit_positions=last,
                        past_key_values=cache,
                        loop_counts=counts_initial,
                        num_loops=resolved_num_loops,
                        use_cache=True,
                    )
                    cache = output.past_key_values
                else:
                    if decode_plan is None:
                        decode_plan = model._prepare_decode(decode_counts, resolved_num_loops)
                    output = self(
                        input_ids=sequences[:, -1:],
                        _decode_plan=decode_plan,
                        past_key_values=cache,
                        loop_counts=decode_counts,
                        num_loops=resolved_num_loops,
                        use_cache=True,
                    )
                    cache = output.past_key_values
            else:
                output = self(
                    input_ids=sequences,
                    attention_mask=mask,
                    _logit_positions=last,
                    loop_counts=sequence_counts,
                    num_loops=resolved_num_loops,
                    use_cache=False,
                )
            logits = output.logits[:, -1, :].float()
            if step < min_new_tokens and eos_set:
                for token_id in eos_set:
                    if 0 <= token_id < logits.shape[-1]:
                        logits[:, token_id] = float("-inf")
            next_token = sample_next_token(
                logits,
                do_sample=do_sample,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                generator=generator,
            )
            if step and batch_size > 1 and eos_set:
                next_token = torch.where(
                    finished,
                    torch.full_like(next_token, int(pad_token_id)),
                    next_token,
                )
            if eos_set:
                is_eos = torch.zeros(
                    batch_size, dtype=torch.bool, device=device
                )
                for token_id in eos_set:
                    is_eos |= next_token == token_id
                finished = finished | is_eos
            sequences = torch.cat([sequences, next_token.unsqueeze(1)], dim=1)
            if not use_cache:
                # The next token is appended after any right padding.
                if step == 0:
                    last = torch.full_like(last, -1)
                if mask is not None:
                    mask = torch.cat((mask, mask.new_ones((batch_size, 1))), dim=1)
                sequence_counts = torch.cat(
                    [sequence_counts, decode_counts], dim=1
                )
            if eos_set and bool(finished.all()):
                break

        if squeeze_batch:
            return sequences.squeeze(0)
        return sequences
