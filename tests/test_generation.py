from __future__ import annotations

import pytest
import torch

from conftest import build_tiny_model
from src import sample_next_token


def _prompt(batch=2, seq_len=4, vocab=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, vocab, (batch, seq_len), generator=generator)


@pytest.mark.parametrize(
    "loop_counts",
    [
        None,
        1,
        3,
        torch.tensor([1, 3]),
        torch.tensor([[1, 2, 3, 1], [4, 3, 2, 1]]),
    ],
)
def test_generate_cached_matches_uncached(loop_counts):
    model = build_tiny_model(seed=30, std=0.08)
    prompt = _prompt(batch=2, seq_len=4, seed=31)
    cached = model.generate(
        prompt,
        max_new_tokens=4,
        loop_counts=loop_counts,
        use_cache=True,
    )
    uncached = model.generate(
        prompt,
        max_new_tokens=4,
        loop_counts=loop_counts,
        use_cache=False,
    )
    assert torch.equal(cached, uncached)
    assert cached.shape == (2, 8)


def test_generate_single_sequence_and_input_conversion():
    model = build_tiny_model(seed=32)
    prompt = _prompt(batch=1, seq_len=3, seed=33)[0]
    cached = model.generate(prompt, max_new_tokens=3)
    uncached = model.generate(prompt, max_new_tokens=3, use_cache=False)
    assert cached.shape == (6,)
    assert torch.equal(cached, uncached)
    from_list = model.generate([1, 2, 3], max_new_tokens=3)
    assert from_list.shape == (6,)
    no_new = model.generate(prompt, max_new_tokens=0)
    assert torch.equal(no_new, prompt)
    assert no_new is not prompt
    batch_no_new = model.generate(prompt.unsqueeze(0), max_new_tokens=0)
    assert torch.equal(batch_no_new, prompt.unsqueeze(0))


def test_generate_sampling_is_deterministic_and_matches_uncached():
    model = build_tiny_model(seed=34, std=0.08)
    prompt = _prompt(batch=2, seq_len=3, seed=35)
    kwargs = dict(
        max_new_tokens=3,
        do_sample=True,
        temperature=0.8,
        top_k=10,
        top_p=0.9,
        loop_counts=torch.tensor([2, 4]),
    )
    generator_a = torch.Generator().manual_seed(123)
    generator_b = torch.Generator().manual_seed(123)
    cached = model.generate(
        prompt, generator=generator_a, use_cache=True, **kwargs
    )
    uncached = model.generate(
        prompt, generator=generator_b, use_cache=False, **kwargs
    )
    assert torch.equal(cached, uncached)
    eager = model.generate(
        prompt,
        generator=torch.Generator().manual_seed(123),
        use_cache=True,
        **kwargs,
    )
    assert torch.equal(cached, eager)


def test_generate_without_top_p_or_top_k_sampling():
    model = build_tiny_model(seed=36)
    prompt = _prompt(batch=1, seq_len=2, seed=37)
    first = model.generate(
        prompt,
        max_new_tokens=2,
        do_sample=True,
        temperature=1.0,
        generator=torch.Generator().manual_seed(7),
    )
    second = model.generate(
        prompt,
        max_new_tokens=2,
        do_sample=True,
        temperature=1.0,
        generator=torch.Generator().manual_seed(7),
    )
    assert torch.equal(first, second)


def test_generate_max_length_min_new_and_errors():
    model = build_tiny_model(seed=38)
    prompt = _prompt(batch=2, seq_len=3, seed=39)
    result = model.generate(prompt, max_length=5)
    assert result.shape == (2, 5)
    with pytest.raises(ValueError, match="max_new_tokens"):
        model.generate(prompt, max_new_tokens=-1)
    with pytest.raises(ValueError, match="required"):
        model.generate()
    with pytest.raises(ValueError, match="min_new_tokens"):
        model.generate(prompt, max_new_tokens=2, min_new_tokens=-1)
    with pytest.raises(ValueError, match="shape"):
        model.generate(torch.zeros((1, 2, 3), dtype=torch.long))
    with pytest.raises(ValueError, match="max_new_tokens"):
        model.generate(prompt, max_length=1)
    limited = model.generate(
        prompt,
        max_new_tokens=2,
        min_new_tokens=2,
        eos_token_id=0,
        use_cache=False,
    )
    assert limited.shape[0] == 2
    assert limited.shape[1] >= 4


def test_generate_eos_stopping_padding_and_config_default():
    model = build_tiny_model(seed=40, std=0.08)
    prompt = _prompt(batch=2, seq_len=3, seed=41)
    baseline = model.generate(
        prompt, max_new_tokens=1, use_cache=False
    )
    first_tokens = baseline[:, -1]
    if int(first_tokens[0]) == int(first_tokens[1]):
        for seed in range(42, 80):
            model = build_tiny_model(seed=seed, std=0.08)
            baseline = model.generate(
                prompt, max_new_tokens=1, use_cache=False
            )
            first_tokens = baseline[:, -1]
            if int(first_tokens[0]) != int(first_tokens[1]):
                break
    assert int(first_tokens[0]) != int(first_tokens[1])
    eos_id = int(first_tokens[0])
    pad_id = 63
    generated = model.generate(
        prompt,
        max_new_tokens=4,
        eos_token_id=[eos_id],
        pad_token_id=pad_id,
        use_cache=True,
    )
    assert generated.shape[0] == 2
    assert generated.shape[1] >= 4
    assert int(generated[0, 3]) == eos_id
    if generated.shape[1] > 4:
        assert (generated[0, 4:] == pad_id).all()
    immediate = model.generate(
        prompt,
        max_new_tokens=3,
        eos_token_id=[int(first_tokens[0]), int(first_tokens[1])],
        use_cache=False,
    )
    assert immediate.shape == (2, 4)
    assert immediate[:, -1].tolist() == [
        int(first_tokens[0]),
        int(first_tokens[1]),
    ]
    model.config.eos_token_id = int(first_tokens[0])
    default_eos = model.generate(
        prompt, max_new_tokens=2, pad_token_id=pad_id, use_cache=False
    )
    assert default_eos.shape[0] == 2
    assert int(default_eos[0, 3]) == int(first_tokens[0])


def test_generate_last_loop_mode_row_independence_and_determinism():
    model = build_tiny_model(
        seed=44, std=0.08, recurrent_kv_cache_mode="last_loop"
    )
    prompt = _prompt(batch=2, seq_len=4, seed=45)
    counts = torch.tensor([1, 3])
    batched = model.generate(
        prompt,
        max_new_tokens=3,
        loop_counts=counts,
        use_cache=True,
    )
    for row in range(2):
        single = model.generate(
            prompt[row : row + 1],
            max_new_tokens=3,
            loop_counts=int(counts[row]),
            use_cache=True,
        )
        assert torch.equal(batched[row : row + 1], single)
    uncached = model.generate(
        prompt,
        max_new_tokens=3,
        loop_counts=counts,
        use_cache=False,
    )
    assert uncached.shape == (2, 7)
    again = model.generate(
        prompt,
        max_new_tokens=3,
        loop_counts=counts,
        use_cache=True,
    )
    assert torch.equal(batched, again)


def test_sample_next_token_helpers():
    logits = torch.tensor(
        [[0.0, 2.0, 1.0, -1.0], [4.0, 1.0, 3.0, 0.0]]
    )
    assert sample_next_token(logits).tolist() == [1, 0]
    assert sample_next_token(logits, do_sample=True, top_k=1).tolist() == [
        1,
        0,
    ]
    assert sample_next_token(
        logits, do_sample=True, temperature=0.5, top_p=0.01
    ).tolist() == [1, 0]
    generator = torch.Generator().manual_seed(3)
    sampled = sample_next_token(
        logits,
        do_sample=True,
        temperature=1.0,
        top_k=3,
        top_p=0.95,
        generator=generator,
    )
    assert sampled.shape == (2,)
    assert sampled.dtype == torch.long
    assert sample_next_token(
        logits,
        do_sample=True,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        generator=torch.Generator().manual_seed(0),
    ).shape == (2,)
    with pytest.raises(ValueError, match="temperature"):
        sample_next_token(logits, do_sample=True, temperature=0.0)
    with pytest.raises(ValueError, match="top_p"):
        sample_next_token(logits, do_sample=True, top_p=0.0)
    with pytest.raises(ValueError, match="shape"):
        sample_next_token(torch.zeros(3))


@pytest.mark.parametrize("use_cache", [True, False])
def test_generate_ignores_left_and_right_padding(use_cache):
    model = build_tiny_model(seed=84)
    ids = torch.tensor([[0, 0, 1, 2], [3, 4, 5, 0]])
    counts = torch.tensor([[4, 4, 1, 2], [3, 3, 3, 4]])
    kwargs = dict(max_new_tokens=4, use_cache=use_cache, eos_token_id=[])
    actual = model.generate(ids, attention_mask=ids.ne(0), loop_counts=counts, **kwargs)
    for row in range(2):
        valid = ids[row].ne(0)
        expected = model.generate(ids[row, valid], loop_counts=counts[row, valid], **kwargs)
        assert torch.equal(actual[row, -4:], expected[-4:])
    with pytest.raises(ValueError, match="attention_mask"):
        model.generate([0, 0], attention_mask=[0, 0])


def test_generation_reuses_decode_conditioning_only_within_one_request():
    model = build_tiny_model(seed=23).eval()
    calls = []
    head_inputs = []
    model.model.loop_conditioner.register_forward_hook(
        lambda module, args, output: calls.append(args)
    )
    model.lm_head.register_forward_pre_hook(
        lambda module, args: head_inputs.append(args[0].shape)
    )
    ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
    for budgets in ([1, 3], [4, 2]):
        model.generate(ids, attention_mask=ids.ne(0), loop_counts=budgets,
                       max_new_tokens=5, eos_token_id=[])
    # One full table for prefill and one for decode per request.
    assert len(calls) == 4 * len(model.model.loop_table)
    assert head_inputs == [(2, 1, model.config.hidden_size)] * 10
    # Regular forward passes must still return all logits and gradients.
    output = model(ids, labels=ids, use_cache=False)
    assert output.logits.shape == (2, 3, model.config.vocab_size)
    output.loss.backward()
    assert model.model.loop_conditioner.mlp[0].weight.grad is not None


def test_decode_conditioning_matches_regular_forward_with_padding():
    model = build_tiny_model(seed=55, std=0.13).eval()
    ids = torch.tensor([[0, 1, 2], [3, 4, 0]])
    counts = torch.tensor([[1, 3, 2], [3, 1, 4]])
    mask = ids.ne(0)
    with torch.no_grad():
        plan = model.model._prepare_decode(torch.tensor([[2], [1]]), 3)
        caches = [
            model(ids, attention_mask=mask, loop_counts=counts, use_cache=True).cache
            for _ in range(2)
        ]
        for token in (7, 12, 16):
            step = torch.full((2, 1), token)
            expected = model(step, cache=caches[0], loop_counts=[2, 1], num_loops=3)
            actual = model(step, cache=caches[1], _decode_plan=plan)
            torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
