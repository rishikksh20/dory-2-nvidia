from __future__ import annotations

import copy
import math

import pytest
import torch

from conftest import build_tiny_model, randomize, tiny_config
from src import (
    Dory2Cache,
    Dory2Config,
    Dory2ForCausalLM,
    Dory2LoopConditioner,
    Dory2LoopTable,
    Dory2Model,
)


def _make_inputs(batch=2, seq_len=5, vocab=64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, vocab, (batch, seq_len), generator=generator
    )


def test_model_forward_shapes_and_cache_flags():
    model = build_tiny_model(seed=0)
    input_ids = _make_inputs()
    output = model(input_ids)
    assert output.logits.shape == (2, 5, 64)
    assert output.past_key_values is not None
    assert output.past_key_values is output.cache
    assert output.loss is None
    assert output.hidden_states.shape == (2, 5, 32)

    no_cache = model(input_ids, use_cache=False)
    assert no_cache.past_key_values is None
    torch.testing.assert_close(output.logits, no_cache.logits)

    model_output = model.model(input_ids, use_cache=True)
    assert model_output.last_hidden_state.shape == (2, 5, 32)
    assert model_output.past_key_values is model_output.cache
    torch.testing.assert_close(
        model_output.last_hidden_state, output.hidden_states
    )

    single = model(input_ids[0], use_cache=False)
    assert single.logits.shape == (5, 64)
    torch.testing.assert_close(single.logits, no_cache.logits[0])

    embeddings = model.model.embed_tokens(input_ids)
    embedded_output = model(inputs_embeds=embeddings, use_cache=False)
    torch.testing.assert_close(embedded_output.logits, no_cache.logits)


def test_loss_and_backward():
    model = build_tiny_model(seed=1)
    input_ids = _make_inputs(batch=2, seq_len=4, seed=3)
    labels = input_ids.clone()
    labels[0, 0] = -100
    output = model(
        input_ids, labels=labels, use_cache=False
    )
    assert output.loss is not None
    assert output.loss.ndim == 0
    assert torch.isfinite(output.loss)
    output.loss.backward()
    for parameter in (
        model.model.embed_tokens.weight,
        model.lm_head.weight,
        model.model.layers[0].mixer.q_proj.weight,
        model.model.layers[1].mixer.q_proj.weight,
        model.model.layers[0].mixer.dt_bias,
        model.model.loop_conditioner.mlp[0].weight,
        model.model.loop_seam.entry_gamma.weight,
        model.model.state_update.proj.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0


def test_fresh_init_is_loop_count_invariant():
    model = Dory2ForCausalLM(tiny_config())
    input_ids = _make_inputs(batch=2, seq_len=6, seed=4)
    with torch.inference_mode():
        reference = model(
            input_ids, loop_counts=1, use_cache=False
        ).logits
        for count in (2, 3, 4):
            output = model(
                input_ids, loop_counts=count, use_cache=False
            ).logits
            assert torch.equal(output, reference)
        counted = model(
            input_ids,
            loop_counts=torch.tensor([1, 3]),
            use_cache=False,
        ).logits
        assert torch.equal(counted, reference)
        short = model(
            input_ids, loop_counts=1, num_loops=1, use_cache=False
        ).logits
        assert torch.equal(short, reference)
        long = model(
            input_ids, loop_counts=1, num_loops=4, use_cache=False
        ).logits
        assert torch.equal(long, reference)


def test_random_init_loop_counts_change_outputs():
    model = build_tiny_model(seed=5, std=0.08)
    input_ids = _make_inputs(batch=2, seq_len=6, seed=6)
    with torch.inference_mode():
        one = model(
            input_ids, loop_counts=1, use_cache=False
        ).logits
        four = model(
            input_ids, loop_counts=4, use_cache=False
        ).logits
        assert (one - four).abs().max().item() > 1e-4
        three = model(
            input_ids, loop_counts=3, use_cache=False
        ).logits
        assert (three - four).abs().max().item() > 1e-4


def test_per_row_loop_counts_and_batch_independence():
    model = build_tiny_model(seed=7)
    input_ids = _make_inputs(batch=2, seq_len=5, seed=8)
    counts = torch.tensor([1, 3])
    with torch.inference_mode():
        batched = model(
            input_ids, loop_counts=counts, use_cache=False
        ).logits
        repeated = model(
            input_ids,
            loop_counts=counts.view(2, 1).expand(2, 5),
            use_cache=False,
        ).logits
        torch.testing.assert_close(batched, repeated)
        for row in range(2):
            separate = model(
                input_ids[row : row + 1],
                loop_counts=int(counts[row]),
                use_cache=False,
            ).logits
            torch.testing.assert_close(batched[row : row + 1], separate)
        token_counts = torch.tensor(
            [[1, 2, 3, 4, 2], [4, 3, 2, 1, 3]]
        )
        token_output = model(
            input_ids, loop_counts=token_counts, use_cache=False
        ).logits
        for row in range(2):
            separate_tokens = model(
                input_ids[row : row + 1],
                loop_counts=token_counts[row],
                use_cache=False,
            ).logits
            torch.testing.assert_close(
                token_output[row : row + 1], separate_tokens
            )


@pytest.mark.parametrize(
    "bad_counts,match",
    [
        (0, "at least 1"),
        (5, "cannot exceed"),
        (True, "integers"),
        (1.5, "integers"),
        (torch.tensor([1.0, 2.0]), "integers"),
        (torch.tensor([1, 2, 3, 4, 5, 6]), "incompatible"),
        (torch.tensor([[1, 2]]), "does not match"),
        (torch.ones(2, 2, 1, dtype=torch.long), "scalar, 1D, or 2D"),
    ],
)
def test_invalid_loop_counts(bad_counts, match):
    model = build_tiny_model(seed=9)
    input_ids = _make_inputs(batch=2, seq_len=5, seed=10)
    with pytest.raises(ValueError, match=match):
        model(input_ids, loop_counts=bad_counts, use_cache=False)


def test_num_loops_validation():
    model = build_tiny_model(seed=9)
    input_ids = _make_inputs(batch=1, seq_len=4, seed=10)
    with pytest.raises(ValueError, match="must be in"):
        model(input_ids, num_loops=0, use_cache=False)
    with pytest.raises(ValueError, match="must be in"):
        model(input_ids, num_loops=5, use_cache=False)
    with pytest.raises(ValueError, match="integer"):
        model(input_ids, num_loops=True, use_cache=False)
    with pytest.raises(ValueError, match="smaller"):
        model(
            input_ids,
            loop_counts=3,
            num_loops=2,
            use_cache=False,
        )


def test_input_validation():
    model = build_tiny_model(seed=11)
    with pytest.raises(ValueError, match="only one"):
        model(
            input_ids=torch.zeros((1, 2), dtype=torch.long),
            inputs_embeds=torch.zeros((1, 2, 32)),
        )
    with pytest.raises(ValueError, match="required"):
        model()
    with pytest.raises(ValueError, match="inputs_embeds"):
        model(inputs_embeds=torch.zeros((1, 2, 31)))
    with pytest.raises(ValueError, match="shape"):
        model(input_ids=torch.zeros((1, 2, 3), dtype=torch.long))
    with pytest.raises(TypeError, match="Dory2Cache"):
        model(
            input_ids=torch.zeros((1, 2), dtype=torch.long),
            past_key_values=object(),
        )


def test_return_dict_false():
    model = build_tiny_model(seed=12)
    input_ids = _make_inputs(batch=2, seq_len=4, seed=13)
    with torch.inference_mode():
        logits, cache = model(input_ids, return_dict=False, use_cache=True)
        assert logits.shape == (2, 4, 64)
        assert isinstance(cache, Dory2Cache)
        hidden, base_cache = model.model(
            input_ids, return_dict=False, use_cache=True
        )
        assert hidden.shape == (2, 4, 32)
        assert isinstance(base_cache, Dory2Cache)
        loss, labeled_logits, _ = model(
            input_ids,
            labels=input_ids,
            return_dict=False,
            use_cache=False,
        )
        assert loss.ndim == 0
        torch.testing.assert_close(logits, labeled_logits)


def test_per_loop_cache_matches_uncached():
    model = build_tiny_model(seed=14)
    tokens = _make_inputs(batch=2, seq_len=8, seed=15)
    cache = Dory2Cache(model.config)
    with torch.inference_mode():
        uncached = model(tokens, use_cache=False).logits
        chunks = [(0, 3), (3, 5), (5, 8)]
        outputs = []
        for start, end in chunks:
            output = model(
                tokens[:, start:end],
                past_key_values=cache,
                use_cache=True,
            )
            outputs.append(output.logits)
        cached = torch.cat(outputs, dim=1)
        torch.testing.assert_close(cached, uncached, atol=1e-5, rtol=1e-5)
        recurrent_attention = [
            index
            for index, kind in enumerate(model.config.layer_types)
            if kind == "full_attention"
            and model.config.is_recurrent_layer(index)
        ]
        assert len(recurrent_attention) == 1
        expected_kv_slots = len(
            [
                kind
                for kind in model.config.layer_types
                if kind == "full_attention"
            ]
        ) + len(recurrent_attention) * (model.config.n_recurrent_loops - 1)
        assert len(cache.kv_cache) == expected_kv_slots
        gdp_layers = [
            index
            for index, kind in enumerate(model.config.layer_types)
            if kind == "linear_attention"
        ]
        recurrent_gdp = [
            index
            for index in gdp_layers
            if model.config.is_recurrent_layer(index)
        ]
        expected_gdp_slots = (
            len(gdp_layers) - len(recurrent_gdp)
            + len(recurrent_gdp) * model.config.n_recurrent_loops
        )
        assert len(cache.gdp_cache) == expected_gdp_slots
        reuse = model(
            tokens[:, :3],
            past_key_values=cache,
            use_cache=True,
        )
        assert reuse.logits.shape == (2, 3, 64)


def test_per_loop_cache_with_per_row_counts_matches_uncached():
    model = build_tiny_model(seed=16)
    tokens = _make_inputs(batch=2, seq_len=7, seed=17)
    counts = torch.tensor([[1, 2, 3, 4, 3, 2, 1], [4, 3, 2, 1, 2, 3, 4]])
    with torch.inference_mode():
        uncached = model(
            tokens, loop_counts=counts, use_cache=False
        ).logits
        cache = Dory2Cache(model.config)
        outputs = []
        for start, end in ((0, 2), (2, 6), (6, 7)):
            outputs.append(
                model(
                    tokens[:, start:end],
                    loop_counts=counts[:, start:end],
                    past_key_values=cache,
                    use_cache=True,
                ).logits
            )
        torch.testing.assert_close(
            torch.cat(outputs, dim=1), uncached, atol=1e-5, rtol=1e-5
        )


def test_last_loop_cache_matches_reference_shared_semantics():
    reference = build_tiny_model(
        seed=18, recurrent_kv_cache_mode="per_loop"
    )
    shared = build_tiny_model(
        seed=18, recurrent_kv_cache_mode="last_loop"
    )
    tokens = _make_inputs(batch=2, seq_len=9, seed=19)
    reference_cache = Dory2Cache(reference.config)
    shared_cache = Dory2Cache(shared.config)
    chunks = [(0, 3), (3, 4), (4, 7), (7, 9)]
    with torch.inference_mode():
        for start, end in chunks:
            chunk = tokens[:, start:end]
            reference_logits = reference(
                chunk,
                past_key_values=reference_cache,
                use_cache=True,
            ).logits
            shared_logits = shared(
                chunk,
                past_key_values=shared_cache,
                use_cache=True,
            ).logits
            torch.testing.assert_close(
                shared_logits, reference_logits, atol=1e-5, rtol=1e-5
            )
            for layer_idx in reference.config.recurrent_layer_indices:
                if reference.config.layer_types[layer_idx] != "full_attention":
                    continue
                final_key, final_value = reference_cache.kv_cache[
                    (layer_idx, reference.config.n_recurrent_loops - 1)
                ]
                for loop_idx in range(reference.config.n_recurrent_loops):
                    reference_cache.kv_cache[(layer_idx, loop_idx)] = (
                        final_key.clone(),
                        final_value.clone(),
                    )
        recurrent_attention = [
            index
            for index, kind in enumerate(shared.config.layer_types)
            if kind == "full_attention"
            and shared.config.is_recurrent_layer(index)
        ]
        outside_attention = len(
            [
                kind
                for kind in shared.config.layer_types
                if kind == "full_attention"
            ]
        ) - len(recurrent_attention)
        assert len(shared_cache.kv_cache) == (
            outside_attention + len(recurrent_attention)
        )
        assert len(reference_cache.kv_cache) == (
            outside_attention
            + len(recurrent_attention) * shared.config.n_recurrent_loops
        )


def test_last_loop_cache_active_mask_per_row():
    model = build_tiny_model(
        seed=20, recurrent_kv_cache_mode="last_loop"
    )
    tokens = _make_inputs(batch=2, seq_len=6, seed=21)
    counts = torch.tensor([1, 3])
    with torch.inference_mode():
        cache = Dory2Cache(model.config)
        outputs = []
        for start, end in ((0, 2), (2, 5), (5, 6)):
            outputs.append(
                model(
                    tokens[:, start:end],
                    loop_counts=counts,
                    past_key_values=cache,
                    use_cache=True,
                ).logits
            )
        chunked = torch.cat(outputs, dim=1)
        standalone_outputs = []
        single_caches = []
        for row in range(2):
            single_cache = Dory2Cache(model.config)
            row_outputs = []
            for start, end in ((0, 2), (2, 5), (5, 6)):
                row_outputs.append(
                    model(
                        tokens[row : row + 1, start:end],
                        loop_counts=int(counts[row]),
                        past_key_values=single_cache,
                        use_cache=True,
                    ).logits
                )
            standalone_outputs.append(torch.cat(row_outputs, dim=1))
            single_caches.append(single_cache)
            torch.testing.assert_close(
                chunked[row : row + 1], standalone_outputs[row]
            )
        uncached_row0 = model(
            tokens[:1], loop_counts=1, use_cache=False
        ).logits
        torch.testing.assert_close(
            chunked[:1], uncached_row0, atol=1e-5, rtol=1e-5
        )
        for layer_idx in model.config.recurrent_layer_indices:
            if model.config.layer_types[layer_idx] != "full_attention":
                continue
            shared_key, shared_value = cache.kv_cache[(layer_idx, 0)]
            for row in range(2):
                single_key, single_value = single_caches[row].kv_cache[
                    (layer_idx, 0)
                ]
                torch.testing.assert_close(
                    shared_key[row : row + 1], single_key
                )
                torch.testing.assert_close(
                    shared_value[row : row + 1], single_value
                )


def test_last_loop_cache_with_per_token_counts():
    model = build_tiny_model(
        seed=22, recurrent_kv_cache_mode="last_loop"
    )
    tokens = _make_inputs(batch=2, seq_len=7, seed=23)
    counts = torch.tensor(
        [[1, 2, 3, 4, 3, 2, 1], [4, 3, 2, 1, 2, 3, 4]]
    )
    with torch.inference_mode():
        cache = Dory2Cache(model.config)
        outputs = []
        for start, end in ((0, 2), (2, 6), (6, 7)):
            outputs.append(
                model(
                    tokens[:, start:end],
                    loop_counts=counts[:, start:end],
                    past_key_values=cache,
                    use_cache=True,
                ).logits
            )
        chunked = torch.cat(outputs, dim=1)
        for row in range(2):
            single_cache = Dory2Cache(model.config)
            row_outputs = []
            for start, end in ((0, 2), (2, 6), (6, 7)):
                row_outputs.append(
                    model(
                        tokens[row : row + 1, start:end],
                        loop_counts=counts[row, start:end],
                        past_key_values=single_cache,
                        use_cache=True,
                    ).logits
                )
            torch.testing.assert_close(
                chunked[row : row + 1], torch.cat(row_outputs, dim=1)
            )


def test_cache_validation_and_clear():
    model = build_tiny_model(seed=24)
    tokens = _make_inputs(batch=2, seq_len=4, seed=25)
    cache = Dory2Cache(model.config)
    model(tokens, past_key_values=cache, use_cache=True)
    with pytest.raises(ValueError, match="does not match expected"):
        model(
            tokens[:1], past_key_values=cache, use_cache=True
        )
    cache.clear()
    assert len(cache) == 0
    fresh = model(
        tokens, past_key_values=cache, use_cache=True
    )
    baseline = model(tokens, use_cache=False)
    torch.testing.assert_close(fresh.logits, baseline.logits)


def test_input_output_embeddings_and_tie_weights():
    config = tiny_config(tie_word_embeddings=True)
    model = Dory2ForCausalLM(config)
    assert (
        model.get_output_embeddings().weight
        is model.get_input_embeddings().weight
    )
    source = model.get_output_embeddings()
    replacement = torch.nn.Linear(32, 64, bias=False)
    model.set_output_embeddings(replacement)
    assert model.get_output_embeddings() is replacement
    model.tie_weights()
    assert (
        model.lm_head.weight is model.model.embed_tokens.weight
    )
    assert source is not None
    embed = model.get_input_embeddings()
    new_embed = torch.nn.Embedding(64, 32)
    model.set_input_embeddings(new_embed)
    assert model.get_input_embeddings() is new_embed
    assert embed is not None
    untied = Dory2ForCausalLM(tiny_config(tie_word_embeddings=False))
    assert (
        untied.lm_head.weight is not untied.model.embed_tokens.weight
    )


def test_loop_conditioner_values_match_formula():
    torch.manual_seed(26)
    conditioner = Dory2LoopConditioner(8)
    progress, budget = 0.25, 0.75
    half = 4
    freqs = torch.exp(
        -math.log(100.0) * torch.arange(half, dtype=torch.float32) / half
    )
    progress_features = torch.cat(
        [
            torch.cos(progress * freqs * 100.0),
            torch.sin(progress * freqs * 100.0),
        ]
    )
    budget_features = torch.cat(
        [
            torch.cos(budget * freqs * 100.0),
            torch.sin(budget * freqs * 100.0),
        ]
    )
    expected = conditioner.mlp(
        torch.cat([progress_features, budget_features])
    )
    actual = conditioner(progress, budget)
    torch.testing.assert_close(actual, expected)


def test_condition_table_and_row_mapping_in_model():
    model = build_tiny_model(seed=27)
    table = model.model.loop_table
    assert isinstance(table, Dory2LoopTable)
    assert len(table) == 14
    token_table = model.model._compute_condition_table()
    assert token_table.shape == (14, 16)
    output_table = model.model.loop_table.offset_table()[1:] + torch.arange(
        1, 5
    )
    assert output_table.tolist() == [1, 4, 8, 13]
    assert model.config.loop_conditioning_max_loops == 4


def test_meta_4b_parameter_inventory():
    with torch.device("meta"):
        model = Dory2ForCausalLM(Dory2Config())
    total = sum(parameter.numel() for parameter in model.parameters())
    assert total == 4_116_202_816
    state = model.state_dict()
    assert len(state) == 774
    expected_shapes = {
        "model.embed_tokens.weight": (131072, 3072),
        "model.layers.0.norm.weight": (3072,),
        "model.layers.0.mixer.A_log": (96,),
        "model.layers.0.mixer.dt_bias": (96,),
        "model.layers.0.mixer.conv1d.weight": (11264, 1, 4),
        "model.layers.0.mixer.q_proj.weight": (512, 3072),
        "model.layers.0.mixer.v_proj.weight": (9216, 3072),
        "model.layers.0.mixer.k_proj.weight": (1536, 3072),
        "model.layers.5.mixer.q_proj.weight": (3072, 3072),
        "model.layers.5.mixer.k_proj.weight": (1024, 3072),
        "model.layers.5.mixer.v_proj.weight": (1024, 3072),
        "model.layers.5.mixer.o_proj.weight": (3072, 3072),
        "model.layers.14.loop_conditioning.gamma_head.weight": (
            3072,
            256,
        ),
        "model.layers.14.loop_conditioning.down_proj.weight": (256, 3072),
        "model.layers.14.loop_conditioning.up_proj.weight": (3072, 256),
    }
    for name, shape in expected_shapes.items():
        assert tuple(state[name].shape) == shape
    conditioned = [
        layer_idx
        for layer_idx in range(52)
        if hasattr(model.model.layers[layer_idx], "loop_conditioning")
        and model.model.layers[layer_idx].loop_conditioning is not None
    ]
    assert conditioned == list(range(14, 52))
    assert model.lm_head.weight.shape == (131072, 3072)
    assert state["model.loop_conditioner.mlp.0.weight"].shape == (256, 512)
    assert state["model.loop_seam.entry_gamma.weight"].shape == (3072, 256)
    assert state["model.loop_seam.input_mix.weight"].shape == (3072, 256)
    assert state["model.state_update.base_alpha_raw"].shape == (3072,)


@torch.inference_mode()
def test_loop_budget_limits_execution():
    model = build_tiny_model(seed=81)
    ids = _make_inputs()
    calls = []
    layer = model.model.layers[model.config.n_input_layers]
    hook = layer.register_forward_hook(lambda *args: calls.append(1))
    try:
        one = model(ids, loop_counts=1)
        assert len(calls) == 1
        calls.clear()
        torch.testing.assert_close(one.logits, model(ids, num_loops=1).logits)
        assert len(calls) == 1
        calls.clear()
        model(ids, loop_counts=torch.tensor([1, 3]))
        assert len(calls) == 3
    finally:
        hook.remove()


@pytest.mark.parametrize("mode", ["last_loop", "per_loop"])
@torch.inference_mode()
def test_padding_skips_attention_convolution_and_state(mode):
    model = build_tiny_model(seed=82, recurrent_kv_cache_mode=mode)
    ids = torch.tensor([[0, 1, 2, 0, 3], [4, 0, 5, 6, 0]])
    mask = ids.ne(0)
    padded = model(ids, attention_mask=mask, labels=ids, use_cache=False)
    assert padded.cache is None
    compact = ids[mask].reshape(2, 3)
    expected = model(compact, labels=compact, use_cache=False)
    torch.testing.assert_close(padded.logits[mask], expected.logits.flatten(0, 1))
    torch.testing.assert_close(padded.loss, expected.loss)
    prefix = model(ids[:, :2], attention_mask=mask[:, :2])
    tail = model(ids[:, 2:], attention_mask=mask, cache=prefix.cache)
    final = model([[7], [8]], cache=tail.cache)
    # Shared KV slots switch to the last loop at each chunk boundary.
    direct = model(compact[:, :1])
    direct = model(compact[:, 1:], cache=direct.cache)
    direct = model([[7], [8]], cache=direct.cache)
    torch.testing.assert_close(final.logits, direct.logits)
    for slot, state in final.cache.gdp_cache.items():
        other = direct.cache.gdp_cache[slot]
        torch.testing.assert_close(state.conv_state, other.conv_state)
        torch.testing.assert_close(state.recurrent_state, other.recurrent_state)
    final.cache.clear()
    assert final.cache.attention_mask is None
    assert final.cache.seen_tokens == 0


def test_mask_validation_and_backward():
    model = build_tiny_model(seed=83)
    with pytest.raises(ValueError, match="attention_mask"):
        model([1, 2], attention_mask=[1])
    with pytest.raises(ValueError, match="attention_mask"):
        model([1, 2], attention_mask=[1, 2])
    out = model([0, 1, 2], attention_mask=[0, 1, 1], labels=[0, 1, 2])
    out.loss.backward()
    grad = model.get_input_embeddings().weight.grad
    assert grad[0].count_nonzero() == 0
    assert grad[1].abs().sum() > 0
