import pytest
import torch

from conftest import build_tiny_model
from src import load_for_generation
from src.weights import _unpack_weight


def test_inference_placement_requires_cuda():
    with pytest.raises(ValueError, match="CUDA"):
        load_for_generation("unused", device="cpu", packed_nvfp4=True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [3072, 12288])
def test_packed_decode_and_prefill_match_dense(width):
    pytest.importorskip("triton")
    from src.nvfp4 import NVFP4Linear

    rng = torch.Generator().manual_seed(40)
    rows = 64
    data = torch.randint(256, (rows, width // 2), dtype=torch.uint8, generator=rng)
    scale = torch.randint(1, 127, (rows, width // 16), dtype=torch.uint8, generator=rng)
    scale = scale.view(torch.float8_e4m3fn)
    global_scale = torch.tensor(0.00013)
    reference = torch.empty(rows, width, dtype=torch.bfloat16)
    _unpack_weight("test", reference, data, scale, global_scale)
    layer = NVFP4Linear(data, scale, global_scale).cuda()
    torch.testing.assert_close(layer.unpack().cpu(), reference, rtol=0, atol=0)
    torch.testing.assert_close(layer.state_dict()["weight"], reference, rtol=0, atol=0)
    for shape in [(1, 1, width), (2, 3, width)]:
        x = torch.randn(*shape, generator=rng).cuda().bfloat16()
        expected = torch.nn.functional.linear(x, reference.cuda())
        torch.testing.assert_close(layer(x), expected, rtol=0.01, atol=1e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_offload_with_padding_and_custom_budgets(tmp_path):
    model = build_tiny_model(seed=77, n_input_layers=5, n_recurrent_layers=2,
                             n_output_layers=1).bfloat16()
    model.save_pretrained(tmp_path)
    split = load_for_generation(tmp_path, cpu_mlp_layers=1)
    assert split.model.layers[4].mixer.up_proj.weight.device.type == "cpu"
    assert split.model.layers[0].norm.weight.is_cuda
    ids = torch.tensor([[1, 2, 0], [4, 5, 6]])
    options = dict(attention_mask=ids.ne(0), loop_counts=[2, 4],
                   max_new_tokens=4, eos_token_id=[])
    assert torch.equal(split.generate(ids, **options), model.generate(ids, **options))
