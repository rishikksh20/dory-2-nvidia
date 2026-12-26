"""Optional CUDA inference kernels for the large NVFP4 linear projections."""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _decode_pair(weight, scale, table, idx):
    # Low nibble first. Eight packed bytes share one E4M3 scale.
    byte = tl.load(weight + idx).to(tl.int32)
    base = tl.load(scale + idx // 8).to(tl.int32) * 16
    return tl.load(table + base + (byte & 15)), tl.load(table + base + (byte >> 4))


@triton.jit
def _unpack(weight, scale, table, out, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    even, odd = _decode_pair(weight, scale, table, idx)
    tl.store(out + 2 * idx, even)
    tl.store(out + 2 * idx + 1, odd)


@triton.jit
def _matvec(x, weight, scale, table, out, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    # One program per output row. Never materialize the BF16 matrix on decode.
    row = tl.program_id(0)
    acc = tl.full((BLOCK,), 0., tl.float32)
    for start in range(0, WIDTH, BLOCK):
        col = start + tl.arange(0, BLOCK)
        even, odd = _decode_pair(weight, scale, table, row * WIDTH + col)
        acc += even.to(tl.float32) * tl.load(x + 2 * col).to(tl.float32)
        acc += odd.to(tl.float32) * tl.load(x + 2 * col + 1).to(tl.float32)
    tl.store(out + row, tl.sum(acc, 0))


class NVFP4Linear(torch.nn.Module):
    """Bias-free generation projection with a BF16 table for all scale/code pairs."""

    def __init__(self, weight, scale, global_scale):
        super().__init__()
        rows, width = weight.shape
        if (
            weight.dtype != torch.uint8
            or width % 512
            or scale.shape != (rows, width // 8)
            or scale.dtype != torch.float8_e4m3fn
            or global_scale.numel() != 1
        ):
            raise ValueError("Invalid NVFP4 projection or scale")
        positive = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=weight.device)
        codes = torch.cat((positive, -positive))
        scales = torch.arange(256, dtype=torch.uint8, device=weight.device)
        factors = scales.view(torch.float8_e4m3fn).float() * global_scale.float().reshape(())
        self.register_buffer("packed", weight.contiguous())
        self.register_buffer("scales", scale.contiguous().view(torch.uint8))
        self.register_buffer("table", (factors[:, None] * codes).bfloat16())

    def unpack(self):
        rows, width = self.packed.shape
        dense = self.table.new_empty(rows, 2 * width)
        with torch.cuda.device(self.packed.device):
            _unpack[(self.packed.numel() // 512,)](
                self.packed, self.scales, self.table, dense, 512
            )
        return dense

    def forward(self, x):
        rows, width = self.packed.shape
        if (
            x.device != self.packed.device
            or not x.is_cuda
            or x.dtype != torch.bfloat16
            or self.table.dtype != x.dtype
            or x.shape[-1] != 2 * width
        ):
            raise ValueError("NVFP4 inference requires matching CUDA BF16 inputs")
        if x.numel() != 2 * width:
            # Multi-token prefill and batched inference use a dense GEMM.
            return F.linear(x, self.unpack())
        out = x.new_empty((*x.shape[:-1], rows))
        with torch.cuda.device(x.device):
            _matvec[(rows,)](
                x.contiguous(), self.packed, self.scales, self.table, out, width, 512
            )
        return out

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        # Retain the repository's dense state_dict and save_pretrained format.
        destination[prefix + "weight"] = self.unpack().cpu()
