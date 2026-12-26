# Dory 2.0

A PyTorch implementation of NVIDIA’s 4B looped language model. It combines Gated DeltaProduct layers with attention and reuses the same 24-layer block up to four times per token.

[NVIDIA research](https://research.nvidia.com/labs/nemotron/dory2.0/) · [Model weights](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4) · [Architecture](src/modeling_dory2.py)

```text
Tokens → 14 input layers → 24 shared layers × 1–4 → 14 output layers → Logits
```

## Quick start

From the repository root, run a tiny model with random weights. This check requires Python 3.9+ and skips the checkpoint download.

```bash
python -m pip install -e .
python examples/tiny_forward.py
```

Expect logits of shape `(1, 4, 64)` and 15 cache entries.

## Generate text

Install the tokenizer and checkpoint dependencies.

```bash
python -m pip install -e ".[hf]"
```

The first run downloads about **3.5 GB**. The loader expands NVFP4 and MXFP8 weights to BF16 by default. Allow **8.2 GB for weights** plus memory for activations and the cache.

```python
from transformers import AutoTokenizer
from src import Dory2ForCausalLM

checkpoint = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = Dory2ForCausalLM.from_pretrained(checkpoint)

prompt = "What is the capital of France? Reply with just the name."
inputs = tokenizer.apply_chat_template(
    [{"role": "user", "content": prompt}],
    add_generation_prompt=True,
    enable_thinking=False,
    return_tensors="pt",
    return_dict=True,
)

output = model.generate(**inputs, loop_counts=1, max_new_tokens=16)
answer = output[0, inputs["input_ids"].shape[1]:]
print(tokenizer.decode(answer, skip_special_tokens=True))  # Paris
```

Set `loop_counts` from **1** to **4** to control how many times the shared block runs. One loop uses the least compute. The default is four.

## Tests

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```
