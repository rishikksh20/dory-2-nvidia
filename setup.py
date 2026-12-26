from setuptools import setup

setup(
    name="dory2",
    version="0.1.0",
    description="PyTorch implementation of the Dory 2.0 looped hybrid language model",
    packages=["src"],
    python_requires=">=3.9",
    install_requires=["torch>=2.1"],
    extras_require={
        "hf": [
            "huggingface_hub>=0.23",
            "safetensors>=0.4",
            "tokenizers>=0.15",
            "transformers>=4.40",
        ],
        "test": ["pytest>=8", "safetensors>=0.4"],
    },
)
