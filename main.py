"""llama-LoRA: local CUDA inference without global CUDA toolkit."""

import ctypes
from pathlib import Path

# Preload CUDA shared libraries from nvidia pip packages
_SITE = (
    Path(__file__).resolve().parent / ".venv" / "lib" / "python3.12" / "site-packages"
)
_CUDA_LIBS = [
    _SITE / "nvidia" / "cuda_runtime" / "lib" / "libcudart.so.12",
    _SITE / "nvidia" / "cublas" / "lib" / "libcublasLt.so.12",
    _SITE / "nvidia" / "cublas" / "lib" / "libcublas.so.12",
]

for lib in _CUDA_LIBS:
    if lib.exists():
        ctypes.CDLL(str(lib))

import llama_cpp


def main():
    print(f"llama-cpp-python version: {llama_cpp.__version__}")
    print(f"GPU offload supported: {llama_cpp.llama_supports_gpu_offload()}")
    print(f"CUDA libs loaded from: {[str(l) for l in _CUDA_LIBS]}")


if __name__ == "__main__":
    main()
