"""llama-cpp-python inference — learning project, just chat."""

from __future__ import annotations

import ctypes
import logging
import sys
from pathlib import Path

# ── CUDA preload (must happen before importing llama_cpp) ───────────────────────
_PROJECT = Path(__file__).resolve().parent
_SITE = _PROJECT / ".venv" / "lib" / "python3.12" / "site-packages"
for _lib in (
    _SITE / "nvidia" / "cuda_runtime" / "lib" / "libcudart.so.12",
    _SITE / "nvidia" / "cublas" / "lib" / "libcublasLt.so.12",
    _SITE / "nvidia" / "cublas" / "lib" / "libcublas.so.12",
):
    if _lib.exists():
        ctypes.CDLL(str(_lib))

# ── Logging ─────────────────────────────────────────────────────────────────────
from rich.logging import RichHandler

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_time=False)],
)
logger = logging.getLogger("llama-lora")

from src.model import chat, load_model


def main() -> None:
    if len(sys.argv) < 2:
        logger.error("Usage: python main.py <prompt>")
        sys.exit(1)

    model = load_model()
    reply = chat(model, " ".join(sys.argv[1:]))
    logger.info(reply.strip())


if __name__ == "__main__":
    main()
