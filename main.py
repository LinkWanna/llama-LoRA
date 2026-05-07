"""llama-cpp-python + PEFT LoRA inference."""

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

from src.model import (
    chat_gguf,
    chat_lora,
    list_loras,
    load_gguf_model,
    load_lora_model,
)


def main() -> None:
    # Parse --lora if present
    args = sys.argv[1:]
    lora_name: str | None = None
    prompt_parts = []
    i = 0
    while i < len(args):
        if args[i] == "--lora":
            i += 1
            if i < len(args):
                lora_name = args[i]
            else:
                logger.error("--lora requires a name")
                sys.exit(1)
        elif args[i] == "--list-loras":
            available = list_loras()
            if available:
                logger.info("Available LoRAs:")
                for name, path in available.items():
                    logger.info("  %s → %s", name, path)
            else:
                logger.info("No LoRAs found. Download via huggingface_hub first.")
            return
        else:
            prompt_parts.append(args[i])
        i += 1

    prompt = " ".join(prompt_parts) if prompt_parts else None
    if not prompt:
        logger.error("Usage: python main.py [--lora <name>] <prompt>")
        logger.error("       python main.py --list-loras")
        sys.exit(1)

    if lora_name:
        _run_lora(lora_name, prompt)
    else:
        _run_gguf(prompt)


def _run_gguf(prompt: str) -> None:
    model = load_gguf_model()
    reply = chat_gguf(model, prompt)
    logger.info(reply.strip())


def _run_lora(name: str, prompt: str) -> None:
    available = list_loras()
    if name not in available:
        logger.error("Unknown LoRA: %s. Available: %s", name, list(available.keys()))
        sys.exit(1)

    model, tokenizer = load_lora_model(available[name])
    reply = chat_lora(model, tokenizer, prompt)
    logger.info(reply.strip())


if __name__ == "__main__":
    main()
