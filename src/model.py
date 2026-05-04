"""Thin wrapper around llama-cpp-python — learning project, keep it simple."""

from __future__ import annotations

import logging
from pathlib import Path

from llama_cpp import Llama

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "models--TheBloke--Llama-2-7B-Chat-GGUF"
    / "snapshots"
    / "191239b3e26b2882fb562ffccdd1cf0f65402adb"
    / "llama-2-7b-chat.Q4_K_M.gguf"
)


def load_model(
    model_path: str | Path | None = None, *, n_gpu_layers: int = -1
) -> Llama:
    """Load a GGUF model with GPU offload."""
    path = Path(model_path or _DEFAULT_MODEL)
    if not path.exists():
        raise FileNotFoundError(f"GGUF model not found: {path}")
    logger.info("Loading model from %s", path)
    llm = Llama(
        model_path=str(path),
        n_ctx=4096,
        n_gpu_layers=n_gpu_layers,
        verbose=False,
    )
    logger.info("Model loaded (n_gpu_layers=%d)", n_gpu_layers)
    return llm


def chat(
    model: Llama, message: str, *, max_tokens: int = 256, temperature: float = 0.7
) -> str:
    """Send a message using [INST] format, return the reply text."""
    prompt = f"[INST] {message} [/INST]"
    result = model(prompt, max_tokens=max_tokens, temperature=temperature)
    return result["choices"][0]["text"]
