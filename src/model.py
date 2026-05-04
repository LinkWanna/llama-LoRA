"""Lightweight wrapper around llama-cpp-python for local GPU inference."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterator

from llama_cpp import Llama

logger = logging.getLogger(__name__)

# ── default model path ─────────────────────────────────────────────────────────
_DEFAULT_MODEL = (
    Path(__file__).resolve().parent.parent
    / "models"
    / "models--TheBloke--Llama-2-7B-Chat-GGUF"
    / "snapshots"
    / "191239b3e26b2882fb562ffccdd1cf0f65402adb"
    / "llama-2-7b-chat.Q4_K_M.gguf"
)

# ── Llama-2-Chat prompt template ────────────────────────────────────────────────


def format_llama2_chat(message: str, system_prompt: str = "") -> str:
    """Wrap a user message in Llama-2-Chat [INST] format."""
    if system_prompt:
        return f"[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{message} [/INST]"
    return f"[INST] {message} [/INST]"


class LlamaModel:
    """Thin wrapper that loads a GGUF model and exposes `generate()` / `stream()`."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        *,
        n_ctx: int = 4096,
        n_gpu_layers: int = -1,  # -1 = all layers on GPU
        verbose: bool = False,
    ):
        model_path = Path(model_path or _DEFAULT_MODEL)
        if not model_path.exists():
            raise FileNotFoundError(f"GGUF model not found: {model_path}")

        logger.info("Loading model: %s", model_path)
        self._llm = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=verbose,
        )
        logger.info("Model loaded. n_gpu_layers=%d, n_ctx=%d", n_gpu_layers, n_ctx)

    # ── public API ─────────────────────────────────────────────────────────

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: list[str] | None = None,
        echo: bool = False,
    ) -> dict[str, str | int]:
        """Generate text and return {text, completion_tokens, prompt_tokens, total_tokens}."""
        result = self._llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop or [],
            echo=echo,
        )
        return {
            "text": result["choices"][0]["text"],
            "completion_tokens": result["usage"]["completion_tokens"],
            "prompt_tokens": result["usage"]["prompt_tokens"],
            "total_tokens": result["usage"]["total_tokens"],
        }

    def chat(
        self,
        message: str,
        *,
        system_prompt: str = "",
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> dict[str, str | int]:
        """Single-turn chat with [INST] formatting, returns same dict as generate()."""
        return self.generate(
            format_llama2_chat(message, system_prompt),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    def stream(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop: list[str] | None = None,
    ) -> Iterator[str]:
        """Stream generated tokens one by one."""
        for chunk in self._llm(
            prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop or [],
            stream=True,
        ):
            yield chunk["choices"][0]["text"]

    def stream_chat(
        self,
        message: str,
        *,
        system_prompt: str = "",
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.95,
    ) -> Iterator[str]:
        """Stream chat with [INST] formatting."""
        yield from self.stream(
            format_llama2_chat(message, system_prompt),
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

    @property
    def n_ctx(self) -> int:
        return self._llm.n_ctx()

    @property
    def model_path(self) -> str:
        return self._llm.model_path
