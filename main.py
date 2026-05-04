"""llama-LoRA → llama-cpp-python native inference (no LoRA, no adapters)."""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
from pathlib import Path

# ── CUDA library preload ───────────────────────────────────────────────────────
# MUST run before any `import llama_cpp` (i.e. before importing src.model),
# otherwise libllama.so fails because libcudart.so isn't in the linker's search path.
_PROJECT = Path(__file__).resolve().parent
_SITE = _PROJECT / ".venv" / "lib" / "python3.12" / "site-packages"
for _lib in (
    _SITE / "nvidia" / "cuda_runtime" / "lib" / "libcudart.so.12",
    _SITE / "nvidia" / "cublas" / "lib" / "libcublasLt.so.12",
    _SITE / "nvidia" / "cublas" / "lib" / "libcublas.so.12",
):
    if _lib.exists():
        ctypes.CDLL(str(_lib))

from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel

from src.model import LlamaModel

# ── Keep model cache local ──────────────────────────────────────────────────────
os.environ.setdefault("HF_HUB_CACHE", str(_PROJECT / "models"))

# ── Logging ─────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[RichHandler(rich_tracebacks=True, show_path=True, show_time=False)],
)
logger = logging.getLogger(__name__)
console = Console()

# ── CLI ─────────────────────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="llama-cpp-python native inference")
    p.add_argument(
        "--prompt", "-p", default="What is the capital of France?",
        help="Input prompt (raw) or chat message (with --chat)",
    )
    p.add_argument(
        "--chat", "-c", action="store_true", default=True,
        help="Use [INST] chat format (default: on, use --no-chat for raw mode)",
    )
    p.add_argument(
        "--no-chat", action="store_false", dest="chat",
        help="Raw prompt mode (no [INST] wrapping)",
    )
    p.add_argument(
        "--system-prompt", "-s", default="",
        help="System prompt (only with --chat)",
    )
    p.add_argument("--max-tokens", "-n", type=int, default=256)
    p.add_argument("--temperature", "-t", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--model", help="GGUF model path")
    p.add_argument("--gpu-layers", type=int, default=-1, help="Layers to offload (-1=all)")
    p.add_argument("--stream", action="store_true", help="Stream output token-by-token")
    return p


def main() -> None:
    args = build_parser().parse_args()

    model = LlamaModel(
        model_path=args.model,
        n_gpu_layers=args.gpu_layers,
    )

    console.print(
        Panel.fit(
            f"[bold]Model:[/] {model.model_path}\n"
            f"[bold]Context:[/] {model.n_ctx} tokens\n"
            f"[bold]GPU layers:[/] {args.gpu_layers} (-1 = all)\n"
            f"[bold]Mode:[/] {'[INST] chat' if args.chat else 'raw'}",
            title="[bold green]✓ Loaded[/]",
        )
    )

    if args.stream:
        console.print(f"\n[bold]Prompt:[/] {args.prompt}\n")
        gen = model.stream_chat(
            args.prompt, system_prompt=args.system_prompt,
            max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
        ) if args.chat else model.stream(
            args.prompt, max_tokens=args.max_tokens,
            temperature=args.temperature, top_p=args.top_p,
        )
        for token in gen:
            console.print(token, end="")
        console.print()
    else:
        result = (
            model.chat(
                args.prompt, system_prompt=args.system_prompt,
                max_tokens=args.max_tokens, temperature=args.temperature, top_p=args.top_p,
            )
            if args.chat
            else model.generate(
                args.prompt, max_tokens=args.max_tokens,
                temperature=args.temperature, top_p=args.top_p,
            )
        )
        console.print(
            Panel(
                result["text"].strip(),
                title=f"[bold]Prompt:[/] {args.prompt}",
                subtitle=(
                    f"{result['completion_tokens']} tokens, "
                    f"{result['prompt_tokens']}+{result['completion_tokens']}={result['total_tokens']} total"
                ),
            )
        )


if __name__ == "__main__":
    main()
