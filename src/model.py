"""Llama-2 inference — native GGUF + HuggingFace PEFT LoRA adapters."""

from __future__ import annotations

import logging
from pathlib import Path

from llama_cpp import Llama

logger = logging.getLogger(__name__)

# ── GGUF model paths ────────────────────────────────────────────────────────────
_MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
_GGUF_PATH = (
    _MODEL_DIR
    / "models--TheBloke--Llama-2-7B-Chat-GGUF"
    / "snapshots"
    / "191239b3e26b2882fb562ffccdd1cf0f65402adb"
    / "llama-2-7b-chat.Q4_K_M.gguf"
)
_HF_BASE = (
    _MODEL_DIR
    / "models--NousResearch--Llama-2-7b-hf"
    / "snapshots"
    / "8efe6c9b93655b934e27bd9981e3ec13e55aee9d"
)

# ── LoRA registry ───────────────────────────────────────────────────────────────
# {name: (repo_id, snapshot_dir_shortname)}
_LORA_REGISTRY: dict[str, tuple[str, str]] = {
    "chinese-64k": (
        "hfl/chinese-llama-2-lora-7b-64k",
        "models--hfl--chinese-llama-2-lora-7b-64k/snapshots/335026fa32270d2333b0c95ce21c08dae3e579a4",
    ),
}


def list_loras() -> dict[str, str]:
    """Return {name: local_path} for available LoRAs (downloaded + valid)."""
    result = {}
    for name, (repo_id, rel) in _LORA_REGISTRY.items():
        p = _MODEL_DIR / rel
        if p.exists():
            result[name] = str(p)
    return result


# ── Native GGUF wrapper ─────────────────────────────────────────────────────────


def load_gguf_model(model_path: str | Path | None = None) -> Llama:
    """Load native GGUF model with GPU offload."""
    path = Path(model_path or _GGUF_PATH)
    if not path.exists():
        raise FileNotFoundError(f"GGUF model not found: {path}")
    logger.info("Loading GGUF model from %s", path)
    llm = Llama(model_path=str(path), n_ctx=4096, n_gpu_layers=-1, verbose=False)
    logger.info("GGUF model loaded")
    return llm


def chat_gguf(
    model: Llama, message: str, *, max_tokens: int = 256, temperature: float = 0.7
) -> str:
    """Chat using [INST] format on native GGUF model."""
    prompt = f"[INST] {message} [/INST]"
    result = model(prompt, max_tokens=max_tokens, temperature=temperature)
    return result["choices"][0]["text"]  # ty:ignore


# ── PEFT LoRA wrapper ───────────────────────────────────────────────────────────


def load_lora_model(lora_path: str | Path) -> tuple:
    """Load base model + LoRA adapter via PEFT, return (model, tokenizer)."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    lora_path = Path(lora_path)
    if not lora_path.exists():
        raise FileNotFoundError(f"LoRA adapter not found: {lora_path}")

    logger.info("Loading base model from %s", _HF_BASE)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        str(_HF_BASE),
        quantization_config=bnb_config,
        device_map="auto",
    )

    # Resize embeddings if LoRA added new tokens (e.g. Chinese: 32000→55296)
    # Peek at adapter weights to detect vocab expansion (mmap = shape only, no data read)
    _weight_file = lora_path / "adapter_model.bin"
    if _weight_file.exists():
        try:
            sd = torch.load(
                str(_weight_file), map_location="cpu", mmap=True, weights_only=True
            )
            for key, tensor in sd.items():
                if key.endswith("embed_tokens.weight"):
                    target_vocab = tensor.shape[0]
                    if target_vocab > base.config.vocab_size:
                        logger.info(
                            "Resizing embeddings: %d → %d",
                            base.config.vocab_size,
                            target_vocab,
                        )
                        base.resize_token_embeddings(target_vocab)
                    break
            del sd
        except Exception as e:
            logger.warning("Could not detect vocab size from LoRA weights: %s", e)

    logger.info("Loading LoRA adapter from %s", lora_path)
    model = PeftModel.from_pretrained(base, str(lora_path))
    model = model.merge_and_unload()
    logger.info("LoRA merged, model ready")

    tokenizer = AutoTokenizer.from_pretrained(
        str(lora_path),
        use_fast=False,  # use slow tokenizer to avoid sentencepiece/protobuf issues
    )
    if tokenizer.pad_token is None:  # ty:ignore
        tokenizer.pad_token = tokenizer.eos_token  # ty:ignore
    return model, tokenizer


def chat_lora(
    model,
    tokenizer,
    message: str,
    *,
    max_tokens: int = 256,
    temperature: float = 0.7,
) -> str:
    """Chat using [INST] format on PEFT LoRA model."""
    prompt = f"[INST] {message} [/INST]"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=temperature,
        do_sample=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        repetition_penalty=1.1,
    )
    return tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1] :], skip_special_tokens=True
    )
