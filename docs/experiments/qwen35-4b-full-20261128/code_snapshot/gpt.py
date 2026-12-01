"""Local Qwen3.5-4B replacement for the former OpenAI GPT-4o calls."""

import os
from pathlib import Path
from typing import Optional


QWEN3_5_MODEL_PATH = os.environ.get(
    "QWEN3_5_MODEL_PATH", "/ssd/wyzhang/all_models/Qwen3.5-4B"
)

_MODEL = None
_PROCESSOR = None
_MODEL_DEVICE = None


def _device_map_for(device):
    if device is None or not str(device).strip():
        return "auto"
    return {"": str(device)}


def prompt_make(prompt_path, ex_prompt):
    with open(prompt_path, "r", encoding="utf-8") as f:
        txt = f.readlines()
        prompt_system = txt[1]
        prompt = txt[3]
        if len(txt) > 4:
            for i in range(4, len(txt)):
                prompt = prompt + txt[i]
        prompt = prompt + ex_prompt
        return prompt_system, prompt


def _load_qwen3_5(device=None):
    global _MODEL, _PROCESSOR, _MODEL_DEVICE
    requested_device = device if device is not None else os.environ.get("QWEN3_5_DEVICE")
    if _MODEL is not None and _PROCESSOR is not None:
        if requested_device and _MODEL_DEVICE and str(requested_device) != str(_MODEL_DEVICE):
            raise RuntimeError(f"Qwen3.5-4B already loaded on {_MODEL_DEVICE}; requested {requested_device}")
        return _MODEL, _PROCESSOR

    model_path = Path(QWEN3_5_MODEL_PATH).expanduser()
    if not model_path.is_dir():
        raise FileNotFoundError(f"Qwen3.5-4B local model directory does not exist: {model_path}")
    if not (model_path / "config.json").is_file():
        raise FileNotFoundError(f"Qwen3.5-4B directory is missing config.json: {model_path}")

    import torch
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    _MODEL = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(model_path),
        dtype="auto",
        device_map=_device_map_for(requested_device),
        local_files_only=True,
    )
    _MODEL.eval()
    # PyTorch 2.2 used by Fine-EQA is incompatible with Transformers' fast
    # Qwen image processor; the slow processor has the same model inputs.
    _PROCESSOR = AutoProcessor.from_pretrained(
        str(model_path),
        local_files_only=True,
        use_fast=False,
    )
    _MODEL_DEVICE = requested_device or "auto"
    return _MODEL, _PROCESSOR


def qwen3_5(
    prompt_path: str,
    ex_prompt: str,
    img_path: Optional[str] = None,
    *,
    device: Optional[str] = None,
) -> str:
    """Generate a response with the local Qwen3.5-4B checkpoint.

    The function keeps the call signature used by ``main.py`` so region
    selection, exploration stopping, answer generation, and EAC scoring all
    use the same local model.
    """

    import torch

    prompt_system, prompt = prompt_make(prompt_path, ex_prompt)
    user_content = []
    if img_path is not None:
        image_paths = img_path if isinstance(img_path, (list, tuple)) else [img_path]
        for value in image_paths:
            image_path = Path(value).expanduser()
            if not image_path.is_file():
                raise FileNotFoundError(f"Input image does not exist: {image_path}")
            user_content.append({"type": "image", "image": str(image_path)})
    user_content.append({"type": "text", "text": prompt})
    messages = [
        {"role": "system", "content": [{"type": "text", "text": prompt_system}]},
        {"role": "user", "content": user_content},
    ]

    model, processor = _load_qwen3_5(device=device)
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=512,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
