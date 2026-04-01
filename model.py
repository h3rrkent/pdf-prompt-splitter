import json
import re
import os
import tempfile
from PIL import Image


# ── Prompts ───────────────────────────────────────────────────────────────────

def build_prompt(user_prompt: str, page_num: int) -> str:
    return (
        f"You are analyzing page {page_num} of a multi-page PDF document.\n"
        f"The user wants to split this PDF with the following instruction:\n"
        f'"{user_prompt}"\n\n'
        "Based on this instruction, assign a group label to this page.\n"
        "Return ONLY valid JSON — no markdown, no explanation:\n"
        '{"group": "<group label string or null>"}\n\n'
        "Rules:\n"
        "- Use a consistent label for pages that belong to the same group.\n"
        "- If the page clearly belongs to a group, name it specifically (e.g. 'Invoice-042', 'Chapter 3').\n"
        "- If you cannot determine a group, return null.\n"
        "- Return ONLY JSON. Nothing else."
    )


def build_strict_prompt(user_prompt: str, page_num: int) -> str:
    return (
        f"Output ONLY a JSON object. No explanation. No markdown.\n"
        f"Instruction: {user_prompt}\n"
        f'Format: {{"group": "<string or null>"}}\n'
        f"Page {page_num}: assign a group label."
    )


# ── Parser ────────────────────────────────────────────────────────────────────

def parse_page_output(raw: str, page_num: int) -> dict:
    """Parse raw model output into a page dict.

    Returns {"page": int, "group": str | None, "_parse_failed": bool}.
    Caller should pop "_parse_failed" before passing to grouper.
    """
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.MULTILINE)

    try:
        data = json.loads(cleaned)
        group = data.get("group") or None  # empty string → None
        return {"page": page_num, "group": group, "_parse_failed": False}
    except json.JSONDecodeError:
        return {"page": page_num, "group": None, "_parse_failed": True}


# ── Model globals ─────────────────────────────────────────────────────────────

_model = None
_processor = None
_cache_cls = None  # TurboQuantCache class, loaded lazily


def load_model(model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
    """Load Qwen2.5-VL and set up TurboQuant KV cache. Call once at startup."""
    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor

    global _model, _processor, _cache_cls

    try:
        from turboquant import TurboQuantCache
        _cache_cls = TurboQuantCache
        print("TurboQuant KV cache enabled.")
    except ImportError:
        print("WARNING: turboquant not found — running without KV cache compression.")
        _cache_cls = None

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"Loading {model_id} on {device}...")

    _model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map=device,
    )
    _processor = AutoProcessor.from_pretrained(model_id)
    print("Model ready.")
    return device


def run_inference(image: Image.Image, page_num: int, user_prompt: str) -> dict:
    """Run Qwen2.5-VL inference on one page with a user-provided splitting prompt.

    Retries once with a stricter prompt if the first response fails JSON parsing.
    Returns {"page": int, "group": str | None} (no _parse_failed key).
    """
    import torch
    from qwen_vl_utils import process_vision_info

    if _model is None:
        raise RuntimeError("Call load_model() before run_inference()")

    device = next(_model.parameters()).device

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        img_path = f.name

    try:
        image.save(img_path)

        def _infer(prompt_text: str) -> str:
            messages = [{
                "role": "user",
                "content": [
                    {"type": "image", "image": img_path},
                    {"type": "text", "text": prompt_text},
                ],
            }]
            text = _processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = _processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                return_tensors="pt",
            ).to(device)

            extra_kwargs = {}
            if _cache_cls is not None:
                extra_kwargs["past_key_values"] = _cache_cls(bits=4)
                extra_kwargs["use_cache"] = True

            with torch.no_grad():
                output = _model.generate(**inputs, max_new_tokens=128, **extra_kwargs)

            return _processor.decode(
                output[0][len(inputs.input_ids[0]):], skip_special_tokens=True
            )

        raw = _infer(build_prompt(user_prompt, page_num))
        result = parse_page_output(raw, page_num)

        if result["_parse_failed"]:
            raw2 = _infer(build_strict_prompt(user_prompt, page_num))
            result = parse_page_output(raw2, page_num)

        result.pop("_parse_failed", None)
        return result
    finally:
        os.unlink(img_path)
