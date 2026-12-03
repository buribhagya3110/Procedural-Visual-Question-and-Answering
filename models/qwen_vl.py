"""
=========================================================
ProcedureVQA – Qwen3-VL Visual Language Model
---------------------------------------------------------
Primary vision model: Qwen/Qwen3-VL-4B-Instruct
Fallback:            BLIP-VQA-base (Salesforce)
---------------------------------------------------------
Architecture:
  • Loads Qwen3-VL when available (transformers >= 4.51
    and qwen_vl_utils installed + model cached locally).
  • Automatically falls back to BLIP when Qwen3-VL is
    not available — so the app always works offline.
  • Provides per-panel analysis: each icon / illustration
    is described individually for maximum accuracy.
=========================================================
"""

from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path
from typing import Optional

from PIL import Image

# ─── Attempt to import Qwen3-VL ─────────────────────────────────────────────
_QWEN_AVAILABLE = False
_QWEN_LOAD_ERROR = ""

try:
    import transformers
    _version = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    if _version >= (4, 51):
        from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor  # type: ignore
        try:
            from qwen_vl_utils import process_vision_info  # type: ignore
            _QWEN_AVAILABLE = True
        except ImportError:
            _QWEN_LOAD_ERROR = "qwen_vl_utils not installed"
    else:
        _QWEN_LOAD_ERROR = (
            f"transformers {transformers.__version__} < 4.51 "
            "(Qwen3-VL needs >= 4.51)"
        )
except Exception as e:
    _QWEN_LOAD_ERROR = str(e)

# ─── BLIP fallback ──────────────────────────────────────────────────────────
_BLIP_AVAILABLE = False
try:
    from transformers import (
        BlipProcessor,
        BlipForQuestionAnswering,
        BlipForConditionalGeneration,
    )
    import torch
    _BLIP_AVAILABLE = True
except ImportError:
    pass

# ─── HuggingFace cache locations ────────────────────────────────────────────
_HF_CACHE = Path.home() / ".cache" / "huggingface" / "hub"
_QWEN_MODEL_ID  = "Qwen/Qwen3-VL-4B-Instruct"
_BLIP_VQA_ID    = "Salesforce/blip-vqa-base"
_BLIP_CAP_ID    = "Salesforce/blip-image-captioning-base"


def _model_cached(model_id: str) -> bool:
    """Return True if model_id exists in HF hub cache."""
    safe = model_id.replace("/", "--")
    return (_HF_CACHE / f"models--{safe}").exists()


# ─────────────────────────────────────────────────────────────────────────────
class QwenVLModel:
    """
    Visual Language Model wrapper.

    Priority:
      1. Qwen3-VL-4B-Instruct  (if transformers>=4.51 + model cached)
      2. BLIP captioning        (offline fallback)
      3. BLIP VQA               (offline fallback for Q&A)
    """

    def __init__(self):
        self._qwen    = None
        self._qwen_proc = None
        self._blip_cap  = None
        self._blip_cap_proc = None
        self._blip_vqa  = None
        self._blip_vqa_proc = None
        self._backend   = "none"
        self._device    = "cpu"

        self._load()

    # ── Loader ──────────────────────────────────────────────────────────────

    def _load(self):
        # 1 – Try Qwen3-VL
        if _QWEN_AVAILABLE and _model_cached(_QWEN_MODEL_ID):
            try:
                print("  Loading Qwen3-VL-4B-Instruct …", end="", flush=True)
                self._qwen_proc = AutoProcessor.from_pretrained(
                    _QWEN_MODEL_ID,
                    local_files_only=True,
                )
                self._qwen = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    _QWEN_MODEL_ID,
                    torch_dtype="auto",
                    device_map="auto",
                    local_files_only=True,
                )
                self._backend = "qwen3vl"
                print(" ✓")
                return
            except Exception as e:
                print(f"\n  Qwen3-VL load failed: {e}")

        if _QWEN_AVAILABLE and not _model_cached(_QWEN_MODEL_ID):
            print(f"  ⚠ Qwen3-VL not cached locally → using BLIP fallback")
        elif not _QWEN_AVAILABLE:
            print(f"  ⚠ Qwen3-VL not available ({_QWEN_LOAD_ERROR}) → using BLIP")

        # 2 – BLIP captioning (for per-panel description)
        if _BLIP_AVAILABLE and _model_cached("Salesforce/blip-image-captioning-base"):
            try:
                print("  Loading BLIP captioning …", end="", flush=True)
                self._blip_cap_proc = BlipProcessor.from_pretrained(
                    _BLIP_CAP_ID, local_files_only=True
                )
                self._blip_cap = BlipForConditionalGeneration.from_pretrained(
                    _BLIP_CAP_ID, local_files_only=True
                )
                self._blip_cap.eval()
                self._backend = "blip_cap"
                print(" ✓")
            except Exception as e:
                print(f"\n  BLIP captioning load failed: {e}")

        # 3 – BLIP VQA (for Q&A)
        if _BLIP_AVAILABLE and _model_cached("Salesforce/blip-vqa-base"):
            try:
                print("  Loading BLIP VQA …", end="", flush=True)
                self._blip_vqa_proc = BlipProcessor.from_pretrained(
                    _BLIP_VQA_ID, local_files_only=True
                )
                self._blip_vqa = BlipForQuestionAnswering.from_pretrained(
                    _BLIP_VQA_ID, local_files_only=True
                )
                self._blip_vqa.eval()
                if self._backend == "none":
                    self._backend = "blip_vqa"
                print(" ✓")
            except Exception as e:
                print(f"\n  BLIP VQA load failed: {e}")

        if self._backend == "none":
            print("  ⚠ No vision model loaded – using keyword heuristics only")

    # ── Public API ───────────────────────────────────────────────────────────

    @property
    def backend(self) -> str:
        return self._backend

    def describe_panel(
        self,
        crop: Image.Image,
        step_number: int = 0,
        total_steps: int = 0,
        context: str = "",
    ) -> str:
        """
        Describe the action shown in a single panel / icon crop.

        Returns a short action phrase, e.g. "washing hands under running water".
        """
        ctx = f" (step {step_number} of {total_steps})" if step_number else ""
        prompt = (
            f"Describe the single action shown in this illustration{ctx}. "
            "What is the person or object doing? "
            "Reply with a short phrase (5–15 words), no preamble."
        )
        if context:
            prompt = context + " " + prompt

        if self._backend == "qwen3vl":
            return self._qwen_describe(crop, prompt)
        elif self._backend in ("blip_cap", "blip_vqa"):
            return self._blip_describe(crop)
        else:
            return f"action in step {step_number}" if step_number else "unknown action"

    def answer_question(
        self,
        image: Image.Image,
        question: str,
    ) -> str:
        """
        Visual Q&A: answer a free-form question about the image.
        """
        if self._backend == "qwen3vl":
            return self._qwen_describe(image, question)
        elif self._backend in ("blip_cap", "blip_vqa") and self._blip_vqa:
            return self._blip_vqa_answer(image, question)
        else:
            return "I cannot answer visual questions without a loaded model."

    # ── Backend implementations ──────────────────────────────────────────────

    def _qwen_describe(self, image: Image.Image, prompt: str) -> str:
        from qwen_vl_utils import process_vision_info  # type: ignore

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text",  "text": prompt},
                ],
            }
        ]
        text = self._qwen_proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._qwen_proc(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        import torch
        inputs = inputs.to(self._qwen.device)
        with torch.no_grad():
            ids = self._qwen.generate(**inputs, max_new_tokens=128)
        trimmed = ids[:, inputs["input_ids"].shape[1]:]
        return self._qwen_proc.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()

    def _blip_describe(self, image: Image.Image) -> str:
        """BLIP unconditional captioning (best for icon description)."""
        import torch
        if self._blip_cap and self._blip_cap_proc:
            inputs = self._blip_cap_proc(image, return_tensors="pt")
            with torch.no_grad():
                out = self._blip_cap.generate(**inputs, max_new_tokens=60)
            return self._blip_cap_proc.decode(out[0], skip_special_tokens=True).strip()
        # Fallback: use VQA model as captioner
        return self._blip_vqa_answer(image, "What action is shown in this image?")

    def _blip_vqa_answer(self, image: Image.Image, question: str) -> str:
        import torch
        if not (self._blip_vqa and self._blip_vqa_proc):
            return ""
        inputs = self._blip_vqa_proc(image, question, return_tensors="pt")
        with torch.no_grad():
            out = self._blip_vqa.generate(**inputs, max_new_tokens=60)
        return self._blip_vqa_proc.decode(out[0], skip_special_tokens=True).strip()


# ─── Singleton ───────────────────────────────────────────────────────────────
_instance: Optional[QwenVLModel] = None


def get_qwen_vl() -> QwenVLModel:
    global _instance
    if _instance is None:
        _instance = QwenVLModel()
    return _instance


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = get_qwen_vl()
    print("Backend:", model.backend)

    from PIL import Image
    img = Image.open(sys.argv[1]).convert("RGB") if len(sys.argv) > 1 else None
    if img:
        print("Caption:", model.describe_panel(img, step_number=1))
