"""
CLIP Zero-Shot Classifier
--------------------------
Fallback classifier using OpenAI's CLIP model for images where the
ResNet-18 base model has very low confidence (< 0.3).

Key capability: classifies ANY category described in plain text —
no retraining needed. Pass categories like "a photo of a vintage leather bag"
and CLIP will match the image semantically.

Model: openai/clip-vit-base-patch32 (loaded lazily on first call).
"""

import io
import uuid
from typing import List

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

from .schemas import ClassificationResult, ConfidenceLevel, Prediction

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

_clip_model: CLIPModel | None = None
_clip_processor: CLIPProcessor | None = None


def _load_clip() -> None:
    global _clip_model, _clip_processor
    if _clip_model is None:
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
        _clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID)
        _clip_model.eval()


def zero_shot_classify(
    image_bytes: bytes,
    categories: List[str],
    model_version: str = "clip-fallback",
) -> ClassificationResult:
    """
    Classify an image against a list of text-described categories.

    Prompts are formatted as "a photo of a {category}" for best CLIP performance.
    Returns top-3 matches with cosine-similarity-derived confidence scores.
    """
    _load_clip()

    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    prompts = [f"a photo of a {cat}" for cat in categories]

    inputs = _clip_processor(
        text=prompts,
        images=image,
        return_tensors="pt",
        padding=True,
    )

    with torch.no_grad():
        outputs = _clip_model(**inputs)
        probs = outputs.logits_per_image.softmax(dim=1)[0]

    k = min(3, len(categories))
    top_indices = torch.topk(probs, k=k).indices.tolist()
    top_3 = [
        Prediction(label=categories[i], confidence=round(float(probs[i]), 4))
        for i in top_indices
    ]

    return ClassificationResult(
        image_id=str(uuid.uuid4())[:8],
        top_prediction=top_3[0],
        top_3=top_3,
        confidence_level=ConfidenceLevel.LOW,
        flagged_for_review=True,
        used_clip_fallback=True,
        model_version=model_version,
    )
