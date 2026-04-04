"""
ResNet-18 Classifier
--------------------
Core image classification using a fine-tunable ResNet-18 backbone.

Confidence routing:
  >= 0.7  →  HIGH    — return result immediately
  0.3–0.7 →  MEDIUM  — flag image for human review, still return result
  < 0.3   →  LOW     — signal caller to use CLIP zero-shot fallback

On startup, loads fine-tuned weights from models/classifier.pth if they exist,
otherwise falls back to ImageNet-pre-trained backbone (transfer learning base).
"""

import base64
import io
import uuid
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as T
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18

from .review_store import ReviewStore
from .schemas import ClassificationResult, ConfidenceLevel, Prediction

# ── Config ─────────────────────────────────────────────────────────────────────
CATEGORIES = [
    "t-shirt", "dress", "jacket", "trousers", "shoes",
    "bag", "hat", "watch", "sunglasses", "belt",
]

CONFIDENCE_HIGH = 0.7
CONFIDENCE_LOW = 0.3

MODEL_WEIGHTS_PATH = Path("models/classifier.pth")
MODEL_VERSION_FILE = Path("models/version.txt")

# ImageNet normalisation
_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ── Singletons ─────────────────────────────────────────────────────────────────
_model: nn.Module | None = None
_store = ReviewStore()


def _build_model() -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(CATEGORIES))
    if MODEL_WEIGHTS_PATH.exists():
        model.load_state_dict(
            torch.load(MODEL_WEIGHTS_PATH, map_location="cpu", weights_only=True)
        )
    model.eval()
    return model


def get_model() -> nn.Module:
    global _model
    if _model is None:
        _model = _build_model()
    return _model


def reload_model() -> None:
    """Force reload after retraining."""
    global _model
    _model = _build_model()


def get_version() -> str:
    if MODEL_VERSION_FILE.exists():
        return MODEL_VERSION_FILE.read_text().strip()
    return "base-v1"


def get_store() -> ReviewStore:
    return _store


# ── Inference ──────────────────────────────────────────────────────────────────

def classify_image(image_bytes: bytes) -> tuple[ClassificationResult, bool]:
    """
    Run inference on raw image bytes.

    Returns:
        (ClassificationResult, needs_clip_fallback)

    needs_clip_fallback is True when confidence < CONFIDENCE_LOW.
    The caller should invoke zero_shot_classify() in that case.
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = _transform(image).unsqueeze(0)

    model = get_model()
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0]

    k = min(3, len(CATEGORIES))
    top_indices = torch.topk(probs, k=k).indices.tolist()
    top_3 = [
        Prediction(label=CATEGORIES[i], confidence=round(float(probs[i]), 4))
        for i in top_indices
    ]
    top_pred = top_3[0]
    confidence = top_pred.confidence

    if confidence >= CONFIDENCE_HIGH:
        level = ConfidenceLevel.HIGH
        flagged = False
        needs_clip = False

    elif confidence >= CONFIDENCE_LOW:
        level = ConfidenceLevel.MEDIUM
        flagged = True
        needs_clip = False
        image_b64 = base64.b64encode(image_bytes).decode()
        _store.add(image_b64, top_pred.label, confidence)

    else:
        level = ConfidenceLevel.LOW
        flagged = True
        needs_clip = True
        image_b64 = base64.b64encode(image_bytes).decode()
        _store.add(image_b64, top_pred.label, confidence)

    result = ClassificationResult(
        image_id=str(uuid.uuid4())[:8],
        top_prediction=top_pred,
        top_3=top_3,
        confidence_level=level,
        flagged_for_review=flagged,
        used_clip_fallback=False,
        model_version=get_version(),
    )
    return result, needs_clip
