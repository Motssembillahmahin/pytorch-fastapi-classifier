from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel


class ConfidenceLevel(str, Enum):
    HIGH = "high"      # >= 0.7  — returned directly
    MEDIUM = "medium"  # 0.3–0.7 — flagged for review, result still returned
    LOW = "low"        # < 0.3   — CLIP zero-shot fallback triggered


class Prediction(BaseModel):
    label: str
    confidence: float


class ClassificationResult(BaseModel):
    image_id: str
    top_prediction: Prediction
    top_3: List[Prediction]
    confidence_level: ConfidenceLevel
    flagged_for_review: bool
    used_clip_fallback: bool
    model_version: str


class LabelSubmission(BaseModel):
    correct_label: str


class ReviewItem(BaseModel):
    image_id: str
    predicted_label: str
    confidence: float
    correct_label: Optional[str] = None
    timestamp: str


class ReviewQueueResponse(BaseModel):
    pending: List[ReviewItem]
    total_pending: int
    total_labelled: int


class RetrainResult(BaseModel):
    status: str
    samples_used: int
    epochs: int
    final_loss: float
    accuracy: float
    model_version: str


class ModelInfo(BaseModel):
    model_name: str
    model_version: str
    categories: List[str]
    total_parameters: int
    confidence_thresholds: Dict[str, float]
    pending_review_count: int
    labelled_corrections: int
