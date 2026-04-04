from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile

from .classifier import (
    CATEGORIES,
    CONFIDENCE_HIGH,
    CONFIDENCE_LOW,
    classify_image,
    get_model,
    get_store,
    get_version,
)
from .clip_classifier import zero_shot_classify
from .schemas import (
    ClassificationResult,
    LabelSubmission,
    ModelInfo,
    RetrainResult,
    ReviewItem,
    ReviewQueueResponse,
)
from .trainer import retrain


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm up ResNet-18 on startup so first request isn't slow
    get_model()
    yield


app = FastAPI(
    title="PyTorch FastAPI Classifier",
    description=(
        "Product image classification microservice with active learning and CLIP zero-shot fallback. "
        "Built for e-commerce catalog automation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

store = get_store()


# ── Health ─────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["System"])
def health():
    return {"status": "ok"}


# ── Model info ─────────────────────────────────────────────────────────────────

@app.get("/model/info", response_model=ModelInfo, tags=["System"])
def model_info():
    model = get_model()
    total_params = sum(p.numel() for p in model.parameters())
    return ModelInfo(
        model_name="ResNet-18",
        model_version=get_version(),
        categories=CATEGORIES,
        total_parameters=total_params,
        confidence_thresholds={"high": CONFIDENCE_HIGH, "low": CONFIDENCE_LOW},
        pending_review_count=store.pending_count(),
        labelled_corrections=store.labelled_count(),
    )


# ── Classification ─────────────────────────────────────────────────────────────

@app.post("/classify", response_model=ClassificationResult, tags=["Classification"])
async def classify(file: UploadFile = File(..., description="Product image (JPEG/PNG)")):
    """
    Classify a product image into one of 10 e-commerce categories.

    Confidence routing:
    - **≥ 0.7** — high confidence, result returned directly
    - **0.3–0.7** — medium confidence, result returned + image flagged for review
    - **< 0.3** — low confidence, CLIP zero-shot fallback triggered automatically

    Flagged images accumulate in the review queue until a human labels them
    and `/retrain` is called to improve the model.
    """
    image_bytes = await file.read()
    result, needs_clip = classify_image(image_bytes)

    if needs_clip:
        result = zero_shot_classify(
            image_bytes,
            CATEGORIES,
            model_version=result.model_version,
        )

    return result


@app.post("/classify/zero-shot", response_model=ClassificationResult, tags=["Classification"])
async def zero_shot(
    file: UploadFile = File(..., description="Product image (JPEG/PNG)"),
    categories: Optional[str] = None,
):
    """
    Classify a product image against custom categories using CLIP.

    Pass `categories` as a comma-separated string of plain-text labels —
    e.g. `"vintage leather bag, silk evening dress, waterproof hiking boot"`.
    No retraining needed. Works on any category described in natural language.

    If `categories` is omitted, falls back to the default 10-category list.
    """
    image_bytes = await file.read()
    cats = [c.strip() for c in categories.split(",")] if categories else CATEGORIES
    return zero_shot_classify(image_bytes, cats)


# ── Active learning ────────────────────────────────────────────────────────────

@app.get("/review-queue", response_model=ReviewQueueResponse, tags=["Active Learning"])
def get_review_queue():
    """
    List all images currently waiting for human labelling.

    These are images where the model returned medium or low confidence.
    Label them via `POST /label/{image_id}`, then call `POST /retrain`.
    """
    pending = store.get_pending()
    labelled = store.get_labelled()
    return ReviewQueueResponse(
        pending=[
            ReviewItem(
                image_id=item["image_id"],
                predicted_label=item["predicted_label"],
                confidence=item["confidence"],
                correct_label=item.get("correct_label"),
                timestamp=item["timestamp"],
            )
            for item in pending
        ],
        total_pending=len(pending),
        total_labelled=len(labelled),
    )


@app.post("/label/{image_id}", tags=["Active Learning"])
def label_image(image_id: str, body: LabelSubmission):
    """
    Submit the correct label for a flagged image.

    The image moves from the pending queue to the labelled bucket.
    Once enough labels are collected, call `POST /retrain`.

    Valid labels: t-shirt, dress, jacket, trousers, shoes, bag, hat, watch, sunglasses, belt
    """
    if body.correct_label not in CATEGORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown category '{body.correct_label}'. Valid categories: {CATEGORIES}",
        )
    if not store.label(image_id, body.correct_label):
        raise HTTPException(
            status_code=404,
            detail=f"Image ID '{image_id}' not found in the review queue.",
        )
    return {
        "status": "labelled",
        "image_id": image_id,
        "correct_label": body.correct_label,
    }


@app.post("/retrain", response_model=RetrainResult, tags=["Active Learning"])
def trigger_retrain():
    """
    Fine-tune the ResNet-18 classifier on accumulated human-labelled corrections.

    Only the final classification head is updated — the ImageNet backbone is
    frozen to prevent catastrophic forgetting. After a successful retrain:
    - Model weights saved to `models/classifier.pth`
    - Model version bumped (e.g. base-v1 → fine-tuned-v1)
    - Labelled corrections cleared from the queue
    - In-memory model reloaded — next `/classify` call uses new weights immediately

    Requires at least one labelled correction.
    """
    labelled = store.get_labelled()
    if not labelled:
        raise HTTPException(
            status_code=400,
            detail="No labelled corrections available. Label some images via POST /label/{image_id} first.",
        )

    result = retrain(labelled)

    if result.get("status") == "success":
        store.clear_labelled()

    return RetrainResult(**result)
