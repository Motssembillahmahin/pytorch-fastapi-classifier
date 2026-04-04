# PyTorch FastAPI Classifier

An end-to-end product image classification microservice built with PyTorch and FastAPI. Designed for e-commerce catalog automation — classifying fashion and accessory images into categories with **active learning** and **CLIP zero-shot fallback** baked in from day one.

---

## Features

- **ResNet-18 classifier** — pre-trained on ImageNet, fine-tunable on production corrections
- **Confidence-based routing** — high-confidence results returned instantly; low-confidence images automatically trigger fallbacks
- **Active learning loop** — low-confidence predictions are flagged for human review; human labels feed back into the model via fine-tuning
- **CLIP zero-shot fallback** — when confidence is very low, OpenAI's CLIP handles classification using plain-text category descriptions — no retraining needed
- **Zero-downtime retraining** — fine-tuning runs in-process and the model is hot-reloaded; next request uses the improved weights immediately
- **Docker ready** — single container deployment with volume-mounted model and data directories

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| API Framework | FastAPI |
| Base Model | ResNet-18 (torchvision, ImageNet pre-trained) |
| Zero-Shot | CLIP (`openai/clip-vit-base-patch32`) |
| Deep Learning | PyTorch 2.x |
| Dependency Management | uv |

---

## Architecture

```
POST /classify
        ↓
  ResNet-18 inference
        ├── confidence ≥ 0.7  →  return result immediately
        ├── confidence 0.3–0.7 →  flag for review + return result
        └── confidence < 0.3  →  CLIP zero-shot fallback

Active Learning Loop:
  GET  /review-queue        — list flagged images
  POST /label/{image_id}    — human submits correct label
  POST /retrain             — fine-tune ResNet-18 head on corrections
                              model hot-reloaded, version bumped

Zero-Shot:
  POST /classify/zero-shot  — classify against any text-described categories
```

### Confidence Routing

| Confidence | Level | Action |
|------------|-------|--------|
| ≥ 0.7 | HIGH | Return result directly |
| 0.3 – 0.7 | MEDIUM | Return result + flag image for review |
| < 0.3 | LOW | CLIP zero-shot fallback + flag for review |

### Fine-tuning Strategy

Only the final classification head (fully-connected layer) is updated during retraining. The ResNet-18 backbone is frozen. This prevents **catastrophic forgetting** of ImageNet features while still adapting to production corrections.

---

## Categories

The default 10-category e-commerce taxonomy:

`t-shirt` · `dress` · `jacket` · `trousers` · `shoes` · `bag` · `hat` · `watch` · `sunglasses` · `belt`

Zero-shot endpoint accepts any custom categories in plain text.

---

## Prerequisites

- Python 3.13+
- [uv](https://github.com/astral-sh/uv)
- Docker (optional)

---

## Installation

```bash
git clone https://github.com/Motssembillahmahin/pytorch-fastapi-classifier.git
cd pytorch-fastapi-classifier
make install
make run
```

Swagger UI available at `http://localhost:8000/docs`.

---

## Usage

All commands run through `make`. Run `make help` to see all targets.

```bash
make help          # List all commands
make install       # Install dependencies
make run           # Start dev server at http://localhost:8000
make lint          # Lint with ruff
make format        # Format with ruff
make docker-build  # Build Docker image
make docker-up     # Run container on port 8000
make docker-down   # Stop container
make test          # Run test suite
```

---

## API Reference

Interactive docs at `http://localhost:8000/docs`.

### Classification

#### `POST /classify`
Classify a product image. Accepts `multipart/form-data` with a `file` field.

**Response `200`:**
```json
{
  "image_id": "a3f7c1b2",
  "top_prediction": { "label": "shoes", "confidence": 0.8341 },
  "top_3": [
    { "label": "shoes", "confidence": 0.8341 },
    { "label": "bag",   "confidence": 0.1102 },
    { "label": "belt",  "confidence": 0.0312 }
  ],
  "confidence_level": "high",
  "flagged_for_review": false,
  "used_clip_fallback": false,
  "model_version": "base-v1"
}
```

#### `POST /classify/zero-shot`
Classify against custom text-described categories. Add `?categories=vintage+leather+bag,silk+evening+dress` or omit for defaults.

---

### Active Learning

#### `GET /review-queue`
List all images flagged for human review.

**Response `200`:**
```json
{
  "pending": [
    {
      "image_id": "b9e4d2a1",
      "predicted_label": "jacket",
      "confidence": 0.42,
      "correct_label": null,
      "timestamp": "2026-04-03T14:22:00Z"
    }
  ],
  "total_pending": 1,
  "total_labelled": 3
}
```

#### `POST /label/{image_id}`
Submit the correct label for a flagged image.

```json
{ "correct_label": "dress" }
```

**Response `200`:**
```json
{ "status": "labelled", "image_id": "b9e4d2a1", "correct_label": "dress" }
```

#### `POST /retrain`
Fine-tune the model on all accumulated labelled corrections.

**Response `200`:**
```json
{
  "status": "success",
  "samples_used": 14,
  "epochs": 5,
  "final_loss": 0.0312,
  "accuracy": 0.9286,
  "model_version": "fine-tuned-v1"
}
```

---

### System

#### `GET /health`
```json
{ "status": "ok" }
```

#### `GET /model/info`
```json
{
  "model_name": "ResNet-18",
  "model_version": "fine-tuned-v1",
  "categories": ["t-shirt", "dress", "..."],
  "total_parameters": 11689512,
  "confidence_thresholds": { "high": 0.7, "low": 0.3 },
  "pending_review_count": 2,
  "labelled_corrections": 0
}
```

---

## Project Structure

```
pytorch-fastapi-classifier/
├── Makefile                  # All project commands
├── Dockerfile                # Container definition
├── pyproject.toml            # Dependencies
├── .gitignore
├── app/
│   ├── main.py               # FastAPI app + all endpoints
│   ├── classifier.py         # ResNet-18 inference + confidence routing
│   ├── clip_classifier.py    # CLIP zero-shot fallback
│   ├── trainer.py            # Active learning fine-tuning loop
│   ├── review_store.py       # File-backed queue for flagged images
│   └── schemas.py            # Pydantic request/response models
├── models/                   # Saved weights (gitignored)
│   ├── classifier.pth        # Fine-tuned weights (created after /retrain)
│   └── version.txt           # Model version string
└── data/                     # Runtime data (gitignored)
    └── review_queue.json     # Flagged + labelled image queue
```

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit atomically with conventional prefixes (`feat:`, `fix:`, `chore:`, etc.)
4. Push and open a pull request against `main`
