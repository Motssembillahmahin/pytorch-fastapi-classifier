"""
Active Learning Trainer
-----------------------
Fine-tunes the ResNet-18 classifier on human-labelled corrections
accumulated in the review queue.

Design decisions:
  - Only the final fully-connected layer is trained (head-only fine-tuning).
    This prevents catastrophic forgetting of the ImageNet backbone features
    while still adapting to corrected labels from production traffic.
  - After a successful retrain, the model version is bumped and weights
    are saved to models/classifier.pth.
  - The review store's labelled bucket is cleared post-retrain so the
    same corrections are not double-counted on the next run.
"""

import base64
import io
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as T
from PIL import Image

from .classifier import (
    CATEGORIES,
    MODEL_WEIGHTS_PATH,
    MODEL_VERSION_FILE,
    get_model,
    reload_model,
)

EPOCHS = 5
LEARNING_RATE = 1e-4

_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def _bump_version() -> str:
    if MODEL_VERSION_FILE.exists():
        current = MODEL_VERSION_FILE.read_text().strip()
        parts = current.rsplit("-v", 1)
        if len(parts) == 2 and parts[1].isdigit():
            new_version = f"{parts[0]}-v{int(parts[1]) + 1}"
        else:
            new_version = "fine-tuned-v1"
    else:
        new_version = "fine-tuned-v1"
    MODEL_VERSION_FILE.write_text(new_version)
    return new_version


def retrain(labelled_items: list) -> dict:
    """
    Fine-tune the ResNet-18 head on human-labelled corrections.

    Args:
        labelled_items: list of dicts with keys image_b64, correct_label

    Returns:
        dict with keys status, samples_used, epochs, final_loss, accuracy, model_version
    """
    MODEL_WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Decode images and build tensors
    images, label_indices = [], []
    for item in labelled_items:
        label = item.get("correct_label", "")
        if label not in CATEGORIES:
            continue
        try:
            raw = base64.b64decode(item["image_b64"])
            img = Image.open(io.BytesIO(raw)).convert("RGB")
            images.append(_transform(img))
            label_indices.append(CATEGORIES.index(label))
        except Exception:
            continue

    if not images:
        return {
            "status": "no_valid_samples",
            "samples_used": 0,
            "epochs": 0,
            "final_loss": 0.0,
            "accuracy": 0.0,
            "model_version": MODEL_VERSION_FILE.read_text().strip()
            if MODEL_VERSION_FILE.exists()
            else "base-v1",
        }

    X = torch.stack(images)                          # (N, 3, 224, 224)
    y = torch.tensor(label_indices, dtype=torch.long) # (N,)

    model = get_model()
    model.train()

    # Freeze backbone — only update the classification head
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True

    optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()

    final_loss = 0.0
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    model.eval()

    # Training accuracy on the correction set
    with torch.no_grad():
        preds = model(X).argmax(dim=1)
        accuracy = float((preds == y).float().mean().item())

    # Persist updated weights and bump version
    torch.save(model.state_dict(), MODEL_WEIGHTS_PATH)
    new_version = _bump_version()

    # Reload singleton so next /classify uses the new weights
    reload_model()

    return {
        "status": "success",
        "samples_used": len(images),
        "epochs": EPOCHS,
        "final_loss": round(final_loss, 6),
        "accuracy": round(accuracy, 4),
        "model_version": new_version,
    }
