"""
Review Store
------------
File-backed queue for low-confidence predictions that need human labelling.

Structure of review_queue.json:
{
  "pending":  { image_id: {image_id, image_b64, predicted_label, confidence, correct_label, timestamp} },
  "labelled": { image_id: {..., correct_label: "shoes"} }
}

Labelled items accumulate until POST /retrain consumes and clears them.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

QUEUE_FILE = Path("data/review_queue.json")


class ReviewStore:
    def __init__(self):
        QUEUE_FILE.parent.mkdir(parents=True, exist_ok=True)
        if not QUEUE_FILE.exists():
            self._save({"pending": {}, "labelled": {}})

    # ── Internal ───────────────────────────────────────────────────────────────

    def _load(self) -> dict:
        return json.loads(QUEUE_FILE.read_text())

    def _save(self, data: dict) -> None:
        QUEUE_FILE.write_text(json.dumps(data, indent=2))

    # ── Public interface ───────────────────────────────────────────────────────

    def add(self, image_b64: str, predicted_label: str, confidence: float) -> str:
        """Enqueue a low-confidence image for human review. Returns image_id."""
        data = self._load()
        image_id = str(uuid.uuid4())[:8]
        data["pending"][image_id] = {
            "image_id": image_id,
            "image_b64": image_b64,
            "predicted_label": predicted_label,
            "confidence": round(confidence, 4),
            "correct_label": None,
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
        }
        self._save(data)
        return image_id

    def get_pending(self) -> list:
        return list(self._load()["pending"].values())

    def get_labelled(self) -> list:
        return list(self._load()["labelled"].values())

    def label(self, image_id: str, correct_label: str) -> bool:
        """Move image from pending → labelled with the human-provided label."""
        data = self._load()
        if image_id not in data["pending"]:
            return False
        item = data["pending"].pop(image_id)
        item["correct_label"] = correct_label
        data["labelled"][image_id] = item
        self._save(data)
        return True

    def clear_labelled(self) -> None:
        """Remove all labelled items after a successful retrain."""
        data = self._load()
        data["labelled"] = {}
        self._save(data)

    def pending_count(self) -> int:
        return len(self._load()["pending"])

    def labelled_count(self) -> int:
        return len(self._load()["labelled"])
