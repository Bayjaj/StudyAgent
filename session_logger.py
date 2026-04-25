"""Logs each detection frame to session_log.csv."""

import csv
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)

_FIELDS = [
    "timestamp",
    "frame_id",
    "is_distracted",
    "confidence",
    "head_tilt_score",
    "eye_gaze_score",
    "backend_used",
]


class SessionLogger:
    def __init__(self, path: Path):
        self.path = path
        self._frame_id = 0
        self._ensure_header()

    def _ensure_header(self):
        if not self.path.exists():
            try:
                with open(self.path, "w", newline="") as f:
                    csv.DictWriter(f, fieldnames=_FIELDS).writeheader()
            except OSError as exc:
                logger.warning("Could not create session log at %s: %s", self.path, exc)

    def log(self, is_distracted: bool, confidence: float, scores: dict, backend: str):
        self._frame_id += 1
        row = {
            "timestamp": datetime.now().isoformat(timespec="milliseconds"),
            "frame_id": self._frame_id,
            "is_distracted": int(is_distracted),
            "confidence": round(confidence, 4),
            "head_tilt_score": scores.get("head_tilt", scores.get("face_position", 0)),
            "eye_gaze_score": scores.get("eye_gaze", scores.get("eye_count", 0)),
            "backend_used": backend,
        }
        try:
            with open(self.path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=_FIELDS).writerow(row)
        except OSError as exc:
            logger.warning("Session log write failed: %s", exc)
