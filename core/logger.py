# core/logger.py
"""
Persists analysis results to a JSON-lines log file.
"""

import json
import time
from pathlib import Path
from core.analyzer import FrameStats   # ← was: from analyzer import FrameStats


class SessionLogger:
    def __init__(self, log_dir: str = "logs", enabled: bool = True):
        self.enabled = enabled
        if not enabled:
            return

        Path(log_dir).mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        self.path = Path(log_dir) / f"session_{ts}.jsonl"
        self._fh  = open(self.path, "w", encoding="utf-8")
        print(f"[Logger] Saving logs → {self.path}")

    def log_frame(self, stats: FrameStats,
                  events: list[str], fps: float) -> None:
        if not self.enabled:
            return
        record = {
            "time":    time.strftime("%H:%M:%S"),
            "fps":     round(fps, 1),
            "counts":  dict(stats.counts),
            "colors":  {k: dict(v) for k, v in stats.colors.items()},
            "classes": {k: dict(v) for k, v in stats.classes.items()},
            "events":  events,
        }
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if self.enabled and hasattr(self, "_fh"):
            self._fh.close()