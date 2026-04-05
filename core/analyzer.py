# core/analyzer.py
"""
Frame-level and time-window analysis.
"""

import time
from collections import defaultdict, deque
from core.detector import Detection   # ← was: from detector import Detection


class FrameStats:
    def __init__(self):
        self.counts:  dict[str, int]            = defaultdict(int)
        self.colors:  dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
        self.classes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def ingest(self, detections: list[Detection]) -> None:
        for d in detections:
            self.counts[d.category] += 1
            if d.color_name:
                self.colors[d.category][d.color_name] += 1
            self.classes[d.category][d.class_name] += 1


class EventDetector:
    def __init__(self,
                 car_burst_threshold: int = 3,
                 car_burst_window:    int = 10,
                 crowd_threshold:     int = 10):
        self.car_burst_threshold = car_burst_threshold
        self.car_burst_window    = car_burst_window
        self.crowd_threshold     = crowd_threshold
        self._vehicle_window: deque[tuple[float, int]] = deque()
        self._prev_counts:    dict[str, int]           = defaultdict(int)

    def update(self, stats: FrameStats) -> list[str]:
        events: list[str] = []
        now = time.time()
        vehicle_count = stats.counts.get("vehicle", 0)

        self._vehicle_window.append((now, vehicle_count))
        cutoff = now - self.car_burst_window
        while self._vehicle_window and self._vehicle_window[0][0] < cutoff:
            self._vehicle_window.popleft()

        max_in_window = max((c for _, c in self._vehicle_window), default=0)
        if max_in_window >= self.car_burst_threshold:
            events.append(
                f"{max_in_window} vehicles seen in last {self.car_burst_window}s"
            )

        people = stats.counts.get("human", 0)
        if people >= self.crowd_threshold:
            events.append(f"Crowd threshold: {people} people detected")

        for cat, cnt in stats.counts.items():
            prev = self._prev_counts.get(cat, 0)
            if prev == 0 and cnt > 0:
                events.append(f"Sudden appearance: {cat}")
        self._prev_counts = dict(stats.counts)

        return events