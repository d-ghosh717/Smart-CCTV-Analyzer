# tracker.py
"""
Direction & virtual line crossing tracker.

Sits on top of the raw Detection objects from detector.py and:
  - remembers previous centroid positions per track_id
  - estimates movement direction (N/S/E/W)
  - counts entries/exits across a configurable virtual line
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field


@dataclass
class TrackState:
    centroids: deque = field(default_factory=lambda: deque(maxlen=10))
    crossed:   bool  = False   # has already crossed the line this session


class LineCounter:
    """
    Counts objects crossing a horizontal virtual line at y = line_y.
    'entry' = top→bottom crossing, 'exit' = bottom→top crossing.
    """

    def __init__(self, line_y: int | None = None):
        """line_y=None means auto (50% of frame height, set on first call)."""
        self.line_y: int | None = line_y
        self.entries = 0
        self.exits   = 0
        self._states: dict[int, TrackState] = defaultdict(TrackState)

    # ------------------------------------------------------------------
    def update(self, track_id: int, cx: int, cy: int,
               frame_height: int) -> str | None:
        """
        Record centroid and check for line crossing.
        Returns 'entry', 'exit', or None.
        """
        if self.line_y is None:
            self.line_y = frame_height // 2

        state = self._states[track_id]
        state.centroids.append((cx, cy))

        if len(state.centroids) < 2:
            return None

        prev_cy = state.centroids[-2][1]
        curr_cy = state.centroids[-1][1]

        if prev_cy < self.line_y <= curr_cy:   # top → bottom
            self.entries += 1
            return "entry"
        if prev_cy >= self.line_y > curr_cy:   # bottom → top
            self.exits += 1
            return "exit"
        return None

    def purge_stale(self, active_ids: set[int]) -> None:
        stale = [k for k in self._states if k not in active_ids]
        for k in stale:
            del self._states[k]


class DirectionEstimator:
    """Estimates movement direction for a track_id from centroid history."""

    def __init__(self):
        self._centroids: dict[int, deque] = defaultdict(
            lambda: deque(maxlen=8))

    def update(self, track_id: int, cx: int, cy: int) -> str:
        self._centroids[track_id].append((cx, cy))
        pts = self._centroids[track_id]
        if len(pts) < 4:
            return "–"

        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]

        if abs(dx) < 5 and abs(dy) < 5:
            return "Still"
        if abs(dx) > abs(dy):
            return "→" if dx > 0 else "←"
        return "↓" if dy > 0 else "↑"

    def purge_stale(self, active_ids: set[int]) -> None:
        stale = [k for k in self._centroids if k not in active_ids]
        for k in stale:
            del self._centroids[k]