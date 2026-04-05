# utils/drawing.py
"""
OpenCV drawing helpers: bounding boxes, labels, overlays, tracking paths.
"""

import cv2
import numpy as np
from collections import defaultdict

# Category → BGR color
CATEGORY_COLORS = {
    "human":   (0, 255, 120),    # green
    "vehicle": (0, 180, 255),    # orange
    "animal":  (255, 100, 0),    # blue
    "bird":    (255, 0, 200),    # magenta
    "other":   (180, 180, 180),  # gray
}

# Store trail points per track id
_trails: dict[int, list[tuple[int, int]]] = defaultdict(list)
TRAIL_LEN = 30  # max points per trail


def draw_box(frame, bbox, track_id: int, label: str,
             color_name: str, category: str) -> None:
    """Draw bounding box + label for one detection."""
    x1, y1, x2, y2 = map(int, bbox)
    color = CATEGORY_COLORS.get(category, (200, 200, 200))

    # Box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    # Trail center
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    _trails[track_id].append((cx, cy))
    if len(_trails[track_id]) > TRAIL_LEN:
        _trails[track_id].pop(0)

    # Draw trail
    pts = _trails[track_id]
    for i in range(1, len(pts)):
        alpha = i / len(pts)
        t_color = tuple(int(c * alpha) for c in color)
        cv2.line(frame, pts[i - 1], pts[i], t_color, 1)

    # Label background + text
    tag = f"#{track_id} {label}"
    if color_name:
        tag += f" [{color_name}]"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, tag, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)


def draw_hud(frame, counts: dict, fps: float, timestamp: str) -> None:
    """Draw semi-transparent HUD overlay with counts."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    lines = [
        f"Time: {timestamp}",
        f"FPS:  {fps:.1f}",
        f"People:   {counts.get('human', 0)}",
        f"Vehicles: {counts.get('vehicle', 0)}",
        f"Animals:  {counts.get('animal', 0)}",
        f"Birds:    {counts.get('bird', 0)}",
    ]

    box_w, box_h = 200, len(lines) * 22 + 12
    cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (14, 26 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)


def clear_stale_trails(active_ids: set[int]) -> None:
    """Remove trail data for tracks that no longer exist."""
    stale = [k for k in _trails if k not in active_ids]
    for k in stale:
        del _trails[k]