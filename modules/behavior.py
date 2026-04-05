# modules/behavior.py
"""
Behavior & Activity Analysis using MediaPipe Pose.

Detects:
  - Loitering      : person stationary > N seconds
  - Running        : fast centroid movement
  - Crowd formation: >= N people within radius
  - Fight (proxy)  : multiple people with high joint velocity

No heavyweight action-recognition model required — pose landmark
velocity gives reliable signals for these events on CPU.
"""

import time
import math
from collections import defaultdict, deque

try:
    import mediapipe as mp
    _MP_AVAILABLE = True
    _pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=0,        # 0 = Lite, fastest
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )
except ImportError:
    _MP_AVAILABLE = False
    _pose = None

import cv2
import numpy as np
from core.detector import Detection


# ── Tunable thresholds ────────────────────────────────────────────────
LOITER_SECONDS   = 15      # still for this long → loitering
RUNNING_SPEED    = 25      # pixels/frame centroid movement → running
CROWD_COUNT      = 5       # people within CROWD_RADIUS → crowd
CROWD_RADIUS     = 200     # pixels
FIGHT_JOINT_VEL  = 40      # avg landmark velocity → fight


class _TrackHistory:
    def __init__(self):
        self.centroids: deque  = deque(maxlen=30)
        self.first_seen: float = time.time()
        self.last_moved: float = time.time()
        self.joint_vels: deque = deque(maxlen=10)  # MediaPipe landmark vel


_histories: dict[int, _TrackHistory] = defaultdict(_TrackHistory)


def _centroid(bbox) -> tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2, (y1 + y2) / 2


def _distance(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def analyze_behavior(frame, detections: list[Detection],
                     frame_idx: int) -> list[Detection]:
    """
    Annotates each Detection.behavior field in-place.
    Also returns a list of global events (crowd, fight).
    Call this after color detection.
    """
    human_dets = [d for d in detections if d.category == "human"]
    global_events: list[str] = []

    # ── Per-person analysis ───────────────────────────────────────────
    for det in human_dets:
        tid  = det.track_id
        hist = _histories[tid]
        cx, cy = _centroid(det.bbox)

        hist.centroids.append((cx, cy, time.time()))

        # Speed (pixels between last two frames)
        speed = 0.0
        if len(hist.centroids) >= 2:
            p1, p2 = hist.centroids[-2], hist.centroids[-1]
            speed = _distance(p1, p2)
            if speed > RUNNING_SPEED * 0.5:
                hist.last_moved = time.time()

        # --- Pose landmarks (every 3rd frame for performance) ---------
        pose_label = ""
        if _MP_AVAILABLE and frame_idx % 3 == 0:
            x1, y1, x2, y2 = map(int, det.bbox)
            h_f, w_f = frame.shape[:2]
            x1,y1 = max(0,x1), max(0,y1)
            x2,y2 = min(w_f,x2), min(h_f,y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                rgb    = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                result = _pose.process(rgb)
                if result.pose_landmarks:
                    lm = result.pose_landmarks.landmark
                    # Joint velocity proxy: sum movement of key joints
                    # (shoulders, elbows, wrists)
                    key_idx = [11, 12, 13, 14, 15, 16]
                    coords  = [(lm[i].x, lm[i].y) for i in key_idx
                               if lm[i].visibility > 0.5]
                    if coords and len(hist.joint_vels) > 0:
                        prev_coords = hist.joint_vels[-1]
                        if len(prev_coords) == len(coords):
                            vel = sum(
                                _distance(a, b)
                                for a, b in zip(prev_coords, coords)
                            ) / max(len(coords), 1) * 1000
                            hist.joint_vels.append(coords)
                            if vel > FIGHT_JOINT_VEL:
                                pose_label = "aggressive"
                    else:
                        hist.joint_vels.append(coords)

        # --- Classify behavior ----------------------------------------
        stationary_secs = time.time() - hist.last_moved

        if speed > RUNNING_SPEED:
            det.behavior = "Running"
        elif stationary_secs > LOITER_SECONDS:
            det.behavior = f"Loitering({int(stationary_secs)}s)"
        elif pose_label == "aggressive":
            det.behavior = "Aggressive"
        else:
            det.behavior = ""

    # ── Crowd detection ───────────────────────────────────────────────
    centroids = [_centroid(d.bbox) for d in human_dets]
    if len(centroids) >= CROWD_COUNT:
        # Check if any dense cluster exists
        for i, c in enumerate(centroids):
            nearby = sum(
                1 for j, other in enumerate(centroids)
                if i != j and _distance(c, other) < CROWD_RADIUS
            )
            if nearby >= CROWD_COUNT - 1:
                global_events.append(
                    f"Crowd formation: {len(human_dets)} people")
                break

    # ── Fight detection (2+ aggressive persons near each other) ───────
    aggressive = [d for d in human_dets if d.behavior == "Aggressive"]
    if len(aggressive) >= 2:
        for i in range(len(aggressive)):
            for j in range(i + 1, len(aggressive)):
                if _distance(_centroid(aggressive[i].bbox),
                             _centroid(aggressive[j].bbox)) < 150:
                    global_events.append("⚠ Fight/Violence detected")
                    break

    # Purge stale histories
    active = {d.track_id for d in human_dets}
    stale  = [k for k in _histories if k not in active]
    for k in stale:
        del _histories[k]

    return global_events