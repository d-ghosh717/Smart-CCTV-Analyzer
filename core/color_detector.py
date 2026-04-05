# core/color_detector.py
"""
Accurate dominant color using K-Means on HSV + skin/shadow masking.
Much more reliable than the pixel-voting approach.
"""

import cv2
import numpy as np

try:
    from sklearn.cluster import KMeans
    _KMEANS = True
except ImportError:
    _KMEANS = False


# Precise HSV color ranges  (hue 0-179 in OpenCV)
_COLOR_RANGES = [
    ("Red",    [  0,  0], [10, 179],  80, 255,  50, 255),
    ("Red",    [160,  0], [179,179],  80, 255,  50, 255),
    ("Orange", [ 10,  0], [ 20,179],  80, 255,  80, 255),
    ("Yellow", [ 20,  0], [ 35,179],  80, 255,  80, 255),
    ("Green",  [ 35,  0], [ 85,179],  50, 255,  40, 255),
    ("Cyan",   [ 85,  0], [100,179],  50, 255,  40, 255),
    ("Blue",   [100,  0], [130,179],  50, 255,  40, 255),
    ("Purple", [130,  0], [160,179],  40, 255,  40, 255),
    ("Pink",   [  0,  0], [ 10,179],  20,  79, 150, 255),
    ("Brown",  [  8,  0], [ 20,179],  60, 200,  20, 120),
]


def _hsv_to_name(h: int, s: int, v: int) -> str:
    """Convert a single HSV triplet to color name."""
    if v < 40:
        return "Black"
    if v > 200 and s < 30:
        return "White"
    if s < 40:
        if v > 170:
            return "Light Gray"
        return "Gray"

    for name, (h1, _), (h2, __), smin, smax, vmin, vmax in _COLOR_RANGES:
        if h1 <= h <= h2 and smin <= s <= smax and vmin <= v <= vmax:
            return name
    return "Gray"


def _mask_skin_and_shadow(hsv_crop: np.ndarray) -> np.ndarray:
    """
    Returns a boolean mask that is True for non-skin, non-shadow pixels.
    Removes face/hand areas (skin tones) so they don't pollute shirt color.
    """
    h = hsv_crop[:, :, 0]
    s = hsv_crop[:, :, 1]
    v = hsv_crop[:, :, 2]

    # Skin: hue 0-25, low-mid saturation, medium-high value
    skin   = (h <= 25) & (s >= 15) & (s <= 170) & (v >= 80)
    # Deep shadow: very dark pixels
    shadow = v < 35
    return ~skin & ~shadow


def get_dominant_color(frame: np.ndarray, bbox: tuple,
                       upper_half: bool = True) -> str:
    """
    Returns the dominant clothing/object color as an English string.

    Strategy
    --------
    1. Crop the bounding box (top 50% for people = shirt area)
    2. Remove skin-toned and very dark shadow pixels
    3. Run K-Means (k=2) on remaining pixels → pick dominant cluster
    4. Map cluster centroid HSV → color name
    """
    x1, y1, x2, y2 = map(int, bbox)
    h_f, w_f = frame.shape[:2]
    x1 = max(0, x1 + int((x2-x1)*0.1))   # trim 10% sides (background)
    y1 = max(0, y1)
    x2 = min(w_f, x2 - int((x2-x1)*0.1))
    y2 = min(h_f, y2)

    if x2 - x1 < 12 or y2 - y1 < 12:
        return ""

    crop = frame[y1:y2, x1:x2]

    if upper_half:
        # Top 45% = torso/shirt area for people
        cut  = max(8, int(crop.shape[0] * 0.45))
        crop = crop[:cut, :]

    # Resize for speed (32×32 max)
    h_c, w_c = crop.shape[:2]
    scale = min(1.0, 32 / max(h_c, w_c))
    small = cv2.resize(crop,
                       (max(4, int(w_c*scale)),
                        max(4, int(h_c*scale))),
                       interpolation=cv2.INTER_AREA)

    hsv   = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask  = _mask_skin_and_shadow(hsv)
    pixels = hsv[mask].reshape(-1, 3).astype(np.float32)

    if len(pixels) < 10:
        # Fallback: use all pixels if masking left too few
        pixels = hsv.reshape(-1, 3).astype(np.float32)

    if len(pixels) < 4:
        return ""

    # K-Means with k=2 — dominant cluster = most-populated
    if _KMEANS and len(pixels) >= 8:
        try:
            km = KMeans(n_clusters=2, n_init=3,
                        max_iter=20, random_state=0)
            km.fit(pixels)
            labels, centers = km.labels_, km.cluster_centers_
            counts   = np.bincount(labels)
            dominant = centers[np.argmax(counts)]
            h, s, v  = int(dominant[0]), int(dominant[1]), int(dominant[2])
        except Exception:
            h, s, v = _median_hsv(pixels)
    else:
        h, s, v = _median_hsv(pixels)

    return _hsv_to_name(h, s, v)


def _median_hsv(pixels: np.ndarray) -> tuple[int, int, int]:
    """Fallback: use median of all pixels."""
    med = np.median(pixels, axis=0)
    return int(med[0]), int(med[1]), int(med[2])