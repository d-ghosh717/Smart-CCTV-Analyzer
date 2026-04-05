# video_input.py
"""
Unified video source handler: webcam, file, or RTSP stream.
Provides a simple iterator interface over frames.
"""

import cv2
import time
from utils.helpers import resize_frame


class VideoSource:
    """
    Opens and iterates a video source.

    Parameters
    ----------
    source : str | int
        'webcam' or 0  → default camera
        path string    → video file
        'rtsp://...'   → IP / RTSP stream
    max_width : int
        Resize frames wider than this (0 = no resize).
    """

    def __init__(self, source, max_width: int = 1280):
        self.max_width = max_width
        self._source = source

        if source == "webcam" or source == 0:
            self._cap = cv2.VideoCapture(0)
        elif isinstance(source, str) and source.startswith("rtsp"):
            # RTSP streams benefit from FFMPEG backend
            self._cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            self._cap = cv2.VideoCapture(source)

        if not self._cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source!r}")

        # Reduce buffer for live sources to stay close to real-time
        if source == "webcam" or (isinstance(source, str) and
                                   source.startswith("rtsp")):
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.fps_native = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.width  = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ------------------------------------------------------------------
    def __iter__(self):
        return self

    def __next__(self):
        ret, frame = self._cap.read()
        if not ret:
            raise StopIteration
        if self.max_width:
            frame = resize_frame(frame, self.max_width)
        return frame

    def release(self):
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()