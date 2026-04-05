# core/detector.py
import os
from dataclasses import dataclass
import ultralytics
from ultralytics import YOLO
from utils.helpers import get_category, get_class_name


@dataclass
class Detection:
    track_id:   int
    class_id:   int
    class_name: str
    category:   str
    confidence: float
    bbox:       tuple
    color_name: str = ""
    behavior:   str = ""
    face_id:    str = ""


class Detector:
    def __init__(self, model_name: str = "yolov8s.pt",   # s not n
                 conf: float = 0.45, device: str = "cpu"):
        print(f"[Detector] Loading {model_name} on {device} ...")
        self.model  = YOLO(model_name)
        self.conf   = conf
        self.device = device

        pkg_dir = os.path.dirname(ultralytics.__file__)
        self._tracker_cfg = os.path.join(
            pkg_dir, "cfg", "trackers", "bytetrack.yaml")

        # Cache last result for skipped frames
        self._last_detections: list[Detection] = []

    def process_frame(self, frame,
                      skip: bool = False) -> list[Detection]:
        """
        Run YOLO on frame.
        If skip=True, return cached result from last real frame.
        """
        if skip:
            return self._last_detections

        results = self.model.track(
            frame,
            persist=True,
            conf=self.conf,
            tracker=self._tracker_cfg,
            verbose=False,
            device=self.device,
            imgsz=416,        # smaller inference size → faster
            half=False,       # half precision only on GPU
        )

        detections: list[Detection] = []
        if not results or results[0].boxes is None:
            self._last_detections = detections
            return detections

        for box in results[0].boxes:
            tid  = int(box.id.item())  if box.id  is not None else -1
            cid  = int(box.cls.item())
            conf = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(Detection(
                track_id=tid,
                class_id=cid,
                class_name=get_class_name(cid),
                category=get_category(cid),
                confidence=conf,
                bbox=(x1, y1, x2, y2),
            ))

        self._last_detections = detections
        return detections