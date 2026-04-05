# modules/face_recognition.py
"""
Face recognition using facenet-pytorch.

Workflow:
  1. On startup, build embeddings DB from images in data/faces/
  2. On each frame, extract face crops from person detections
  3. Match against DB using cosine similarity
  4. Annotate Detection.face_id with name or "Unknown"

To add a known person: drop their photo in data/faces/Name.jpg
(one clear frontal face per image, filename = display name)
"""

import os
import pickle
import numpy as np
from pathlib import Path

try:
    import torch
    from facenet_pytorch import MTCNN, InceptionResnetV1
    import cv2
    _AVAILABLE = True
except ImportError:
    _AVAILABLE = False

from core.detector import Detection

FACES_DIR   = Path("data/faces")
DB_PATH     = Path("data/face_db.pkl")
MATCH_THRESH = 0.75   # cosine similarity threshold


class FaceRecognizer:
    def __init__(self, device: str = "cpu"):
        if not _AVAILABLE:
            print("[FaceRecog] facenet-pytorch not installed — skipping.")
            self.enabled = False
            return
        self.enabled = True
        self.device  = torch.device(device if device != "0" else "cuda")

        self.mtcnn  = MTCNN(keep_all=True, device=self.device,
                            min_face_size=40)
        self.resnet = InceptionResnetV1(pretrained="vggface2"
                                       ).eval().to(self.device)

        self._db: dict[str, np.ndarray] = {}   # name → embedding
        self._load_or_build_db()

    # ── Database ──────────────────────────────────────────────────────
    def _build_embedding(self, img_bgr) -> np.ndarray | None:
        import torch
        rgb  = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        from PIL import Image
        pil  = Image.fromarray(rgb)
        face = self.mtcnn(pil)
        if face is None:
            return None
        face = face[0].unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.resnet(face).cpu().numpy()[0]
        return emb / np.linalg.norm(emb)   # L2-normalise

    def _load_or_build_db(self):
        """Build or reload face embedding database from data/faces/."""
        FACES_DIR.mkdir(parents=True, exist_ok=True)
        face_images = list(FACES_DIR.glob("*.jpg")) + \
                      list(FACES_DIR.glob("*.png"))

        # Rebuild if DB missing or stale
        if DB_PATH.exists():
            with open(DB_PATH, "rb") as f:
                self._db = pickle.load(f)
            print(f"[FaceRecog] Loaded DB: {len(self._db)} identities")
        else:
            self._db = {}

        changed = False
        for img_path in face_images:
            name = img_path.stem   # filename without extension = person name
            if name not in self._db:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                emb = self._build_embedding(img)
                if emb is not None:
                    self._db[name] = emb
                    changed = True
                    print(f"[FaceRecog] Enrolled: {name}")

        if changed:
            with open(DB_PATH, "wb") as f:
                pickle.dump(self._db, f)
            print(f"[FaceRecog] DB saved ({len(self._db)} identities)")

    # ── Per-frame inference ───────────────────────────────────────────
    def process_frame(self, frame,
                      detections: list[Detection]) -> None:
        """
        Annotates Detection.face_id for each person detection in-place.
        Runs only on person-category boxes.
        """
        if not self.enabled or not self._db:
            return

        import torch
        from PIL import Image

        persons = [d for d in detections
                   if d.category == "human" and d.track_id >= 0]

        for det in persons:
            x1, y1, x2, y2 = map(int, det.bbox)
            h_f, w_f = frame.shape[:2]
            x1,y1 = max(0,x1), max(0,y1)
            x2,y2 = min(w_f,x2), min(h_f,y2)
            crop = frame[y1:y2, x1:x2]
            if crop.shape[0] < 40 or crop.shape[1] < 40:
                continue

            emb = self._build_embedding(crop)
            if emb is None:
                det.face_id = "Unknown"
                continue

            # Cosine similarity against all enrolled faces
            best_name, best_sim = "Unknown", 0.0
            for name, ref_emb in self._db.items():
                sim = float(np.dot(emb, ref_emb))
                if sim > best_sim:
                    best_sim, best_name = sim, name

            det.face_id = best_name if best_sim >= MATCH_THRESH else "Unknown"