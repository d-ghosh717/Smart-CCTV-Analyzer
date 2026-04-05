# main.py  — full updated version

import argparse, time, threading, cv2, os, tempfile
from web.app            import start_server, push_frame, set_pipeline_controller
from core.detector      import Detector
from core.color_detector import get_dominant_color
from core.analyzer      import FrameStats, EventDetector
from core.logger        import SessionLogger
from utils.helpers      import FPSCounter, current_timestamp
from utils.drawing      import draw_box, draw_hud, clear_stale_trails


class PipelineController:
    """
    Manages the active video source.
    Calling set_source() hot-swaps the stream without restarting.
    """
    def __init__(self):
        self._source     = None
        self._cap        = None
        self._lock       = threading.Lock()
        self._new_source = None
        self._stop       = False

    def set_source(self, source: str) -> tuple[bool, str]:
        """
        Request a source switch. Returns (ok, error_string).
        Validates the source before accepting.
        """
        if source == "stop":
            with self._lock:
                self._new_source = "stop"
            return True, ""

        # Quick validation
        if source == "webcam" or source == "0" or source == 0:
            test = cv2.VideoCapture(0)
        elif source.startswith("rtsp") or source.startswith("http"):
            test = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        else:
            test = cv2.VideoCapture(source)

        if not test.isOpened():
            test.release()
            return False, f"Cannot open: {source}"
        test.release()

        with self._lock:
            self._new_source = source
        return True, ""

    def get_pending(self):
        with self._lock:
            s = self._new_source
            self._new_source = None
        return s


def build_args():
    p = argparse.ArgumentParser()
    p.add_argument("--source",   default=None,
                   help="Optional auto-start source (webcam / file / rtsp)")
    p.add_argument("--model",    default="yolov8s.pt")
    p.add_argument("--conf",     type=float, default=0.45)
    p.add_argument("--device",   default="cpu")
    p.add_argument("--port",     type=int,   default=5000)
    p.add_argument("--det-skip", type=int,   default=3)
    p.add_argument("--save-log", action="store_true")
    p.add_argument("--no-face",  action="store_true")
    p.add_argument("--no-pose",  action="store_true")
    return p.parse_args()


def open_cap(source):
    """Open a cv2.VideoCapture for the given source string."""
    if source in ("webcam", "0"):
        cap = cv2.VideoCapture(0)
    elif source.startswith("rtsp") or source.startswith("http"):
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
    return cap


def main():
    args = build_args()

    ctrl = PipelineController()
    set_pipeline_controller(ctrl)
    start_server(port=args.port)

    detector  = Detector(args.model, args.conf, args.device)
    event_det = EventDetector()
    logger    = SessionLogger(enabled=args.save_log)
    fps_ctr   = FPSCounter()

    face_recog = None
    if not args.no_face:
        try:
            from modules.face_recognition import FaceRecognizer
            face_recog = FaceRecognizer(args.device)
        except Exception as e:
            print(f"[FaceRecog] Disabled: {e}")

    print(f"\n[CCTV] Open browser → http://localhost:{args.port}")

    # Auto-start source if provided via CLI
    if args.source:
        ctrl.set_source(args.source)

    cap         = None
    frame_idx   = 0
    color_cache: dict[int, str] = {}

    try:
        while True:
            # ── Check for source swap ──────────────────────────────
            pending = ctrl.get_pending()
            if pending == "stop":
                if cap:
                    cap.release(); cap = None
                color_cache.clear()
                frame_idx = 0
                continue
            if pending is not None:
                if cap:
                    cap.release()
                cap       = open_cap(pending)
                frame_idx = 0
                color_cache.clear()
                print(f"[Pipeline] Source → {pending!r}")

            if cap is None or not cap.isOpened():
                time.sleep(0.1)
                continue

            ret, frame = cap.read()
            if not ret:
                cap.release(); cap = None
                continue

            frame_idx += 1

            # ── Detection ─────────────────────────────────────────
            run_det = (frame_idx % args.det_skip == 0)
            detections = detector.process_frame(frame, skip=not run_det)

            # ── Color (cached per track ID) ────────────────────────
            active_ids = {d.track_id for d in detections
                          if d.track_id >= 0}
            color_cache = {k: v for k, v in color_cache.items()
                           if k in active_ids}
            for det in detections:
                if det.track_id < 0:
                    continue
                if det.track_id not in color_cache:
                    color_cache[det.track_id] = get_dominant_color(
                        frame, det.bbox,
                        upper_half=(det.category == "human"))
                det.color_name = color_cache[det.track_id]

            # ── Behavior ──────────────────────────────────────────
            behavior_events = []
            if not args.no_pose and frame_idx % 6 == 0:
                try:
                    from modules.behavior import analyze_behavior
                    behavior_events = analyze_behavior(
                        frame, detections, frame_idx)
                except Exception:
                    pass

            # ── Face ──────────────────────────────────────────────
            if face_recog and frame_idx % 15 == 0:
                try:
                    face_recog.process_frame(frame, detections)
                except Exception:
                    pass

            # ── Analyze ───────────────────────────────────────────
            stats  = FrameStats()
            stats.ingest(detections)
            events = event_det.update(stats) + behavior_events
            fps    = fps_ctr.tick()
            ts     = current_timestamp()

            # ── Draw ──────────────────────────────────────────────
            display = frame.copy()
            for det in detections:
                if det.track_id < 0: continue
                label = det.class_name
                if det.face_id:     label = det.face_id
                if det.behavior:    label += f" [{det.behavior}]"
                draw_box(display, det.bbox, det.track_id,
                         label, det.color_name, det.category)
            clear_stale_trails(active_ids)
            draw_hud(display, dict(stats.counts), fps, ts)

            # ── Push ──────────────────────────────────────────────
            _, jpeg = cv2.imencode(
                ".jpg", display, [cv2.IMWRITE_JPEG_QUALITY, 70])
            push_frame(
                jpeg.tobytes(),
                {"time": ts, "fps": round(fps,1),
                 "model": args.model,
                 "counts": dict(stats.counts),
                 "colors": {k:dict(v) for k,v in stats.colors.items()},
                 "classes":{k:dict(v) for k,v in stats.classes.items()},
                 "detections":[
                   {"track_id":   d.track_id,
                    "class_name": d.class_name,
                    "category":   d.category,
                    "color_name": d.color_name,
                    "behavior":   d.behavior,
                    "face_id":    d.face_id}
                   for d in detections]},
                events,
            )

            if args.save_log and frame_idx % 30 == 0:
                logger.log_frame(stats, events, fps)

    except KeyboardInterrupt:
        print("\n[Pipeline] Stopped.")
    except Exception:
        import traceback; traceback.print_exc()
    finally:
        if cap: cap.release()
        logger.close()


if __name__ == "__main__":
    main()