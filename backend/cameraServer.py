import asyncio
import base64
import json
import os
import sys
import threading
import time
import urllib.request
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from picamera2 import Picamera2
except ModuleNotFoundError:
    # Raspberry Pi OS often installs picamera2 in system dist-packages.
    sys_dist_packages = "/usr/lib/python3/dist-packages"
    if os.path.isdir(sys_dist_packages) and sys_dist_packages not in sys.path:
        sys.path.append(sys_dist_packages)
        try:
            from picamera2 import Picamera2
        except ModuleNotFoundError:
            Picamera2 = None
    else:
        Picamera2 = None

try:
    import mediapipe as mp
except ModuleNotFoundError:
    mp = None

try:
    from ultralytics import YOLO
except ModuleNotFoundError:
    YOLO = None


def env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default


def env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None:
        return default
    value = value.strip()
    return value if value else default


def resolve_face_cascade_path() -> str:
    candidates = [
        "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml",
        "/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml",
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise RuntimeError("Could not find haarcascade_frontalface_default.xml")


@dataclass
class RuntimeConfig:
    stream_fps: float = env_float("STUDY_AGENT_STREAM_FPS", 7.0)
    camera_loop_fps: float = env_float("STUDY_AGENT_CAMERA_FPS", 9.0)
    camera_width: int = env_int("STUDY_AGENT_CAMERA_WIDTH", 960)
    camera_height: int = env_int("STUDY_AGENT_CAMERA_HEIGHT", 540)
    analysis_width: int = env_int("STUDY_AGENT_ANALYSIS_WIDTH", 720)
    face_presence_grace_seconds: float = env_float(
        "STUDY_AGENT_FACE_PRESENCE_GRACE_SECONDS", 1.6
    )
    look_down_center_y_threshold: float = env_float(
        "STUDY_AGENT_LOOK_DOWN_CENTER_Y", 0.66
    )
    look_down_seconds: float = env_float("STUDY_AGENT_LOOK_DOWN_SECONDS", 1.8)
    recovery_seconds: float = env_float("STUDY_AGENT_RECOVERY_SECONDS", 0.8)
    jpeg_quality: int = env_int("STUDY_AGENT_JPEG_QUALITY", 75)
    camera_index: int = env_int("STUDY_AGENT_CAMERA_INDEX", 0)

    head_down_pitch_degrees: float = env_float("STUDY_AGENT_HEAD_DOWN_PITCH", 12.0)
    head_down_nose_eye_ratio: float = env_float("STUDY_AGENT_HEAD_DOWN_RATIO", 0.40)
    pitch_invert: bool = env_bool("STUDY_AGENT_PITCH_INVERT", False)
    head_down_pitch_delta: float = env_float("STUDY_AGENT_HEAD_DOWN_PITCH_DELTA", 5.0)
    head_down_ratio_delta: float = env_float("STUDY_AGENT_HEAD_DOWN_RATIO_DELTA", 0.05)
    center_y_delta_threshold: float = env_float("STUDY_AGENT_CENTER_Y_DELTA", 0.18)
    allow_haar_center_fallback: bool = env_bool(
        "STUDY_AGENT_ALLOW_HAAR_CENTER_FALLBACK", False
    )
    baseline_warmup_seconds: float = env_float("STUDY_AGENT_BASELINE_WARMUP_SECONDS", 3.0)
    baseline_fast_alpha: float = env_float("STUDY_AGENT_BASELINE_FAST_ALPHA", 0.20)
    baseline_slow_alpha: float = env_float("STUDY_AGENT_BASELINE_SLOW_ALPHA", 0.035)
    head_down_mode: str = env_str("STUDY_AGENT_HEAD_DOWN_MODE", "hybrid_pose_eye")
    eye_down_ratio_threshold: float = env_float("STUDY_AGENT_EYE_DOWN_RATIO", 0.64)
    eye_down_ratio_delta: float = env_float("STUDY_AGENT_EYE_DOWN_DELTA", 0.10)
    mesh_min_detection_confidence: float = env_float(
        "STUDY_AGENT_MESH_MIN_DET_CONF", 0.35
    )
    mesh_min_tracking_confidence: float = env_float(
        "STUDY_AGENT_MESH_MIN_TRACK_CONF", 0.35
    )
    mesh_refine_landmarks: bool = env_bool("STUDY_AGENT_MESH_REFINE_LANDMARKS", True)
    face_detection_model_selection: int = env_int("STUDY_AGENT_FACE_DET_MODEL", 0)
    face_detection_min_confidence: float = env_float(
        "STUDY_AGENT_FACE_DET_MIN_CONF", 0.35
    )
    distracted_on_frames: int = env_int("STUDY_AGENT_DISTRACTED_ON_FRAMES", 2)
    distracted_off_frames: int = env_int("STUDY_AGENT_DISTRACTED_OFF_FRAMES", 3)

    require_phone_for_alarm: bool = env_bool("STUDY_AGENT_REQUIRE_PHONE", True)
    fallback_head_only_if_no_phone_detector: bool = env_bool(
        "STUDY_AGENT_HEAD_ONLY_IF_NO_PHONE", True
    )

    phone_detection_enabled: bool = env_bool("STUDY_AGENT_PHONE_DETECTION", True)
    phone_model_path: str = os.getenv("STUDY_AGENT_PHONE_MODEL", "yolov8n.pt")
    phone_confidence_threshold: float = env_float("STUDY_AGENT_PHONE_CONF", 0.20)
    phone_detect_every_n_frames: int = env_int("STUDY_AGENT_PHONE_EVERY_N", 2)
    phone_hold_seconds: float = env_float("STUDY_AGENT_PHONE_HOLD_SECONDS", 1.8)
    phone_class_id: int = env_int("STUDY_AGENT_PHONE_CLASS_ID", 67)
    phone_inference_size: int = env_int("STUDY_AGENT_PHONE_IMGSZ", 416)

    yunet_enabled: bool = env_bool("STUDY_AGENT_YUNET_ENABLED", True)
    yunet_model_path: str = env_str(
        "STUDY_AGENT_YUNET_MODEL_PATH",
        str(Path(__file__).resolve().parent / "models" / "face_detection_yunet_2023mar.onnx"),
    )
    yunet_model_url: str = env_str(
        "STUDY_AGENT_YUNET_MODEL_URL",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    )
    yunet_score_threshold: float = env_float("STUDY_AGENT_YUNET_SCORE_THRESHOLD", 0.7)
    yunet_nms_threshold: float = env_float("STUDY_AGENT_YUNET_NMS_THRESHOLD", 0.3)
    yunet_top_k: int = env_int("STUDY_AGENT_YUNET_TOP_K", 500)


class ControlRequest(BaseModel):
    action: Literal[
        "pause",
        "resume",
        "mute",
        "unmute",
        "toggle_pause",
        "toggle_mute",
        "recalibrate",
    ]


class StudyAgentRuntime:
    def __init__(self) -> None:
        self.config = RuntimeConfig()
        self.lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.capture_thread: threading.Thread | None = None

        self.picam2 = None
        self.cv_camera = None
        self.camera_source = "not_initialized"
        self.camera_error = ""

        self.face_cascade = cv2.CascadeClassifier(resolve_face_cascade_path())
        if self.face_cascade.empty():
            raise RuntimeError("Failed to load face cascade classifier")

        self.face_mesh = None
        self.face_detection = None
        self.yunet_detector = None
        self.yunet_error = ""
        self.face_detector_mode = "haar_cascade"
        self.phone_detector = None
        self.phone_detector_error = ""

        self._setup_face_detector()
        self._setup_phone_detector()

        self.frame_b64 = ""
        self.frame_id = 0
        self.frame_timestamp = 0.0

        self.paused = False
        self.muted = False
        self.alarm_active = False
        self.attention_state = "booting"
        self.face_present = False
        self.face_center_y_ratio = 0.0
        self.head_pitch_degrees = 0.0
        self.head_pose_score = 0.0
        self.eye_down_ratio = 0.5
        self.head_down = False
        self.face_inferred = False
        self.phone_detected = False
        self.phone_confidence = 0.0
        self.distraction_seconds = 0.0
        self.connected_clients = 0

        self._look_down_since: float | None = None
        self._focused_since: float | None = None
        self._last_attention_state = "booting"
        self._last_alarm_state = False

        self._phone_frame_counter = 0
        self._last_phone_seen_at = 0.0
        self._last_phone_conf = 0.0
        self._last_phone_bbox = None
        self._last_face_seen_at = 0.0
        self._last_face_data = None
        self._face_inferred = False
        self._baseline_started_at: float | None = None
        self._baseline_pitch: float | None = None
        self._baseline_ratio: float | None = None
        self._baseline_center_y: float | None = None
        self._baseline_eye_ratio: float | None = None
        self._latest_pitch_delta = 0.0
        self._latest_ratio_delta = 0.0
        self._latest_center_delta = 0.0
        self._latest_eye_delta = 0.0
        self._head_down_reason = "none"
        self._distracted_true_frames = 0
        self._distracted_false_frames = 0

        backend_dir = Path(__file__).resolve().parent
        self.log_path = backend_dir / "logs" / "events.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_event(
            "session_boot",
            {
                "config": {
                    "stream_fps": self.config.stream_fps,
                    "camera_loop_fps": self.config.camera_loop_fps,
                    "face_presence_grace_seconds": self.config.face_presence_grace_seconds,
                    "require_phone_for_alarm": self.config.require_phone_for_alarm,
                    "look_down_seconds": self.config.look_down_seconds,
                    "head_down_pitch_degrees": self.config.head_down_pitch_degrees,
                    "head_down_nose_eye_ratio": self.config.head_down_nose_eye_ratio,
                    "head_down_pitch_delta": self.config.head_down_pitch_delta,
                    "head_down_ratio_delta": self.config.head_down_ratio_delta,
                    "center_y_delta_threshold": self.config.center_y_delta_threshold,
                    "allow_haar_center_fallback": self.config.allow_haar_center_fallback,
                    "head_down_mode": self.config.head_down_mode,
                    "eye_down_ratio_threshold": self.config.eye_down_ratio_threshold,
                    "eye_down_ratio_delta": self.config.eye_down_ratio_delta,
                    "mesh_min_detection_confidence": self.config.mesh_min_detection_confidence,
                    "mesh_min_tracking_confidence": self.config.mesh_min_tracking_confidence,
                    "mesh_refine_landmarks": self.config.mesh_refine_landmarks,
                    "face_detection_model_selection": self.config.face_detection_model_selection,
                    "face_detection_min_confidence": self.config.face_detection_min_confidence,
                    "phone_confidence_threshold": self.config.phone_confidence_threshold,
                    "phone_inference_size": self.config.phone_inference_size,
                    "distracted_on_frames": self.config.distracted_on_frames,
                    "distracted_off_frames": self.config.distracted_off_frames,
                },
                "detectors": {
                    "face_detector_mode": self.face_detector_mode,
                    "yunet_ready": self.yunet_detector is not None,
                    "yunet_error": self.yunet_error,
                    "phone_detector_ready": self.phone_detector is not None,
                    "phone_detector_error": self.phone_detector_error,
                },
            },
        )

    def _setup_face_detector(self) -> None:
        if mp is not None:
            try:
                self.face_mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=False,
                    max_num_faces=1,
                    refine_landmarks=self.config.mesh_refine_landmarks,
                    min_detection_confidence=self.config.mesh_min_detection_confidence,
                    min_tracking_confidence=self.config.mesh_min_tracking_confidence,
                )
                self.face_detection = mp.solutions.face_detection.FaceDetection(
                    model_selection=self.config.face_detection_model_selection,
                    min_detection_confidence=self.config.face_detection_min_confidence,
                )
                self.face_detector_mode = "mediapipe_mesh+detect"
            except Exception as exc:
                self.face_mesh = None
                self.face_detection = None
                self.face_detector_mode = "haar_cascade"
                self.camera_error = f"FaceMesh unavailable, using fallback detectors: {exc}"

        self._setup_yunet_detector()

    def _setup_yunet_detector(self) -> None:
        if not self.config.yunet_enabled:
            self.yunet_error = "disabled by env"
            return
        if not hasattr(cv2, "FaceDetectorYN_create"):
            self.yunet_error = "OpenCV build missing FaceDetectorYN"
            return

        model_path = Path(self.config.yunet_model_path)
        try:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            if not model_path.exists():
                urllib.request.urlretrieve(self.config.yunet_model_url, model_path)

            self.yunet_detector = cv2.FaceDetectorYN_create(
                str(model_path),
                "",
                (320, 320),
                self.config.yunet_score_threshold,
                self.config.yunet_nms_threshold,
                self.config.yunet_top_k,
            )
            self.yunet_error = ""
        except Exception as exc:
            self.yunet_detector = None
            self.yunet_error = f"yunet init failed: {exc}"

    def _setup_phone_detector(self) -> None:
        if not self.config.phone_detection_enabled:
            self.phone_detector_error = "phone detection disabled by env"
            return
        if YOLO is None:
            self.phone_detector_error = "ultralytics not installed"
            return

        try:
            self.phone_detector = YOLO(self.config.phone_model_path)
            self.phone_detector_error = ""
        except Exception as exc:
            self.phone_detector = None
            self.phone_detector_error = f"phone detector init failed: {exc}"

    def start(self) -> None:
        if self.capture_thread is not None and self.capture_thread.is_alive():
            return
        self.stop_event.clear()
        self.capture_thread = threading.Thread(
            target=self._capture_loop,
            name="study-agent-camera-loop",
            daemon=True,
        )
        self.capture_thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.capture_thread is not None:
            self.capture_thread.join(timeout=4)
        self._release_camera()

    def increment_clients(self) -> None:
        with self.lock:
            self.connected_clients += 1
            count = self.connected_clients
        self.log_event("client_connected", {"connected_clients": count})

    def decrement_clients(self) -> None:
        with self.lock:
            self.connected_clients = max(0, self.connected_clients - 1)
            count = self.connected_clients
        self.log_event("client_disconnected", {"connected_clients": count})

    def apply_control(self, action: str) -> dict:
        with self.lock:
            if action == "pause":
                self.paused = True
            elif action == "resume":
                self.paused = False
            elif action == "mute":
                self.muted = True
            elif action == "unmute":
                self.muted = False
            elif action == "toggle_pause":
                self.paused = not self.paused
            elif action == "toggle_mute":
                self.muted = not self.muted
            elif action == "recalibrate":
                self._baseline_started_at = None
                self._baseline_pitch = None
                self._baseline_ratio = None
                self._baseline_center_y = None
                self._baseline_eye_ratio = None
                self._distracted_true_frames = 0
                self._distracted_false_frames = 0

            if self.paused or self.muted:
                self.alarm_active = False

            snapshot = self.get_state_snapshot_unlocked()

        self.log_event("control_action", {"action": action, "state": snapshot})
        return snapshot

    def get_state_snapshot(self) -> dict:
        with self.lock:
            return self.get_state_snapshot_unlocked()

    def get_state_snapshot_unlocked(self) -> dict:
        return {
            "camera_source": self.camera_source,
            "camera_error": self.camera_error,
            "connected_clients": self.connected_clients,
            "paused": self.paused,
            "muted": self.muted,
            "alarm_active": self.alarm_active,
            "attention_state": self.attention_state,
            "face_present": self.face_present,
            "face_center_y_ratio": round(self.face_center_y_ratio, 3),
            "head_pitch_degrees": round(self.head_pitch_degrees, 2),
            "head_pose_score": round(self.head_pose_score, 3),
            "eye_down_ratio": round(self.eye_down_ratio, 3),
            "head_pitch_delta": round(self._latest_pitch_delta, 2),
            "head_ratio_delta": round(self._latest_ratio_delta, 3),
            "head_center_delta": round(self._latest_center_delta, 3),
            "head_eye_delta": round(self._latest_eye_delta, 3),
            "head_down_reason": self._head_down_reason,
            "head_down": self.head_down,
            "face_inferred": self.face_inferred,
            "phone_detected": self.phone_detected,
            "phone_confidence": round(self.phone_confidence, 3),
            "baseline_ready": self._baseline_pitch is not None,
            "baseline_pitch": None if self._baseline_pitch is None else round(self._baseline_pitch, 2),
            "baseline_ratio": None if self._baseline_ratio is None else round(self._baseline_ratio, 3),
            "baseline_center_y": None
            if self._baseline_center_y is None
            else round(self._baseline_center_y, 3),
            "baseline_eye_ratio": None
            if self._baseline_eye_ratio is None
            else round(self._baseline_eye_ratio, 3),
            "face_detector_mode": self.face_detector_mode,
            "yunet_ready": self.yunet_detector is not None,
            "yunet_error": self.yunet_error,
            "phone_detector_ready": self.phone_detector is not None,
            "phone_detector_error": self.phone_detector_error,
            "require_phone_for_alarm": self.config.require_phone_for_alarm,
            "head_down_mode": self.config.head_down_mode,
            "distraction_seconds": round(self.distraction_seconds, 2),
            "frame_timestamp": self.frame_timestamp,
        }

    def get_stream_packet(self) -> dict:
        with self.lock:
            return {
                "type": "frame",
                "frame_id": self.frame_id,
                "timestamp": self.frame_timestamp,
                "jpeg": self.frame_b64,
                "state": self.get_state_snapshot_unlocked(),
            }

    def log_event(self, event_type: str, payload: dict) -> None:
        record = {
            "timestamp": time.time(),
            "event_type": event_type,
            "payload": payload,
        }
        line = json.dumps(record, separators=(",", ":"))
        with self.log_lock:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")

    def _capture_loop(self) -> None:
        try:
            self._initialize_camera()
            self.log_event("camera_started", {"camera_source": self.camera_source})
        except Exception as exc:
            with self.lock:
                self.camera_error = str(exc)
                self.camera_source = "failed"
            self.log_event("camera_failed", {"error": str(exc)})
            return

        target_interval = 1.0 / max(self.config.camera_loop_fps, 1.0)

        while not self.stop_event.is_set():
            start = time.time()
            frame = self._read_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            now = time.time()
            analysis = self._analyze_frame(frame, now)
            annotated = self._annotate_frame(frame, analysis)
            frame_b64 = self._encode_jpeg(annotated)
            self._update_state_from_analysis(analysis, frame_b64, now)

            elapsed = time.time() - start
            sleep_for = max(0.0, target_interval - elapsed)
            if sleep_for > 0:
                time.sleep(sleep_for)

    def _initialize_camera(self) -> None:
        if Picamera2 is not None:
            try:
                self.picam2 = Picamera2()
                config = self.picam2.create_video_configuration(
                    main={"size": (self.config.camera_width, self.config.camera_height)}
                )
                self.picam2.configure(config)
                self.picam2.start()
                with self.lock:
                    self.camera_source = "Picamera2"
                    self.camera_error = ""
                return
            except Exception as exc:
                with self.lock:
                    self.camera_error = f"Picamera2 unavailable: {exc}"
                self.picam2 = None

        self.cv_camera = cv2.VideoCapture(self.config.camera_index)
        if not self.cv_camera.isOpened():
            raise RuntimeError(
                "Failed to open camera. Ensure no other process owns it and /dev/video0 is accessible."
            )

        self.cv_camera.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera_width)
        self.cv_camera.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera_height)

        with self.lock:
            self.camera_source = f"OpenCV VideoCapture({self.config.camera_index})"
            self.camera_error = ""

    def _release_camera(self) -> None:
        if self.cv_camera is not None:
            self.cv_camera.release()
            self.cv_camera = None
        if self.picam2 is not None:
            self.picam2.stop()
            self.picam2 = None
        if self.face_mesh is not None:
            self.face_mesh.close()
            self.face_mesh = None
        if self.face_detection is not None:
            self.face_detection.close()
            self.face_detection = None
        self.yunet_detector = None

    def _read_frame(self):
        if self.picam2 is not None:
            frame_rgb = self.picam2.capture_array()
            return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        if self.cv_camera is not None:
            ok, frame = self.cv_camera.read()
            if ok:
                return frame

        return None

    def _resize_for_analysis(self, frame):
        source_height, source_width = frame.shape[:2]
        if source_width <= self.config.analysis_width:
            return frame, 1.0

        scale = self.config.analysis_width / float(source_width)
        resized = cv2.resize(
            frame,
            (int(source_width * scale), int(source_height * scale)),
            interpolation=cv2.INTER_AREA,
        )
        return resized, scale

    def _detect_face_with_mediapipe(self, frame_small, scale: float) -> dict:
        if self.face_mesh is None:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)
        if not result.multi_face_landmarks:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        landmarks = result.multi_face_landmarks[0].landmark
        frame_height, frame_width = frame_small.shape[:2]
        points = np.array(
            [[landmark.x * frame_width, landmark.y * frame_height] for landmark in landmarks],
            dtype=np.float32,
        )

        x_min, y_min = points.min(axis=0)
        x_max, y_max = points.max(axis=0)
        bbox_small = (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))

        x, y, w, h = bbox_small
        bbox = (
            int(x / scale),
            int(y / scale),
            int(w / scale),
            int(h / scale),
        )

        center_y_ratio = ((y + (h / 2.0)) / float(frame_height))
        pitch_degrees = self._estimate_pitch_degrees(landmarks, frame_width, frame_height)
        nose_eye_ratio = self._estimate_nose_eye_ratio(landmarks)
        eye_down_ratio = self._estimate_eye_down_ratio(landmarks)

        return {
            "face_present": True,
            "bbox": bbox,
            "face_center_y_ratio": float(center_y_ratio),
            "head_pitch_degrees": float(pitch_degrees),
            "head_pose_score": float(nose_eye_ratio),
            "eye_down_ratio": float(eye_down_ratio),
        }

    def _detect_face_with_mediapipe_detection(self, frame_small, scale: float) -> dict:
        if self.face_detection is None:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
        result = self.face_detection.process(rgb)
        if not result.detections:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        frame_height, frame_width = frame_small.shape[:2]
        best_bbox = None
        best_area = -1
        best_pose_score = 0.0
        best_pitch_degrees = 0.0
        for detection in result.detections:
            bbox_rel = detection.location_data.relative_bounding_box
            x = max(0, int(bbox_rel.xmin * frame_width))
            y = max(0, int(bbox_rel.ymin * frame_height))
            w = int(bbox_rel.width * frame_width)
            h = int(bbox_rel.height * frame_height)
            if w <= 0 or h <= 0:
                continue
            area = w * h
            if area > best_area:
                best_area = area
                best_bbox = (x, y, w, h)
                pose_metrics = self._estimate_pose_from_detection_keypoints(
                    detection.location_data.relative_keypoints
                )
                best_pose_score = pose_metrics["pose_score"]
                best_pitch_degrees = pose_metrics["pitch_degrees"]

        if best_bbox is None:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        x, y, w, h = best_bbox
        bbox = (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
        center_y_ratio = (y + (h / 2.0)) / float(frame_height)
        return {
            "face_present": True,
            "bbox": bbox,
            "face_center_y_ratio": float(center_y_ratio),
            "head_pitch_degrees": float(best_pitch_degrees),
            "head_pose_score": float(best_pose_score),
            "eye_down_ratio": 0.5,
        }

    def _detect_face_with_yunet(self, frame_small, scale: float) -> dict:
        if self.yunet_detector is None:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        frame_height, frame_width = frame_small.shape[:2]
        try:
            self.yunet_detector.setInputSize((frame_width, frame_height))
            _, faces = self.yunet_detector.detect(frame_small)
        except Exception as exc:
            self.yunet_error = f"yunet detect failed: {exc}"
            faces = None

        if faces is None or len(faces) == 0:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        best_face = None
        best_score = -1.0
        for face in faces:
            x, y, w, h, *_rest, score = face.tolist()
            area = max(w * h, 1.0)
            weighted = (score * 2.0) + (area / float(frame_width * frame_height))
            if weighted > best_score:
                best_score = weighted
                best_face = (x, y, w, h)

        if best_face is None:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        x, y, w, h = best_face
        x = max(0, int(x))
        y = max(0, int(y))
        w = max(1, int(w))
        h = max(1, int(h))
        bbox = (int(x / scale), int(y / scale), int(w / scale), int(h / scale))
        center_y_ratio = (y + (h / 2.0)) / float(frame_height)
        return {
            "face_present": True,
            "bbox": bbox,
            "face_center_y_ratio": float(center_y_ratio),
            "head_pitch_degrees": 0.0,
            "head_pose_score": 0.0,
            "eye_down_ratio": 0.5,
        }

    def _detect_face_with_haar(self, frame_small, scale: float) -> dict:
        gray = cv2.cvtColor(frame_small, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=4,
            minSize=(70, 70),
        )

        if len(faces) == 0:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        center_y_ratio = (y + (h / 2.0)) / float(frame_small.shape[0])
        bbox = (
            int(x / scale),
            int(y / scale),
            int(w / scale),
            int(h / scale),
        )
        return {
            "face_present": True,
            "bbox": bbox,
            "face_center_y_ratio": float(center_y_ratio),
            "head_pitch_degrees": 0.0,
            "head_pose_score": 0.0,
            "eye_down_ratio": 0.5,
        }

    def _estimate_pitch_degrees(self, landmarks, frame_width: int, frame_height: int) -> float:
        # Landmark indices from MediaPipe face mesh.
        landmark_ids = [1, 152, 33, 263, 61, 291]
        image_points = np.array(
            [
                [
                    landmarks[idx].x * frame_width,
                    landmarks[idx].y * frame_height,
                ]
                for idx in landmark_ids
            ],
            dtype=np.float64,
        )

        model_points = np.array(
            [
                (0.0, 0.0, 0.0),       # Nose tip
                (0.0, -330.0, -65.0),  # Chin
                (-225.0, 170.0, -135.0),  # Left eye outer corner
                (225.0, 170.0, -135.0),   # Right eye outer corner
                (-150.0, -150.0, -125.0), # Left mouth corner
                (150.0, -150.0, -125.0),  # Right mouth corner
            ],
            dtype=np.float64,
        )

        focal_length = float(frame_width)
        center = (frame_width / 2.0, frame_height / 2.0)
        camera_matrix = np.array(
            [
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not success:
            return 0.0

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        angles, *_ = cv2.RQDecomp3x3(rotation_matrix)
        pitch = float(angles[0])
        return -pitch if self.config.pitch_invert else pitch

    def _estimate_nose_eye_ratio(self, landmarks) -> float:
        left_eye_y = landmarks[33].y
        right_eye_y = landmarks[263].y
        nose_y = landmarks[1].y
        chin_y = landmarks[152].y

        eye_center_y = (left_eye_y + right_eye_y) / 2.0
        face_height = max(chin_y - eye_center_y, 0.0001)
        return float((nose_y - eye_center_y) / face_height)

    def _estimate_eye_down_ratio(self, landmarks) -> float:
        # Uses iris center when available (refine_landmarks=True). Ratio > ~0.6 means gaze shifted down.
        if len(landmarks) <= 473:
            return 0.5

        left_top = landmarks[159].y
        left_bottom = landmarks[145].y
        left_iris = landmarks[468].y

        right_top = landmarks[386].y
        right_bottom = landmarks[374].y
        right_iris = landmarks[473].y

        left_span = max(left_bottom - left_top, 0.0001)
        right_span = max(right_bottom - right_top, 0.0001)
        left_ratio = (left_iris - left_top) / left_span
        right_ratio = (right_iris - right_top) / right_span
        return float((left_ratio + right_ratio) / 2.0)

    def _estimate_pose_from_detection_keypoints(self, keypoints) -> dict:
        # MediaPipe face detection provides eye/nose/mouth keypoints that still work when mesh fails.
        if keypoints is None or len(keypoints) < 4:
            return {"pose_score": 0.0, "pitch_degrees": 0.0}

        right_eye = keypoints[0]
        left_eye = keypoints[1]
        nose = keypoints[2]
        mouth = keypoints[3]

        eye_center_y = (left_eye.y + right_eye.y) / 2.0
        face_height = max(mouth.y - eye_center_y, 0.0001)
        nose_ratio = (nose.y - eye_center_y) / face_height

        # Convert relative ratio into a pseudo degree scale for thresholding compatibility.
        pitch_degrees = (nose_ratio - 0.52) * 55.0
        return {
            "pose_score": float(nose_ratio),
            "pitch_degrees": float(pitch_degrees),
        }

    def _detect_phone(self, frame_small, scale: float, now: float) -> dict:
        if self.phone_detector is None:
            return {
                "phone_visible": False,
                "phone_confidence": 0.0,
                "phone_bbox": None,
            }

        self._phone_frame_counter += 1
        run_detection = self._phone_frame_counter % max(1, self.config.phone_detect_every_n_frames) == 0
        if run_detection:
            try:
                results = self.phone_detector(
                    frame_small,
                    conf=self.config.phone_confidence_threshold,
                    classes=[self.config.phone_class_id],
                    imgsz=self.config.phone_inference_size,
                    verbose=False,
                )
                best_conf = 0.0
                best_bbox = None
                for result in results:
                    if result.boxes is None:
                        continue
                    for box in result.boxes:
                        confidence = float(box.conf[0].item())
                        if confidence <= best_conf:
                            continue
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        best_conf = confidence
                        best_bbox = (int(x1), int(y1), int(x2 - x1), int(y2 - y1))

                if best_bbox is not None:
                    self._last_phone_seen_at = now
                    self._last_phone_conf = best_conf
                    self._last_phone_bbox = (
                        int(best_bbox[0] / scale),
                        int(best_bbox[1] / scale),
                        int(best_bbox[2] / scale),
                        int(best_bbox[3] / scale),
                    )
            except Exception as exc:
                self.phone_detector_error = f"phone inference error: {exc}"

        phone_visible = (now - self._last_phone_seen_at) <= self.config.phone_hold_seconds
        return {
            "phone_visible": bool(phone_visible),
            "phone_confidence": float(self._last_phone_conf if phone_visible else 0.0),
            "phone_bbox": self._last_phone_bbox if phone_visible else None,
        }

    def _update_baseline(self, face_data: dict, phone_visible: bool, now: float) -> None:
        if not face_data["face_present"]:
            return
        if self._face_inferred:
            return
        if phone_visible:
            return

        pitch = float(face_data["head_pitch_degrees"])
        ratio = float(face_data["head_pose_score"])
        center = float(face_data["face_center_y_ratio"])
        eye_ratio = float(face_data["eye_down_ratio"])

        if self._baseline_started_at is None:
            self._baseline_started_at = now

        if self._baseline_pitch is None:
            self._baseline_pitch = pitch
            self._baseline_ratio = ratio
            self._baseline_center_y = center
            self._baseline_eye_ratio = eye_ratio
            return

        warmup_elapsed = now - self._baseline_started_at
        alpha = (
            self.config.baseline_fast_alpha
            if warmup_elapsed < self.config.baseline_warmup_seconds
            else self.config.baseline_slow_alpha
        )
        alpha = max(0.001, min(alpha, 1.0))

        self._baseline_pitch = ((1.0 - alpha) * self._baseline_pitch) + (alpha * pitch)
        self._baseline_ratio = ((1.0 - alpha) * self._baseline_ratio) + (alpha * ratio)
        self._baseline_center_y = ((1.0 - alpha) * self._baseline_center_y) + (alpha * center)
        if self._baseline_eye_ratio is None:
            self._baseline_eye_ratio = eye_ratio
        else:
            self._baseline_eye_ratio = ((1.0 - alpha) * self._baseline_eye_ratio) + (
                alpha * eye_ratio
            )

    def _is_head_down(self, face_data: dict) -> tuple[bool, str]:
        if not face_data["face_present"]:
            self._latest_pitch_delta = 0.0
            self._latest_ratio_delta = 0.0
            self._latest_center_delta = 0.0
            self._latest_eye_delta = 0.0
            return False, "no_face"

        baseline_pitch = self._baseline_pitch
        baseline_ratio = self._baseline_ratio
        baseline_center = self._baseline_center_y
        baseline_eye = self._baseline_eye_ratio

        pitch_delta = (
            face_data["head_pitch_degrees"] - baseline_pitch
            if baseline_pitch is not None
            else 0.0
        )
        ratio_delta = (
            face_data["head_pose_score"] - baseline_ratio
            if baseline_ratio is not None
            else 0.0
        )
        center_delta = (
            face_data["face_center_y_ratio"] - baseline_center
            if baseline_center is not None
            else 0.0
        )
        eye_delta = (
            face_data["eye_down_ratio"] - baseline_eye
            if baseline_eye is not None
            else 0.0
        )

        self._latest_pitch_delta = float(pitch_delta)
        self._latest_ratio_delta = float(ratio_delta)
        self._latest_center_delta = float(center_delta)
        self._latest_eye_delta = float(eye_delta)

        center_down = face_data["face_center_y_ratio"] >= self.config.look_down_center_y_threshold
        pose_down = face_data["head_pitch_degrees"] >= self.config.head_down_pitch_degrees
        ratio_down = face_data["head_pose_score"] >= self.config.head_down_nose_eye_ratio
        eye_down = face_data["eye_down_ratio"] >= self.config.eye_down_ratio_threshold
        pose_delta_down = pitch_delta >= self.config.head_down_pitch_delta
        ratio_delta_down = ratio_delta >= self.config.head_down_ratio_delta
        center_delta_down = center_delta >= self.config.center_y_delta_threshold
        eye_delta_down = eye_delta >= self.config.eye_down_ratio_delta
        head_mode = self.config.head_down_mode.strip().lower()
        baseline_ready = self._baseline_pitch is not None and self._baseline_ratio is not None

        strong_pose_delta = (
            pitch_delta >= (self.config.head_down_pitch_delta * 1.35)
            or ratio_delta >= (self.config.head_down_ratio_delta * 1.4)
        )
        moderate_pose_delta = pose_delta_down or ratio_delta_down
        eye_signal = eye_down or eye_delta_down

        if head_mode == "legacy_center":
            if center_down:
                return True, "legacy_center_abs"
            if center_delta_down:
                return True, "legacy_center_delta"
            return False, "legacy_center_not_down"

        # Robust mode inspired by the referenced projects:
        # combine pose geometry with eye-down evidence, not screen position alone.
        if head_mode in {"adaptive_pose", "hybrid", "hybrid_pose_eye"}:
            if strong_pose_delta:
                return True, "strong_pose_delta"
            if moderate_pose_delta and eye_signal:
                return True, "pose_plus_eye"
            if moderate_pose_delta and head_mode != "adaptive_pose" and center_delta_down:
                return True, "pose_plus_center_delta"
            if eye_signal and ratio_delta >= (self.config.head_down_ratio_delta * 0.6):
                return True, "eye_plus_ratio_delta"

            # During baseline warmup, allow conservative absolute checks.
            if not baseline_ready:
                if pose_down and (ratio_down or eye_down):
                    return True, "warmup_pose_abs"
                if ratio_down and eye_down:
                    return True, "warmup_ratio_eye_abs"
            return False, "pose_eye_not_down"

        # Non-pose fallback uses baseline-relative center shift first.
        if center_delta_down:
            return True, "center_delta"
        if self.config.allow_haar_center_fallback and center_down:
            return True, "center_abs"
        if not self.config.allow_haar_center_fallback:
            return False, "no_pose_delta_only"
        return False, "center_not_down"

    def _is_distraction_candidate(self, head_down: bool, phone_visible: bool) -> bool:
        if not head_down:
            return False
        if not self.config.require_phone_for_alarm:
            return True
        if self.phone_detector is None and self.config.fallback_head_only_if_no_phone_detector:
            return True
        return phone_visible

    def _analyze_frame(self, frame, now: float) -> dict:
        frame_small, scale = self._resize_for_analysis(frame)
        face_mode = "none"

        if self.face_mesh is not None:
            face_data = self._detect_face_with_mediapipe(frame_small, scale)
            if face_data["face_present"]:
                face_mode = "mediapipe_mesh"
            if not face_data["face_present"] and self.face_detection is not None:
                face_data = self._detect_face_with_mediapipe_detection(frame_small, scale)
                if face_data["face_present"]:
                    face_mode = "mediapipe_detection"
        else:
            face_data = {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "head_pitch_degrees": 0.0,
                "head_pose_score": 0.0,
                "eye_down_ratio": 0.5,
            }

        if not face_data["face_present"] and self.yunet_detector is not None:
            face_data = self._detect_face_with_yunet(frame_small, scale)
            if face_data["face_present"]:
                face_mode = "yunet"

        if not face_data["face_present"]:
            face_data = self._detect_face_with_haar(frame_small, scale)
            if face_data["face_present"]:
                face_mode = "haar_cascade"

        self._face_inferred = False
        if face_data["face_present"]:
            self._last_face_seen_at = now
            self._last_face_data = dict(face_data)
        elif (
            self._last_face_data is not None
            and (now - self._last_face_seen_at) <= self.config.face_presence_grace_seconds
        ):
            face_data = dict(self._last_face_data)
            self._face_inferred = True
            if face_mode == "none":
                face_mode = "grace_hold"

        phone_data = self._detect_phone(frame_small, scale, now)
        self._update_baseline(face_data, phone_data["phone_visible"], now)
        head_down, reason = self._is_head_down(face_data)
        if self._face_inferred and reason == "no_face":
            reason = "face_grace_hold"
        distraction_candidate = self._is_distraction_candidate(
            head_down=head_down,
            phone_visible=phone_data["phone_visible"],
        )

        return {
            **face_data,
            **phone_data,
            "face_inferred": self._face_inferred,
            "face_mode": face_mode,
            "head_down": bool(head_down),
            "head_down_reason": reason,
            "candidate_distracted": bool(distraction_candidate),
        }

    def _annotate_frame(self, frame, analysis: dict):
        output = frame.copy()

        if analysis["bbox"] is not None:
            x, y, w, h = analysis["bbox"]
            face_color = (0, 90, 255) if analysis["candidate_distracted"] else (0, 255, 0)
            cv2.rectangle(output, (x, y), (x + w, y + h), face_color, 2)

        if analysis["phone_bbox"] is not None:
            px, py, pw, ph = analysis["phone_bbox"]
            cv2.rectangle(output, (px, py), (px + pw, py + ph), (255, 60, 0), 2)
            cv2.putText(
                output,
                f"Phone {analysis['phone_confidence']:.2f}",
                (px, max(20, py - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 60, 0),
                2,
            )

        with self.lock:
            status_text = f"State: {self.attention_state}"
            alarm_text = "Alarm: ON" if self.alarm_active else "Alarm: OFF"
            mode_text = f"Paused: {self.paused}  Muted: {self.muted}"
            source_text = f"{self.camera_source} | {self.face_detector_mode}"
            head_text = (
                f"Pitch: {self.head_pitch_degrees:.1f} (d {self._latest_pitch_delta:.1f})  "
                f"PoseScore: {self.head_pose_score:.2f} (d {self._latest_ratio_delta:.2f})  "
                f"EyeDown: {self.eye_down_ratio:.2f} (d {self._latest_eye_delta:.2f})"
            )
            phone_text = (
                f"HeadDown: {self.head_down} ({self._head_down_reason})  "
                f"Phone: {self.phone_detected} ({self.phone_confidence:.2f})  "
                f"DFrames: {self._distracted_true_frames}/{self._distracted_false_frames}"
            )
            gate_text = (
                f"RequirePhone: {self.config.require_phone_for_alarm}  "
                f"CenterDelta: {self._latest_center_delta:.2f}  FaceInferred: {self.face_inferred}"
            )

        cv2.putText(
            output,
            status_text,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            output,
            alarm_text,
            (20, 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 180, 255) if "ON" in alarm_text else (90, 220, 90),
            2,
        )
        cv2.putText(
            output,
            mode_text,
            (20, 86),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (200, 200, 200),
            2,
        )
        cv2.putText(
            output,
            source_text,
            (20, 114),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (200, 200, 200),
            2,
        )
        cv2.putText(
            output,
            head_text,
            (20, 142),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (200, 200, 200),
            2,
        )
        cv2.putText(
            output,
            phone_text,
            (20, 170),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (200, 200, 200),
            2,
        )
        cv2.putText(
            output,
            gate_text,
            (20, 198),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (200, 200, 200),
            2,
        )
        return output

    def _encode_jpeg(self, frame) -> str:
        ok, encoded = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.config.jpeg_quality],
        )
        if not ok:
            return ""
        return base64.b64encode(encoded).decode("ascii")

    def _update_state_from_analysis(self, analysis: dict, frame_b64: str, now: float) -> None:
        with self.lock:
            self.face_present = analysis["face_present"]
            if analysis["face_mode"] != "none":
                self.face_detector_mode = analysis["face_mode"]
            self.face_center_y_ratio = analysis["face_center_y_ratio"]
            self.head_pitch_degrees = analysis["head_pitch_degrees"]
            self.head_pose_score = analysis["head_pose_score"]
            self.eye_down_ratio = analysis["eye_down_ratio"]
            self.head_down = analysis["head_down"]
            self._head_down_reason = analysis["head_down_reason"]
            self.face_inferred = analysis["face_inferred"]
            self.phone_detected = analysis["phone_visible"]
            self.phone_confidence = analysis["phone_confidence"]
            self.frame_b64 = frame_b64
            self.frame_timestamp = now
            self.frame_id += 1

            if self.paused:
                self.attention_state = "paused"
                self._look_down_since = None
                self._focused_since = None
                self.distraction_seconds = 0.0
                self.alarm_active = False
                self._distracted_true_frames = 0
                self._distracted_false_frames = 0
            elif not self.face_present:
                self.attention_state = "no_face"
                self._look_down_since = None
                self._focused_since = None
                self.distraction_seconds = 0.0
                self.alarm_active = False
                self._distracted_true_frames = 0
                self._distracted_false_frames = 0
            else:
                candidate = bool(analysis["candidate_distracted"])
                if candidate:
                    self._distracted_true_frames += 1
                    self._distracted_false_frames = 0
                    if self._look_down_since is None:
                        self._look_down_since = now
                    self._focused_since = None
                    self.distraction_seconds = now - self._look_down_since
                else:
                    self._distracted_false_frames += 1
                    self._distracted_true_frames = 0

                distracted_confirmed = (
                    self._distracted_true_frames >= max(1, self.config.distracted_on_frames)
                )
                recovered_confirmed = (
                    self._distracted_false_frames >= max(1, self.config.distracted_off_frames)
                )

                if distracted_confirmed:
                    self.attention_state = "distracted"
                    if (
                        not self.muted
                        and self.distraction_seconds >= self.config.look_down_seconds
                    ):
                        self.alarm_active = True
                elif not recovered_confirmed and self.attention_state == "distracted":
                    # Hysteresis to avoid alarm flicker during brief detector misses.
                    self.distraction_seconds = (
                        0.0
                        if self._look_down_since is None
                        else (now - self._look_down_since)
                    )
                else:
                    if not candidate:
                        self._look_down_since = None
                        self.distraction_seconds = 0.0

                    if self.head_down:
                        self.attention_state = "looking_down"
                    elif self.phone_detected:
                        self.attention_state = "phone_visible"
                    else:
                        self.attention_state = "focused"

                    if self._focused_since is None:
                        self._focused_since = now
                    if (now - self._focused_since) >= self.config.recovery_seconds:
                        self.alarm_active = False

            if self.muted:
                self.alarm_active = False

            attention_changed = self.attention_state != self._last_attention_state
            alarm_changed = self.alarm_active != self._last_alarm_state
            latest_attention_state = self.attention_state
            latest_alarm_state = self.alarm_active
            latest_distraction = self.distraction_seconds
            latest_head_pitch = self.head_pitch_degrees
            latest_phone_detected = self.phone_detected
            latest_head_down = self.head_down
            latest_head_reason = self._head_down_reason
            latest_pitch_delta = self._latest_pitch_delta
            latest_ratio_delta = self._latest_ratio_delta
            latest_center_delta = self._latest_center_delta
            latest_eye_delta = self._latest_eye_delta
            latest_face_inferred = self.face_inferred
            latest_eye_ratio = self.eye_down_ratio

            if attention_changed:
                self._last_attention_state = self.attention_state
            if alarm_changed:
                self._last_alarm_state = self.alarm_active

        if attention_changed:
            self.log_event(
                "attention_state_changed",
                {
                    "attention_state": latest_attention_state,
                    "distraction_seconds": round(latest_distraction, 2),
                    "head_pitch_degrees": round(latest_head_pitch, 2),
                    "head_down_reason": latest_head_reason,
                    "head_pitch_delta": round(latest_pitch_delta, 2),
                    "head_ratio_delta": round(latest_ratio_delta, 3),
                    "head_center_delta": round(latest_center_delta, 3),
                    "eye_down_ratio": round(latest_eye_ratio, 3),
                    "head_eye_delta": round(latest_eye_delta, 3),
                    "head_down": latest_head_down,
                    "face_inferred": latest_face_inferred,
                    "phone_detected": latest_phone_detected,
                },
            )
        if alarm_changed:
            self.log_event("alarm_changed", {"alarm_active": latest_alarm_state})


runtime = StudyAgentRuntime()


@asynccontextmanager
async def lifespan(_: FastAPI):
    runtime.start()
    try:
        yield
    finally:
        runtime.stop()


app = FastAPI(title="StudyAgent Backend", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
    state = runtime.get_state_snapshot()
    return {
        "ok": state["camera_source"] != "failed",
        "state": state,
        "server_time": time.time(),
    }


@app.get("/state")
async def state() -> dict:
    return runtime.get_state_snapshot()


@app.post("/control")
async def control(payload: ControlRequest) -> dict:
    return runtime.apply_control(payload.action)


@app.websocket("/ws")
async def stream_frames(websocket: WebSocket):
    await websocket.accept()
    runtime.increment_clients()
    try:
        while True:
            packet = runtime.get_stream_packet()
            await websocket.send_json(packet)
            await asyncio.sleep(1.0 / max(runtime.config.stream_fps, 1.0))
    except WebSocketDisconnect:
        pass
    finally:
        runtime.decrement_clients()


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("STUDY_AGENT_HOST", "0.0.0.0")
    port = env_int("STUDY_AGENT_PORT", 8080)
    uvicorn.run("cameraServer:app", host=host, port=port, reload=False)
