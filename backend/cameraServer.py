import asyncio
import base64
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import cv2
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
    stream_fps: float = env_float("STUDY_AGENT_STREAM_FPS", 6.0)
    camera_loop_fps: float = env_float("STUDY_AGENT_CAMERA_FPS", 8.0)
    look_down_center_y_threshold: float = env_float(
        "STUDY_AGENT_LOOK_DOWN_CENTER_Y", 0.68
    )
    look_down_seconds: float = env_float("STUDY_AGENT_LOOK_DOWN_SECONDS", 3.0)
    recovery_seconds: float = env_float("STUDY_AGENT_RECOVERY_SECONDS", 1.3)
    jpeg_quality: int = env_int("STUDY_AGENT_JPEG_QUALITY", 78)
    camera_index: int = env_int("STUDY_AGENT_CAMERA_INDEX", 0)


class ControlRequest(BaseModel):
    action: Literal["pause", "resume", "mute", "unmute", "toggle_pause", "toggle_mute"]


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

        self.frame_b64 = ""
        self.frame_id = 0
        self.frame_timestamp = 0.0

        self.paused = False
        self.muted = False
        self.alarm_active = False
        self.attention_state = "booting"
        self.face_present = False
        self.face_center_y_ratio = 0.0
        self.distraction_seconds = 0.0
        self.connected_clients = 0

        self._look_down_since: float | None = None
        self._focused_since: float | None = None
        self._last_attention_state = "booting"
        self._last_alarm_state = False

        backend_dir = Path(__file__).resolve().parent
        self.log_path = backend_dir / "logs" / "events.jsonl"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_event(
            "session_boot",
            {
                "config": {
                    "stream_fps": self.config.stream_fps,
                    "camera_loop_fps": self.config.camera_loop_fps,
                    "look_down_center_y_threshold": self.config.look_down_center_y_threshold,
                    "look_down_seconds": self.config.look_down_seconds,
                    "recovery_seconds": self.config.recovery_seconds,
                }
            },
        )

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

            # Manual controls should silence the alarm immediately.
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
            analysis = self._analyze_frame(frame)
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
                config = self.picam2.create_video_configuration(main={"size": (1280, 720)})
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

    def _read_frame(self):
        if self.picam2 is not None:
            frame_rgb = self.picam2.capture_array()
            return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        if self.cv_camera is not None:
            ok, frame = self.cv_camera.read()
            if ok:
                return frame

        return None

    def _analyze_frame(self, frame) -> dict:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7,
            minSize=(90, 90),
        )

        if len(faces) == 0:
            return {
                "face_present": False,
                "bbox": None,
                "face_center_y_ratio": 0.0,
                "candidate_looking_down": False,
            }

        x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
        center_y_ratio = (y + (h / 2.0)) / float(frame.shape[0])
        looking_down = center_y_ratio >= self.config.look_down_center_y_threshold
        return {
            "face_present": True,
            "bbox": (int(x), int(y), int(w), int(h)),
            "face_center_y_ratio": float(center_y_ratio),
            "candidate_looking_down": bool(looking_down),
        }

    def _annotate_frame(self, frame, analysis: dict):
        output = frame.copy()
        if analysis["bbox"] is not None:
            x, y, w, h = analysis["bbox"]
            color = (255, 200, 0) if analysis["candidate_looking_down"] else (0, 255, 0)
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)

        with self.lock:
            status_text = f"State: {self.attention_state}"
            alarm_text = "Alarm: ON" if self.alarm_active else "Alarm: OFF"
            mode_text = f"Paused: {self.paused}  Muted: {self.muted}"
            source_text = self.camera_source

        cv2.putText(
            output,
            status_text,
            (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            output,
            alarm_text,
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 180, 255) if "ON" in alarm_text else (90, 220, 90),
            2,
        )
        cv2.putText(
            output,
            mode_text,
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (200, 200, 200),
            2,
        )
        cv2.putText(
            output,
            source_text,
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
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
            self.face_center_y_ratio = analysis["face_center_y_ratio"]
            self.frame_b64 = frame_b64
            self.frame_timestamp = now
            self.frame_id += 1

            candidate_looking_down = analysis["candidate_looking_down"]
            if self.paused:
                self.attention_state = "paused"
                self._look_down_since = None
                self._focused_since = None
                self.distraction_seconds = 0.0
                self.alarm_active = False
            elif not self.face_present:
                self.attention_state = "no_face"
                self._look_down_since = None
                self._focused_since = None
                self.distraction_seconds = 0.0
                self.alarm_active = False
            elif candidate_looking_down:
                if self._look_down_since is None:
                    self._look_down_since = now
                self._focused_since = None
                self.distraction_seconds = now - self._look_down_since
                self.attention_state = "looking_down"

                if (
                    not self.muted
                    and self.distraction_seconds >= self.config.look_down_seconds
                ):
                    self.alarm_active = True
            else:
                self._look_down_since = None
                self.distraction_seconds = 0.0
                self.attention_state = "focused"
                if self._focused_since is None:
                    self._focused_since = now
                focused_seconds = now - self._focused_since
                if focused_seconds >= self.config.recovery_seconds:
                    self.alarm_active = False

            if self.muted:
                self.alarm_active = False

            attention_changed = self.attention_state != self._last_attention_state
            alarm_changed = self.alarm_active != self._last_alarm_state
            latest_attention_state = self.attention_state
            latest_alarm_state = self.alarm_active
            latest_distraction = self.distraction_seconds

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
