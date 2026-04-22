# StudyAgent Backend

## What it does
- Captures camera frames (Picamera2 preferred, OpenCV fallback).
- Tracks one face with MediaPipe Face Mesh when available (Haar cascade fallback).
- Estimates head pose (pitch + landmark ratio) and eye-down ratio for head-down gating.
- Detects phones with pretrained YOLO (class `cell phone`) when available.
- Uses conservative timing to avoid false alarms.
- Streams JPEG frames + runtime state over WebSocket (`/ws`).
- Exposes HTTP endpoints for health and control.
- Writes event logs to `backend/logs/events.jsonl`.

## API
- `GET /health`
- `GET /state`
- `POST /control` with JSON body:
  - `{ "action": "pause" }`
  - `{ "action": "resume" }`
  - `{ "action": "mute" }`
  - `{ "action": "unmute" }`
  - `{ "action": "toggle_pause" }`
  - `{ "action": "toggle_mute" }`
  - `{ "action": "recalibrate" }`
- `WS /ws` sends JSON packets:
  - `{ "type": "frame", "jpeg": "<base64>", "state": { ... } }`

## Run
```bash
cd ~/StudyAgent/backend
python3 -m pip install -r requirements.txt
python3 cameraServer.py
```

## Useful environment variables
- `STUDY_AGENT_HOST` (default `0.0.0.0`)
- `STUDY_AGENT_PORT` (default `8080`)
- `STUDY_AGENT_STREAM_FPS` (default `7`)
- `STUDY_AGENT_CAMERA_FPS` (default `9`)
- `STUDY_AGENT_CAMERA_WIDTH` (default `960`)
- `STUDY_AGENT_CAMERA_HEIGHT` (default `540`)
- `STUDY_AGENT_ANALYSIS_WIDTH` (default `720`)
- `STUDY_AGENT_FACE_PRESENCE_GRACE_SECONDS` (default `1.6`)
- `STUDY_AGENT_LOOK_DOWN_CENTER_Y` (default `0.66`)
- `STUDY_AGENT_LOOK_DOWN_SECONDS` (default `1.8`)
- `STUDY_AGENT_RECOVERY_SECONDS` (default `0.8`)
- `STUDY_AGENT_JPEG_QUALITY` (default `75`)
- `STUDY_AGENT_CAMERA_INDEX` (default `0`)
- `STUDY_AGENT_HEAD_DOWN_PITCH` (default `12.0`)
- `STUDY_AGENT_HEAD_DOWN_RATIO` (default `0.40`)
- `STUDY_AGENT_PITCH_INVERT` (default `false`)
- `STUDY_AGENT_HEAD_DOWN_PITCH_DELTA` (default `5.0`)
- `STUDY_AGENT_HEAD_DOWN_RATIO_DELTA` (default `0.05`)
- `STUDY_AGENT_CENTER_Y_DELTA` (default `0.18`)
- `STUDY_AGENT_ALLOW_HAAR_CENTER_FALLBACK` (default `false`)
- `STUDY_AGENT_HEAD_DOWN_MODE` (default `hybrid_pose_eye`; options: `adaptive_pose`, `hybrid`, `hybrid_pose_eye`, `legacy_center`)
- `STUDY_AGENT_EYE_DOWN_RATIO` (default `0.64`)
- `STUDY_AGENT_EYE_DOWN_DELTA` (default `0.10`)
- `STUDY_AGENT_BASELINE_WARMUP_SECONDS` (default `3.0`)
- `STUDY_AGENT_BASELINE_FAST_ALPHA` (default `0.20`)
- `STUDY_AGENT_BASELINE_SLOW_ALPHA` (default `0.035`)
- `STUDY_AGENT_MESH_MIN_DET_CONF` (default `0.35`)
- `STUDY_AGENT_MESH_MIN_TRACK_CONF` (default `0.35`)
- `STUDY_AGENT_MESH_REFINE_LANDMARKS` (default `true`)
- `STUDY_AGENT_FACE_DET_MODEL` (default `0`)
- `STUDY_AGENT_FACE_DET_MIN_CONF` (default `0.35`)
- `STUDY_AGENT_REQUIRE_PHONE` (default `true`)
- `STUDY_AGENT_HEAD_ONLY_IF_NO_PHONE` (default `true`)
- `STUDY_AGENT_PHONE_DETECTION` (default `true`)
- `STUDY_AGENT_PHONE_MODEL` (default `yolov8n.pt`)
- `STUDY_AGENT_PHONE_CONF` (default `0.20`)
- `STUDY_AGENT_PHONE_EVERY_N` (default `2`)
- `STUDY_AGENT_PHONE_HOLD_SECONDS` (default `1.8`)
- `STUDY_AGENT_PHONE_IMGSZ` (default `416`)
- `STUDY_AGENT_DISTRACTED_ON_FRAMES` (default `2`)
- `STUDY_AGENT_DISTRACTED_OFF_FRAMES` (default `3`)
- `STUDY_AGENT_YUNET_ENABLED` (default `true`)
- `STUDY_AGENT_YUNET_MODEL_PATH` (default `backend/models/face_detection_yunet_2023mar.onnx`)
- `STUDY_AGENT_YUNET_MODEL_URL` (default OpenCV Zoo YuNet model URL)
- `STUDY_AGENT_YUNET_SCORE_THRESHOLD` (default `0.7`)
- `STUDY_AGENT_YUNET_NMS_THRESHOLD` (default `0.3`)
- `STUDY_AGENT_YUNET_TOP_K` (default `500`)

## Quick mode switches
```bash
# old behavior: mostly based on face position in frame
export STUDY_AGENT_HEAD_DOWN_MODE=legacy_center

# easier alarm testing (no phone required)
export STUDY_AGENT_REQUIRE_PHONE=0

# easier face tracking in hard lighting / head tilt
export STUDY_AGENT_MESH_MIN_DET_CONF=0.25
export STUDY_AGENT_MESH_MIN_TRACK_CONF=0.25

# trigger distracted/alarm faster for testing
export STUDY_AGENT_LOOK_DOWN_SECONDS=1.0
export STUDY_AGENT_DISTRACTED_ON_FRAMES=1
```
