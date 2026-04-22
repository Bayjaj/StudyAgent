# StudyAgent Backend (MVP)

## What it does
- Captures camera frames (Picamera2 preferred, OpenCV fallback).
- Tracks one face and estimates "looking down" using face position in frame.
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
- `STUDY_AGENT_STREAM_FPS` (default `6`)
- `STUDY_AGENT_CAMERA_FPS` (default `8`)
- `STUDY_AGENT_LOOK_DOWN_CENTER_Y` (default `0.68`)
- `STUDY_AGENT_LOOK_DOWN_SECONDS` (default `3.0`)
- `STUDY_AGENT_RECOVERY_SECONDS` (default `1.3`)
- `STUDY_AGENT_JPEG_QUALITY` (default `78`)
- `STUDY_AGENT_CAMERA_INDEX` (default `0`)
