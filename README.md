# StudyAgent

StudyAgent is a real-time focus monitoring system with a Raspberry Pi camera backend and a Next.js web frontend.
It analyzes live frames, estimates attention state, and triggers a browser alarm for sustained distraction.

## Project Structure

- `backend/`: FastAPI + OpenCV/MediaPipe/YOLO runtime (`cameraServer.py`)
- `web/`: Next.js frontend dashboard and controls
- `Notes/`: course notes and report artifacts
- `attention_data.csv`: collected data artifact used for analysis

## Core Pipeline

1. Sensor input: Raspberry Pi Camera Module via Picamera2
2. Data acquisition: continuous frame capture loop
3. Processing: face + phone detection, feature extraction, temporal attention logic
4. Output: annotated frame + state stream over WebSocket, alarm + UI status in browser

## Requirements

- Python 3.10+ (backend)
- Node.js 20+ and npm (frontend)
- Raspberry Pi camera stack for live camera mode (`picamera2`)
- OS/OpenCV dependencies required by `opencv-python`, `mediapipe`, and `ultralytics`

## Setup

### 1. Clone and enter project

```bash
git clone <your-repo-url>
cd StudyAgent
```

### 2. Backend setup

```bash
cd backend
python -m pip install -r requirements.txt
```

### 3. Frontend setup

```bash
cd ../web
npm install
```

## Run the System

Run backend and frontend in separate terminals.

### Terminal A: Backend

```bash
ssh [redacted]@studyagent.local
input password: [redacted]
cd Studyagent/backend
python cameraServer.py
```

Backend defaults:
- Host: `0.0.0.0`
- Port: `8080`

### Terminal B: Frontend

```bash
cd web
npm run dev -- --hostname 0.0.0.0
```

Frontend default URL:
- `http://localhost:3000`

## Frontend/Backend Connection

By default, the frontend connects to the same host on port `8080`.

Optional overrides:
- `NEXT_PUBLIC_BACKEND_HTTP_URL` (example: `http://192.168.1.10:8080`)
- `NEXT_PUBLIC_CAMERA_WS_URL` (example: `ws://192.168.1.10:8080/ws`)

Example:

```bash
ssh [redacted]@studyagent.local
input password: [redacted]
cd StudyAgent/web
NEXT_PUBLIC_BACKEND_HTTP_URL=http://<pi-ip>:8080 NEXT_PUBLIC_CAMERA_WS_URL=ws://<pi-ip>:8080/ws npm run dev -- --hostname 0.0.0.0
```

## API Endpoints

Backend endpoints:
- `GET /health`
- `GET /state`
- `POST /control`
- `WS /ws` (streams frame packets with runtime state)

Control actions (`POST /control` JSON body):
- `{ "action": "pause" }`
- `{ "action": "resume" }`
- `{ "action": "mute" }`
- `{ "action": "unmute" }`
- `{ "action": "toggle_pause" }`
- `{ "action": "toggle_mute" }`
- `{ "action": "recalibrate" }`

## Logs and Output Data

- Runtime events: `backend/logs/events.jsonl`
- Additional data artifact: `attention_data.csv`

## Configuration

The backend is heavily configurable through environment variables (FPS, thresholds, model toggles, detector settings).
See `backend/README.md` for the full list.

## Troubleshooting

- If backend fails on camera initialization, verify Picamera2 and camera permissions on the Raspberry Pi.
- If frontend shows disconnected status, check that backend is reachable on port `8080`.
- If alarm audio is silent, click **Enable Audio** in the web UI (browser autoplay restrictions).
