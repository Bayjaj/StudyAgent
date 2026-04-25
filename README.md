# Study Agent

A real-time focus monitor that uses your webcam to detect when you stop paying attention and sounds an alarm to get you back on track.

It tracks your face, head position, and eye gaze direction. If you look away — down at your phone, to the side, or let your eyes wander — it fires an alarm until you dismiss it.

## How it works

- Detects your face and eyes using **MediaPipe Face Mesh** (falls back to OpenCV if unavailable)
- Tracks gaze direction by measuring iris position within the eye socket
- Flags distraction if you look down, left, or right with your head or eyes
- Requires two consecutive bad frames before the alarm fires to avoid false positives
- Looking up is intentionally ignored — that's just thinking

## Requirements

- Python 3.10+
- A webcam
- A browser (Chrome recommended)

## Setup

```bash
# Clone the repo
git clone https://github.com/bayjaj/StudyAgent.git
cd StudyAgent

# Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Running

```bash
uvicorn app:app --reload --port 8000
```

Then open [http://localhost:8000](http://localhost:8000) in your browser and allow camera access.

## Project structure

```
StudyAgent/
├── app.py              # FastAPI server and API routes
├── detector.py         # Face and gaze detection logic
├── session_logger.py   # Logs each frame result to CSV
├── config.json         # Camera and detection settings
├── requirements.txt
├── static/
│   ├── app.js          # Frontend polling loop and canvas overlay
│   ├── style.css
│   └── sirens.mp3
└── templates/
    └── index.html
```

## Configuration

`POLL_MS` and `BAD_THRESHOLD` at the top of `static/app.js` control how often frames are checked and how many consecutive bad frames trigger the alarm.
