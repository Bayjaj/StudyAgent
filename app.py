"""
Study Agent — FastAPI web server.

Run with:
    uvicorn app:app --reload --port 8000
Then open http://localhost:8000
"""

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from detector import StudyDetector
from session_logger import SessionLogger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).parent

detector = StudyDetector()
session_logger = SessionLogger(BASE_DIR / "session_log.csv")

_state = {
    "paused": False,
    "camera_source": "internal",  # "internal" | "rpi" (rpi stubbed)
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Study Agent starting")
    yield
    logger.info("Study Agent shutting down")


app = FastAPI(title="Study Agent", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/detect")
async def detect(request: Request):
    body = await request.json()
    b64_image: str = body.get("image", "")

    if _state["paused"] or not b64_image:
        return JSONResponse({"is_distracted": False, "confidence": 0.0})

    try:
        frame = StudyDetector.frame_from_base64(b64_image)
        is_distracted, confidence, scores, draw_data = detector.detect(frame)
        session_logger.log(is_distracted, confidence, scores, "mediapipe")
        return JSONResponse({
            "is_distracted": is_distracted,
            "confidence": round(confidence, 3),
            "draw_data": draw_data,
        })
    except Exception as exc:
        logger.error("Detection failed: %s", exc, exc_info=True)
        return JSONResponse({"is_distracted": False, "confidence": 0.0, "error": str(exc)})


@app.post("/api/pause")
async def toggle_pause():
    _state["paused"] = not _state["paused"]
    logger.info("Detection %s", "paused" if _state["paused"] else "resumed")
    return JSONResponse({"paused": _state["paused"]})
