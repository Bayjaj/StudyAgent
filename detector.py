"""Face, head, and gaze detection for Study Agent."""

import base64
import io
import logging

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# MediaPipe Face Mesh landmark indices
_FOREHEAD      = 10
_CHIN          = 152
_FACE_LEFT     = 234
_FACE_RIGHT    = 454
_LEFT_EYE_TOP  = 159
_LEFT_EYE_BOT  = 145
_LEFT_EYE_OUT  = 33
_LEFT_EYE_IN   = 133
_RIGHT_EYE_TOP = 386
_RIGHT_EYE_BOT = 374
_RIGHT_EYE_OUT = 263
_RIGHT_EYE_IN  = 362
_LEFT_IRIS     = list(range(468, 473))
_RIGHT_IRIS    = list(range(473, 478))


class StudyDetector:
    def __init__(self):
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        logger.info("StudyDetector ready")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame_bgr: np.ndarray) -> tuple:
        return self._detect_mediapipe(frame_bgr)

    # ------------------------------------------------------------------
    # MediaPipe backend
    # ------------------------------------------------------------------

    def _detect_mediapipe(self, frame_bgr: np.ndarray) -> tuple:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._face_mesh.process(frame_rgb)

        empty = {"fw": w, "fh": h, "distracted": False, "boxes": []}
        if not results.multi_face_landmarks:
            return False, 0.0, {"face_pos": 0, "aspect": 0, "eye_pos": 0}, empty

        lm = results.multi_face_landmarks[0].landmark

        # Face bounding box in pixels
        fx1 = int(lm[_FACE_LEFT].x  * w)
        fx2 = int(lm[_FACE_RIGHT].x * w)
        fy1 = int(lm[_FOREHEAD].y   * h)
        fy2 = int(lm[_CHIN].y       * h)
        face_h = max(fy2 - fy1, 1)
        face_w = max(fx2 - fx1, 1)
        face_center_y = (fy1 + fy2) / 2

        detection_score = 0

        # --- Signal 1: face centre low in frame ---
        face_pos_ratio = face_center_y / h
        face_pos_score = 0
        if face_pos_ratio > 0.58:
            face_pos_score = 2
        elif face_pos_ratio > 0.52:
            face_pos_score = 1
        detection_score += face_pos_score

        # --- Signal 2: face aspect ratio (wider than tall = head tilted down) ---
        aspect_score = 0
        if face_h / face_w < 1.1:
            aspect_score = 1
        detection_score += aspect_score

        # --- Signal 3: iris/eye position (replaces "eye count" from OpenCV version) ---
        eye_pos_score = 0
        left_iris_cx = left_iris_cy = right_iris_cx = right_iris_cy = None
        try:
            # Iris centre Y positions (normalised)
            left_iris_y  = sum(lm[i].y for i in _LEFT_IRIS)  / len(_LEFT_IRIS)
            right_iris_y = sum(lm[i].y for i in _RIGHT_IRIS) / len(_RIGHT_IRIS)
            left_iris_cx  = int(sum(lm[i].x for i in _LEFT_IRIS)  / len(_LEFT_IRIS)  * w)
            left_iris_cy  = int(left_iris_y * h)
            right_iris_cx = int(sum(lm[i].x for i in _RIGHT_IRIS) / len(_RIGHT_IRIS) * w)
            right_iris_cy = int(right_iris_y * h)

            # Eye position within face region — matches the "eye_position_in_face" check
            avg_iris_y_px = ((left_iris_cy + right_iris_cy) / 2)
            eye_position_in_face = (avg_iris_y_px - fy1) / face_h

            if eye_position_in_face > 0.55:
                eye_pos_score = 2
            elif eye_position_in_face > 0.50:
                eye_pos_score = 1
        except (IndexError, ZeroDivisionError):
            eye_pos_score = 1   # can't read iris → same +1 as "< 2 eyes found"
        detection_score += eye_pos_score

        # --- Signal 4 (new): Gaze direction within eye sockets ---
        # Iris center relative to eye socket center tells us where the eyes are
        # pointing independent of head rotation.
        gaze_score = 0
        gaze_x = gaze_y = 0.0  # normalised: neg=left, pos=right/down
        if left_iris_cx is not None and right_iris_cx is not None:
            # Eye socket centers and half-widths in pixels
            l_eye_cx = (lm[_LEFT_EYE_OUT].x  + lm[_LEFT_EYE_IN].x)  / 2 * w
            l_eye_cy = (lm[_LEFT_EYE_TOP].y  + lm[_LEFT_EYE_BOT].y) / 2 * h
            l_half_w = abs(lm[_LEFT_EYE_IN].x - lm[_LEFT_EYE_OUT].x) / 2 * w
            l_half_h = abs(lm[_LEFT_EYE_BOT].y - lm[_LEFT_EYE_TOP].y) / 2 * h

            r_eye_cx = (lm[_RIGHT_EYE_IN].x  + lm[_RIGHT_EYE_OUT].x) / 2 * w
            r_eye_cy = (lm[_RIGHT_EYE_TOP].y  + lm[_RIGHT_EYE_BOT].y) / 2 * h
            r_half_w = abs(lm[_RIGHT_EYE_OUT].x - lm[_RIGHT_EYE_IN].x) / 2 * w
            r_half_h = abs(lm[_RIGHT_EYE_BOT].y - lm[_RIGHT_EYE_TOP].y) / 2 * h

            if l_half_w > 0 and r_half_w > 0 and l_half_h > 0 and r_half_h > 0:
                l_gaze_x = (left_iris_cx  - l_eye_cx) / l_half_w
                l_gaze_y = (left_iris_cy  - l_eye_cy) / l_half_h
                r_gaze_x = (right_iris_cx - r_eye_cx) / r_half_w
                r_gaze_y = (right_iris_cy - r_eye_cy) / r_half_h
                gaze_x = (l_gaze_x + r_gaze_x) / 2
                gaze_y = (l_gaze_y + r_gaze_y) / 2

                # gaze_y only fires for positive (down) — looking up is thinking, not distraction
                if abs(gaze_x) > 0.28 or gaze_y > 0.18:
                    gaze_score = 3   # instant trigger
                elif abs(gaze_x) > 0.18 or gaze_y > 0.12:
                    gaze_score = 2
                elif abs(gaze_x) > 0.11 or gaze_y > 0.08:
                    gaze_score = 1

        is_distracted_gaze = gaze_score >= 3

        # --- Signal 5 (old 4): Iris X position within face box (primary lateral signal) ---
        # When looking at the camera, irises are always inside the face box.
        # Any iris at the extreme edge or outside = strong distraction signal.
        lateral_score = 0
        iris_x_score = 0
        left_x_in_face = right_x_in_face = 0.5  # neutral default
        if left_iris_cx is not None and right_iris_cx is not None:
            left_x_in_face  = (left_iris_cx  - fx1) / face_w
            right_x_in_face = (right_iris_cx - fx1) / face_w
            worst = min(left_x_in_face, right_x_in_face) if left_x_in_face < 0.5 else max(left_x_in_face, right_x_in_face)
            # Outside the face box entirely
            if left_x_in_face < 0.0 or right_x_in_face > 1.0 or left_x_in_face > 1.0 or right_x_in_face < 0.0:
                iris_x_score = 3   # instant trigger on its own
            elif left_x_in_face < 0.05 or right_x_in_face > 0.95:
                iris_x_score = 2
            elif left_x_in_face < 0.12 or right_x_in_face > 0.88:
                iris_x_score = 1
        lateral_score += iris_x_score

        # --- Signal 5: Eye Y asymmetry (supporting signal) ---
        eye_y_diff_score = 0
        eye_y_diff_ratio = 0.0
        if left_iris_cy is not None and right_iris_cy is not None:
            eye_y_diff_ratio = abs(left_iris_cy - right_iris_cy) / face_h
            if eye_y_diff_ratio > 0.12:
                eye_y_diff_score = 2
            elif eye_y_diff_ratio > 0.07:
                eye_y_diff_score = 1
        lateral_score += eye_y_diff_score

        # --- Signal 6: Face centre X far from frame centre (supporting signal) ---
        face_center_x = (fx1 + fx2) / 2
        face_x_ratio = abs(face_center_x / w - 0.5)
        face_x_score = 0
        if face_x_ratio > 0.30:
            face_x_score = 2
        elif face_x_ratio > 0.20:
            face_x_score = 1
        lateral_score += face_x_score

        is_distracted_down    = detection_score >= 3
        is_distracted_lateral = lateral_score >= 3
        is_distracted = is_distracted_down or is_distracted_lateral or is_distracted_gaze
        confidence = min(max(detection_score, lateral_score, gaze_score) / 5.0, 1.0)

        logger.info(
            "DETECTION [MEDIAPIPE]: down=%d lateral=%d gaze=%d "
            "gaze_x=%.2f gaze_y=%.2f iris_x_l=%.2f iris_x_r=%.2f result=%s",
            detection_score, lateral_score, gaze_score,
            gaze_x, gaze_y, left_x_in_face, right_x_in_face,
            is_distracted,
        )

        # Build draw data (coordinates only — no image drawn, keeps canvas transparent)
        pad = 4
        boxes = [
            {"t": "face", "x1": fx1, "y1": fy1, "x2": fx2, "y2": fy2},
            {
                "t": "eye",
                "x1": int(lm[_LEFT_EYE_OUT].x * w) - pad,
                "y1": int(lm[_LEFT_EYE_TOP].y * h) - pad,
                "x2": int(lm[_LEFT_EYE_IN].x  * w) + pad,
                "y2": int(lm[_LEFT_EYE_BOT].y * h) + pad,
            },
            {
                "t": "eye",
                "x1": int(lm[_RIGHT_EYE_IN].x  * w) - pad,
                "y1": int(lm[_RIGHT_EYE_TOP].y * h) - pad,
                "x2": int(lm[_RIGHT_EYE_OUT].x * w) + pad,
                "y2": int(lm[_RIGHT_EYE_BOT].y * h) + pad,
            },
        ]
        if left_iris_cx is not None:
            r = max(abs(fx2 - fx1) // 12, 4)
            boxes.append({"t": "iris", "cx": left_iris_cx,  "cy": left_iris_cy,  "r": r})
            boxes.append({"t": "iris", "cx": right_iris_cx, "cy": right_iris_cy, "r": r})

        # Top-center of each eye box — used by JS to anchor the per-eye gaze arrows
        left_eye_anchor  = {"x": int((lm[_LEFT_EYE_OUT].x  + lm[_LEFT_EYE_IN].x)  / 2 * w),
                            "y": int(lm[_LEFT_EYE_TOP].y  * h)}
        right_eye_anchor = {"x": int((lm[_RIGHT_EYE_IN].x  + lm[_RIGHT_EYE_OUT].x) / 2 * w),
                            "y": int(lm[_RIGHT_EYE_TOP].y * h)}
        draw_data = {
            "fw": w, "fh": h, "distracted": is_distracted, "boxes": boxes,
            "gaze": {"x": round(gaze_x, 3), "y": round(gaze_y, 3),
                     "left_anchor": left_eye_anchor, "right_anchor": right_eye_anchor},
        }
        scores = {
            "face_pos": face_pos_score, "aspect": aspect_score, "eye_pos": eye_pos_score,
            "gaze": gaze_score, "iris_x": iris_x_score,
            "eye_y_diff": eye_y_diff_score, "face_x": face_x_score,
        }
        return is_distracted, confidence, scores, draw_data

    # ------------------------------------------------------------------
    # Frame decode helper
    # ------------------------------------------------------------------

    @staticmethod
    def frame_from_base64(b64_str: str) -> np.ndarray:
        if "," in b64_str:
            b64_str = b64_str.split(",", 1)[1]
        img_bytes = base64.b64decode(b64_str)
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
