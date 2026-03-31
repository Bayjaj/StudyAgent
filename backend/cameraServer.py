import asyncio
import websockets
import cv2
import base64
from picamera2 import Picamera2

face_cascade = cv2.CascadeClassifier(
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
)

if face_cascade.empty():
    raise RuntimeError("Failed to load face cascade")

picam2 = Picamera2()
picam2.configure(
    picam2.create_video_configuration(
        main={"size": (1920, 1080)},
        controls={"ScalerCrop": (0, 0, 4608, 2592)}
    )
)
picam2.start()


async def stream_camera(websocket):
    print("Client connected")

    try:
        while True:
            frame = picam2.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            faces = face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60)
            )

            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

            if len(faces) > 0:
                cv2.putText(
                    frame,
                    "Face Detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
            else:
                cv2.putText(
                    frame,
                    "No Face Detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            success, buffer = cv2.imencode(".jpg", frame)
            if not success:
                continue

            frame_bytes = base64.b64encode(buffer).decode("utf-8")
            await websocket.send(frame_bytes)

            await asyncio.sleep(0.06)

    except websockets.exceptions.ConnectionClosed:
        print("Client disconnected")


async def main():
    print("Starting camera websocket server...")

    async with websockets.serve(stream_camera, "0.0.0.0", 8080):
        await asyncio.Future()


asyncio.run(main())