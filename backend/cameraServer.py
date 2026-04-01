import asyncio
import websockets
import cv2
import base64
import csv
import time
from picamera2 import Picamera2

# load face detection model (opencv haar cascade)
faceCascade = cv2.CascadeClassifier(
    "/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"
)

# make sure it actually loaded or we cooked 💀
if faceCascade.empty():
    raise RuntimeError("Failed to load the face cascade")

# setup camera (keeping full 1920x1080 like we said)
picam2 = Picamera2()
picam2.configure(
    picam2.create_video_configuration(
        main={"size": (1920, 1080)},
        controls={"ScalerCrop": (0, 0, 4608, 2592)}
    )
)
picam2.start()


# save what the camera sees as numbers so we can train ML later
def saveFeatures(features):
    with open("attention_data.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            time.time(),             # when this frame happened
            features["face_present"],# 1 if face, 0 if not
            features["x"],           # face position
            features["y"],
            features["w"],           # face size
            features["h"]
        ])


async def streamCamera(websocket, path):
    print("Client connected")

    try:
        while True:
            # grab frame from camera
            frame = picam2.capture_array()
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            # convert to grayscale for detection
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # find faces in frame
            faces = faceCascade.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(60, 60)
            )

            # if we see a face, grab the first one
            if len(faces) > 0:
                x, y, w, h = faces[0]

                # turn what we see into numbers (features)
                features = {
                    "face_present": 1,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h
                }

                # draw boxes around faces so we can see it working
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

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
                # no face = probably distracted
                features = {
                    "face_present": 0,
                    "x": 0,
                    "y": 0,
                    "w": 0,
                    "h": 0
                }

                cv2.putText(
                    frame,
                    "No Face Detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            # save data for ML later
            saveFeatures(features)

            # turn frame into jpeg so we can send it to frontend
            success, buffer = cv2.imencode(".jpg", frame)

            # if encoding fails just skip this frame and keep going
            if success == False:
                continue

            # send frame over websocket
            frameBytes = base64.b64encode(buffer).decode("utf-8")
            await websocket.send(frameBytes)

            # slow it down so we dont spam data like crazy
            await asyncio.sleep(0.2)

    except websockets.exceptions.ConnectionClosed:
        print("Client disconnected")


async def main():
    print("Starting camera websocket server...")

    async with websockets.serve(streamCamera, "0.0.0.0", 8080):
        await asyncio.Future()


asyncio.run(main())