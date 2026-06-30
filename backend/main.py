"""
FocusGuard — backend/main.py
==============================
FastAPI server. Compatible with mediapipe 0.10.30+

Run: python main.py
Then open: frontend/index.html
"""

import cv2
import sys
import json
import time
import asyncio
import uvicorn

from pathlib import Path
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).parent))

from modules.proximity_detector import ProximityDetector
from modules.blink_tracker      import BlinkTracker
from modules.session_tracker    import SessionTracker
from rag.chatbot                import chat as rag_chat

import mediapipe as mp

# ── MediaPipe setup ───────────────────────────────────────────────────────────
def _make_face_mesh_live():
    try:
        BaseOptions           = mp.tasks.BaseOptions
        FaceLandmarker        = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        VisionRunningMode     = mp.tasks.vision.RunningMode
        model_path = Path(__file__).parent / "face_landmarker.task"
        if not model_path.exists():
            import urllib.request
            print("Downloading MediaPipe model...")
            url = ("https://storage.googleapis.com/mediapipe-models/"
                   "face_landmarker/face_landmarker/float16/1/face_landmarker.task")
            urllib.request.urlretrieve(url, model_path)
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=1,
        )
        fm = FaceLandmarker.create_from_options(options)
        return fm, "new"
    except Exception as e:
        print(f"New API failed ({e}), trying legacy...")
        try:
            fm = mp.solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            return fm, "legacy"
        except Exception as e2:
            raise RuntimeError(f"Could not init MediaPipe: {e2}")


face_mesh, API_MODE = _make_face_mesh_live()
print(f"MediaPipe mode: {API_MODE}")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="FocusGuard")
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

proximity_detector = ProximityDetector()
blink_tracker      = BlinkTracker()
session_tracker    = SessionTracker()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

latest: dict = {}


def get_landmarks(frame):
    h, w = frame.shape[:2]
    rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    if API_MODE == "new":
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = face_mesh.detect(mp_image)
        if not result.face_landmarks:
            return None, w, h
        return result.face_landmarks[0], w, h
    else:
        results = face_mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None, w, h
        return list(results.multi_face_landmarks[0].landmark), w, h


def draw_overlay(frame, landmarks, proximity, blink, session):
    h, w = frame.shape[:2]
    if landmarks:
        for lm in landmarks[::5]:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 1, (0, 200, 120), -1)
    color = (0, 60, 220) if proximity["warning"] else (0, 200, 60)
    label = proximity["label"].replace("_", " ").upper()
    cv2.putText(frame, f"Distance: {label}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, f"Blinks/min: {blink['blinks_per_min']}", (10, 58),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    cv2.putText(frame, f"Time: {session['screen_time']}", (10, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)
    if proximity["warning"]:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (0, 0, 220), 6)


def process_frame(frame):
    global latest
    landmarks, w, h = get_landmarks(frame)
    proximity = proximity_detector.predict(landmarks)
    blink     = blink_tracker.update(landmarks, w, h)
    session   = session_tracker.status()
    draw_overlay(frame, landmarks, proximity, blink, session)
    latest = {
        "ts":        time.time(),
        "proximity": proximity,
        "blink":     blink,
        "session":   session,
    }
    return frame


def gen_frames():
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = process_frame(frame)
        _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/video_feed")
def video_feed():
    return StreamingResponse(gen_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            if latest:
                await ws.send_text(json.dumps(latest))
            await asyncio.sleep(0.5)
    except WebSocketDisconnect:
        pass


@app.get("/")
def root():
    return {"status": "running", "model_ready": proximity_detector.ready,
            "mediapipe_mode": API_MODE}


class ChatRequest(BaseModel):
    question: str


@app.post("/chat")
async def chat_endpoint(req: ChatRequest):
    """RAG chatbot — uses live session data + local knowledge base + Mistral."""
    print(f"[Chat] Question: {req.question}")
    response = rag_chat(req.question, latest)
    print(f"[Chat] Response: {response[:80]}...")
    return {"response": response}


# ── Start ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("="*50)
    print("  FocusGuard Backend")
    print(f"  Model ready    : {proximity_detector.ready}")
    print(f"  MediaPipe mode : {API_MODE}")
    print("  Video : http://localhost:8000/video_feed")
    print("  WS    : ws://localhost:8000/ws")
    print("  Chat  : http://localhost:8000/chat")
    print("  Docs  : http://localhost:8000/docs")
    print("  Open  : frontend/index.html")
    print("="*50)
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")