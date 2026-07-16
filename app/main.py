import asyncio
import base64
import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

APP_DIR = Path(__file__).parent
MODEL_PATH = Path(os.environ.get("MODEL_PATH", APP_DIR / "best.pt"))
MODEL_URL = os.environ.get("MODEL_URL")  

DEFAULT_CONF_THRESHOLD = float(os.environ.get("CONF_THRESHOLD", 0.4))
IMG_SIZE = int(os.environ.get("IMG_SIZE", 640))

ALERTS_DIR = Path(os.environ.get("ALERTS_DIR", APP_DIR.parent / "alerts"))
ALERTS_DIR.mkdir(parents=True, exist_ok=True)

SAVE_COOLDOWN_SEC = float(os.environ.get("SAVE_COOLDOWN_SEC", 3.0))
MAX_ALERTS_LISTED = 60

def ensure_model_file() -> Path:
    if MODEL_PATH.exists():
        return MODEL_PATH
    if MODEL_URL:
        print(f"MODEL_PATH not found, downloading from MODEL_URL...")
        resp = requests.get(MODEL_URL, timeout=300)
        resp.raise_for_status()
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        MODEL_PATH.write_bytes(resp.content)
        return MODEL_PATH
    raise FileNotFoundError(
        f"ไม่พบไฟล์โมเดลที่ {MODEL_PATH} และไม่ได้ตั้งค่า MODEL_URL ไว้"
    )


model_path = ensure_model_file()
model = YOLO(str(model_path))
inference_lock = asyncio.Lock()  

app = FastAPI(title="Defect Detection API")

def run_inference(frame: np.ndarray, conf_threshold: float):
    results = model.predict(source=frame, conf=conf_threshold, imgsz=IMG_SIZE, verbose=False)
    r = results[0]
    annotated = r.plot()
    num_detections = len(r.boxes)

    classes = []
    if num_detections > 0:
        h, w = annotated.shape[:2]
        cv2.rectangle(annotated, (0, 0), (w - 1, h - 1), (0, 0, 255), 12)
        classes = sorted({model.names[int(box.cls[0])] for box in r.boxes})
        alert_text = f"!! DEFECT DETECTED: {', '.join(classes)} !!"
        cv2.putText(
            annotated, alert_text, (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA,
        )

    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
    jpeg_bytes = buf.tobytes() if ok else b""
    return jpeg_bytes, classes

@app.websocket("/ws")
async def detect_ws(websocket: WebSocket):
    await websocket.accept()

    conf_threshold = float(websocket.query_params.get("conf", DEFAULT_CONF_THRESHOLD))
    client_id = uuid.uuid4().hex[:8]
    last_save_time = 0.0

    try:
        while True:
            data = await websocket.receive_bytes()

            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                continue

            loop = asyncio.get_event_loop()
            async with inference_lock:
                jpeg_bytes, classes = await loop.run_in_executor(
                    None, run_inference, frame, conf_threshold
                )

            detected = len(classes) > 0
            saved = False
            now = time.time()

            if detected and (now - last_save_time >= SAVE_COOLDOWN_SEC):
                last_save_time = now
                saved = True
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                save_path = ALERTS_DIR / f"defect_{timestamp}_{client_id}.jpg"
                save_path.write_bytes(jpeg_bytes)

            payload = {
                "detected": detected,
                "classes": classes,
                "saved": saved,
                "image": "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii"),
            }
            await websocket.send_text(json.dumps(payload))

    except WebSocketDisconnect:
        pass

@app.get("/api/alerts")
async def list_alerts():
    files = sorted(ALERTS_DIR.glob("defect_*.jpg"), key=os.path.getmtime, reverse=True)
    files = files[:MAX_ALERTS_LISTED]
    return [{"name": f.name, "url": f"/api/alerts/{f.name}"} for f in files]


@app.get("/api/alerts/{filename}")
async def get_alert_image(filename: str):
    path = ALERTS_DIR / filename
    if not path.exists() or ALERTS_DIR not in path.resolve().parents:
        return HTMLResponse("Not found", status_code=404)
    return FileResponse(path)


@app.get("/api/health")
async def health():
    return {"status": "ok", "model": str(model_path)}

app.mount("/", StaticFiles(directory=APP_DIR / "static", html=True), name="static")

if __name__ == "__main__":
    import uvicorn
 
    PROJECT_ROOT = APP_DIR.parent
    cert_file = PROJECT_ROOT / "cert.pem"
    key_file = PROJECT_ROOT / "key.pem"
 
    run_kwargs = dict(host="0.0.0.0", port=8000)
 
    if cert_file.exists() and key_file.exists():
        print(f"พบ cert.pem/key.pem — รันแบบ HTTPS ที่พอร์ต {run_kwargs['port']}")
        run_kwargs["ssl_certfile"] = str(cert_file)
        run_kwargs["ssl_keyfile"] = str(key_file)
    else:
        print(
            "ไม่พบ cert.pem/key.pem — รันแบบ HTTP ธรรมดา "
            "(กล้องจะใช้งานได้เฉพาะที่ localhost เท่านั้น "
            "รัน generate_cert.py ก่อนถ้าต้องการให้เครื่องอื่นเข้าถึงกล้องได้)"
        )
 
    uvicorn.run(app, **run_kwargs)