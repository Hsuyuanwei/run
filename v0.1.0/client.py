import cv2
import time
import base64
import pickle
import sqlite3
import requests
import threading
import numpy as np
from datetime import datetime
from insightface.app import FaceAnalysis

# === 每台通道電腦獨立設定 ===
CHANNEL_ID = "CAM_01"                        # 依序改為 CAM_01, CAM_02, CAM_03, CAM_04
SERVER_URL = "http://192.168.1.100:8000"     # 中央主機的區域網路 IP
CAMERA_ID = 0                                # 0 為預設 USB 攝影機，也可改為 "rtsp://..."
THRESHOLD = 0.45                             # 人臉相似度門檻
LOCAL_COOLDOWN = 15                          # 同一通道 15 秒內不重複發送同一人

app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(640, 640))

with open("runners_db.pkl", "rb") as f:
    runner_db = pickle.load(f)

local_conn = sqlite3.connect(f"backup_{CHANNEL_ID}.db", check_same_thread=False)
local_conn.execute("CREATE TABLE IF NOT EXISTS local_logs (runner_id TEXT, timestamp REAL, time_str TEXT, synced INTEGER)")
local_conn.commit()
db_lock = threading.Lock()

last_sent_time = {}
current_fps = 0.0
latest_frame_b64 = ""

def encode_frame_base64(frame, width=320):
    h, w = frame.shape[:2]
    scale = width / float(w)
    resized = cv2.resize(frame, (width, int(h * scale)))
    _, buffer = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")

def heartbeat_loop():
    while True:
        try:
            requests.post(
                f"{SERVER_URL}/api/heartbeat",
                json={
                    "channel_id": CHANNEL_ID,
                    "fps": current_fps,
                    "frame_base64": latest_frame_b64
                },
                timeout=2
            )
        except Exception:
            pass
        time.sleep(1.5)

threading.Thread(target=heartbeat_loop, daemon=True).start()

def report_detection(runner_id, ts, time_str, img_b64):
    def _task():
        synced = 0
        try:
            res = requests.post(
                f"{SERVER_URL}/api/detect",
                json={
                    "runner_id": runner_id,
                    "channel_id": CHANNEL_ID,
                    "timestamp": ts,
                    "time_str": time_str,
                    "image_base64": img_b64
                },
                timeout=3
            )
            if res.status_code == 200:
                synced = 1
                print(f"[{CHANNEL_ID}] 回傳成功 -> {runner_id}")
        except Exception:
            print(f"[{CHANNEL_ID}] 網路異常，已存本機備份 -> {runner_id}")

        with db_lock:
            local_conn.execute("INSERT INTO local_logs VALUES (?, ?, ?, ?)", (runner_id, ts, time_str, synced))
            local_conn.commit()

    threading.Thread(target=_task, daemon=True).start()

cap = cv2.VideoCapture(CAMERA_ID)
prev_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    now_ts = time.time()
    current_fps = 1.0 / max(now_ts - prev_time, 0.001)
    prev_time = now_ts
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-4]

    faces = app.get(frame)
    for face in faces:
        target_emb = face.normed_embedding
        best_id, highest_sim = None, 0.0

        for runner_id, db_emb in runner_db.items():
            sim = float(np.dot(target_emb, db_emb))
            if sim > highest_sim and sim >= THRESHOLD:
                highest_sim, best_id = sim, runner_id

        x1, y1, x2, y2 = map(int, face.bbox)
        if best_id:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, best_id, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            if now_ts - last_sent_time.get(best_id, 0) > LOCAL_COOLDOWN:
                last_sent_time[best_id] = now_ts
                snap_b64 = encode_frame_base64(frame, width=400)
                report_detection(best_id, now_ts, now_str, snap_b64)
        else:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)

    latest_frame_b64 = encode_frame_base64(frame, width=320)
    cv2.putText(frame, f"{CHANNEL_ID} | FPS: {current_fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imshow(f"Monitor - {CHANNEL_ID}", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()