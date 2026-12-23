import os
# 強制 OpenCV FFmpeg 使用 TCP 傳輸並關閉多餘緩衝，避免 UDP 掉包造成的頓挫與花屏
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"

import sys
import csv
import io
import json
import time
import base64
import pickle
import sqlite3
import threading
import atexit
import signal
from datetime import datetime
import cv2
import numpy as np
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from insightface.app import FaceAnalysis

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

DB_PATH = "race_system.db"
FACE_DB_PATH = "runners_db.pkl"
THRESHOLD = 0.45
COOLDOWN_SEC = 15.0
LINE_OCCLUSION_RATIO = 0.15  # 終點線區域內有 15% 以上面積被「人體輪廓」遮擋即判定為踩線

# 載入 InsightFace 模型（縮小 det_size 為 320x320，提升 CPU 運算速度）
face_app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(320, 320))
face_lock = threading.Lock()

# 載入人臉特徵庫
runner_db = {}
if os.path.exists(FACE_DB_PATH):
    with open(FACE_DB_PATH, "rb") as f:
        runner_db = pickle.load(f)

# 通道執行緒與即時狀態管理
workers = {}
channel_runtime = {}

def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn

def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS channels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            channel_code TEXT UNIQUE,
            source_type TEXT,
            source_url TEXT,
            enabled INTEGER DEFAULT 1,
            finish_zone TEXT DEFAULT '[]'
        )
    """)
    cols = [r["name"] for r in conn.execute("PRAGMA table_info(channels)").fetchall()]
    if "finish_zone" not in cols:
        conn.execute("ALTER TABLE channels ADD COLUMN finish_zone TEXT DEFAULT '[]'")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS runners (
            student_id TEXT PRIMARY KEY,
            class_name TEXT,
            name TEXT,
            gender TEXT,
            group_name TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS group_starts (
            group_name TEXT PRIMARY KEY,
            start_time REAL,
            start_str TEXT,
            stop_time REAL
        )
    """)
    gcols = [r["name"] for r in conn.execute("PRAGMA table_info(group_starts)").fetchall()]
    if "stop_time" not in gcols:
        conn.execute("ALTER TABLE group_starts ADD COLUMN stop_time REAL")

    conn.execute("""
        CREATE TABLE IF NOT EXISTS detection_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            channel_code TEXT,
            student_id TEXT,
            timestamp REAL,
            time_str TEXT,
            image_base64 TEXT,
            is_corrected INTEGER DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS race_results (
            student_id TEXT PRIMARY KEY,
            finish_time REAL,
            finish_str TEXT,
            duration_sec REAL,
            duration_str TEXT,
            status TEXT DEFAULT 'pending',
            log_id INTEGER
        )
    """)
    conn.commit()
    conn.close()

init_db()

def format_duration(seconds):
    if seconds is None or seconds < 0:
        return "00:00.00"
    mins, secs = divmod(seconds, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{int(hours):02d}:{int(mins):02d}:{secs:05.2f}"
    return f"{int(mins):02d}:{secs:05.2f}"

def encode_frame_base64(frame, width=480, quality=70):
    h, w = frame.shape[:2]
    scale = width / float(w)
    resized = cv2.resize(frame, (width, int(h * scale)))
    _, buffer = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode("utf-8")

def calculate_and_upsert_result(conn, student_id, finish_ts, finish_str, log_id):
    runner = conn.execute("SELECT group_name FROM runners WHERE student_id = ?", (student_id,)).fetchone()
    if not runner:
        return
    group_row = conn.execute("SELECT start_time FROM group_starts WHERE group_name = ?", (runner["group_name"],)).fetchone()
    if not group_row or not group_row["start_time"]:
        return

    duration = finish_ts - group_row["start_time"]
    if duration <= 0:
        return

    dur_str = format_duration(duration)
    existing = conn.execute("SELECT status FROM race_results WHERE student_id = ?", (student_id,)).fetchone()
    if existing is None:
        conn.execute("""
            INSERT INTO race_results (student_id, finish_time, finish_str, duration_sec, duration_str, status, log_id)
            VALUES (?, ?, ?, ?, ?, 'pending', ?)
        """, (student_id, finish_ts, finish_str, duration, dur_str, log_id))

class CameraWorker(threading.Thread):
    def __init__(self, channel_code, source_type, source_url, finish_zone_norm):
        super().__init__(daemon=True)
        self.channel_code = channel_code
        self.source_type = source_type
        self.source_url = source_url
        self.finish_zone_norm = finish_zone_norm
        self.stop_event = threading.Event()
        self.last_triggered = {}

        # 初始化 MOG2 背景相減器，自動過濾地面陰影
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=True
        )
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def update_zone(self, zone_norm):
        self.finish_zone_norm = zone_norm
        self.trigger_recalibrate()

    def trigger_recalibrate(self):
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=40, detectShadows=True
        )

    def check_finish_line_stepped(self, frame):
        """
        1. 使用背景相減法找出移動中的人體前景，並過濾陰影
        2. 找出面積足夠的人體輪廓並畫出外框 (bounding box)
        3. 計算這些「人體輪廓」與終點線多邊形區域的交集佔線率
        """
        if not self.finish_zone_norm or len(self.finish_zone_norm) < 3:
            return False, None, 0.0, []

        h, w = frame.shape[:2]
        pts = np.array([[int(px * w), int(py * h)] for px, py in self.finish_zone_norm], dtype=np.int32)
        zone_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(zone_mask, [pts], 255)

        total_zone_pixels = np.count_nonzero(zone_mask == 255)
        if total_zone_pixels == 0:
            return False, pts, 0.0, []

        fg_mask = self.bg_subtractor.apply(frame)
        _, person_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        person_mask = cv2.morphologyEx(person_mask, cv2.MORPH_OPEN, self.morph_kernel)
        person_mask = cv2.dilate(person_mask, self.morph_kernel, iterations=2)

        contours, _ = cv2.findContours(person_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        clean_person_mask = np.zeros((h, w), dtype=np.uint8)
        person_boxes = []
        min_area = (h * w) * 0.008  # 面積大於畫面 0.8% 才視為人體

        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                bx, by, bw, bh = cv2.boundingRect(cnt)
                person_boxes.append((bx, by, bw, bh))
                cv2.drawContours(clean_person_mask, [cnt], -1, 255, thickness=cv2.FILLED)

        overlap_mask = cv2.bitwise_and(clean_person_mask, zone_mask)
        overlap_pixels = np.count_nonzero(overlap_mask == 255)
        occlusion_ratio = overlap_pixels / float(total_zone_pixels)

        is_stepped = occlusion_ratio >= LINE_OCCLUSION_RATIO
        return is_stepped, pts, occlusion_ratio, person_boxes

    def run(self):
        src = int(self.source_url) if (self.source_type == "usb" and self.source_url.isdigit()) else self.source_url
        backend = cv2.CAP_FFMPEG if self.source_type == "rtsp" else cv2.CAP_ANY
        cap = cv2.VideoCapture(src, backend)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # 建立獨立的「只負責抓最新畫面」的暫存變數與背景執行緒
        latest_frame = {"frame": None, "ret": False}
        frame_lock = threading.Lock()

        def grab_loop():
            nonlocal cap
            while not self.stop_event.is_set():
                ret, f = cap.read()
                if ret:
                    with frame_lock:
                        latest_frame["frame"] = f
                        latest_frame["ret"] = True
                else:
                    with frame_lock:
                        latest_frame["ret"] = False
                    time.sleep(0.5)
                    if not self.stop_event.is_set():
                        cap.release()
                        cap = cv2.VideoCapture(src, backend)
                        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        grab_thread = threading.Thread(target=grab_loop, daemon=True)
        grab_thread.start()

        prev_time = time.time()

        while not self.stop_event.is_set():
            with frame_lock:
                if not latest_frame["ret"] or latest_frame["frame"] is None:
                    ret = False
                else:
                    frame = latest_frame["frame"].copy()
                    ret = True

            if not ret:
                channel_runtime[self.channel_code] = {
                    "online": False,
                    "fps": 0.0,
                    "frame_jpg": channel_runtime.get(self.channel_code, {}).get("frame_jpg"),
                    "frame_base64": channel_runtime.get(self.channel_code, {}).get("frame_base64", ""),
                    "occlusion_ratio": 0.0,
                    "current_detections": []
                }
                time.sleep(0.3)
                continue

            now_ts = time.time()
            fps = 1.0 / max(now_ts - prev_time, 0.001)
            prev_time = now_ts
            now_str = datetime.now().strftime("%H:%M:%S.%f")[:-4]

            # 1. 先框出人體並偵測佔線率
            is_stepped, poly_pts, occ_ratio, person_boxes = self.check_finish_line_stepped(frame)

            # 2. 執行人臉辨識
            with face_lock:
                faces = face_app.get(frame)

            display_frame = frame.copy()
            current_detections = []

            # 繪製偵測到的人體框（藍色框）
            for (bx, by, bw, bh) in person_boxes:
                cv2.rectangle(display_frame, (bx, by), (bx + bw, by + bh), (255, 200, 0), 2)
                cv2.putText(display_frame, "PERSON", (bx, max(by - 5, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1)

            # 繪製終點線多邊形與佔線狀態
            if poly_pts is not None:
                line_color = (0, 255, 255) if is_stepped else (0, 165, 255)
                cv2.polylines(display_frame, [poly_pts], isClosed=True, color=line_color, thickness=2)
                status_label = f"LINE STEPPED ({occ_ratio*100:.0f}%)" if is_stepped else f"LINE READY ({occ_ratio*100:.0f}%)"
                cv2.putText(display_frame, status_label, (poly_pts[0][0], max(poly_pts[0][1] - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, line_color, 2)

            for face in faces:
                target_emb = face.normed_embedding
                best_id, highest_sim = None, 0.0

                for rid, db_emb in runner_db.items():
                    sim = float(np.dot(target_emb, db_emb))
                    if sim > highest_sim and sim >= THRESHOLD:
                        highest_sim, best_id = sim, rid

                x1, y1, x2, y2 = map(int, face.bbox)
                if best_id:
                    label = f"{best_id} ({highest_sim:.2f})"
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(display_frame, label, (x1, max(y1 - 8, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

                    current_detections.append({
                        "student_id": best_id,
                        "similarity": round(highest_sim, 2),
                        "recognized": True
                    })

                    # 必須同時滿足：辨識到選手 + 人體佔線超過門檻 + 超過冷卻時間
                    if is_stepped and (now_ts - self.last_triggered.get(best_id, 0) > COOLDOWN_SEC):
                        self.last_triggered[best_id] = now_ts
                        snap_b64 = encode_frame_base64(display_frame, width=480, quality=75)
                        self.record_finish(best_id, now_ts, now_str, snap_b64)
                else:
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(display_frame, "UNKNOWN", (x1, max(y1 - 8, 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    current_detections.append({
                        "student_id": "UNKNOWN",
                        "similarity": 0.0,
                        "recognized": False
                    })

            # 壓縮一次 JPEG 同時給 MJPEG 串流與 Base64 使用，不浪費 CPU
            h, w = display_frame.shape[:2]
            scale = 480.0 / float(w)
            resized = cv2.resize(display_frame, (480, int(h * scale)))
            _, buffer = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 65])
            jpg_bytes = buffer.tobytes()

            channel_runtime[self.channel_code] = {
                "online": True,
                "fps": round(fps, 1),
                "frame_jpg": jpg_bytes,
                "frame_base64": "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode("utf-8"),
                "occlusion_ratio": round(occ_ratio * 100, 1),
                "current_detections": current_detections
            }

        grab_thread.join(timeout=1.5)
        cap.release()

    def record_finish(self, student_id, ts, time_str, img_b64):
        try:
            conn = get_db()
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO detection_logs (channel_code, student_id, timestamp, time_str, image_base64) VALUES (?, ?, ?, ?, ?)",
                (self.channel_code, student_id, ts, time_str, img_b64)
            )
            log_id = cur.lastrowid
            calculate_and_upsert_result(conn, student_id, ts, time_str, log_id)
            conn.commit()
            conn.close()
            print(f"[{self.channel_code}] 壓線結算 -> {student_id} @ {time_str}")
        except Exception as e:
            print(f"[{self.channel_code}] 寫入成績失敗: {e}")

def stop_all_workers():
    for code, w in list(workers.items()):
        w.stop_event.set()
    for code, w in list(workers.items()):
        if w.is_alive():
            w.join(timeout=2.0)
    workers.clear()

def sync_workers():
    """根據資料庫設定啟動或停止本機攝影機執行緒"""
    stop_all_workers()
    channel_runtime.clear()

    conn = get_db()
    rows = conn.execute("SELECT * FROM channels WHERE enabled = 1 ORDER BY id ASC").fetchall()
    conn.close()

    for r in rows:
        code = r["channel_code"]
        zone = json.loads(r["finish_zone"] or "[]")
        worker = CameraWorker(code, r["source_type"], r["source_url"], zone)
        workers[code] = worker
        worker.start()

# 啟動時載入現有通道
sync_workers()

# ==================== 1. 通道設定 API ====================

@app.route("/api/channels", methods=["GET", "POST"])
def manage_channels():
    conn = get_db()
    if request.method == "GET":
        rows = conn.execute("SELECT * FROM channels ORDER BY id ASC").fetchall()
        conn.close()
        res = []
        for r in rows:
            d = dict(r)
            d["finish_zone"] = json.loads(d.get("finish_zone") or "[]")
            res.append(d)
        return jsonify(res)

    data = request.json
    channels = data.get("channels", [])

    old_zones = {
        r["channel_code"]: r["finish_zone"]
        for r in conn.execute("SELECT channel_code, finish_zone FROM channels").fetchall()
    }

    conn.execute("DELETE FROM channels")
    for ch in channels:
        code = ch.get("channel_code")
        zone_str = json.dumps(ch.get("finish_zone")) if "finish_zone" in ch else old_zones.get(code, "[]")
        conn.execute(
            "INSERT INTO channels (channel_code, source_type, source_url, enabled, finish_zone) VALUES (?, ?, ?, ?, ?)",
            (code, ch.get("source_type"), ch.get("source_url"), 1 if ch.get("enabled") else 0, zone_str)
        )
    conn.commit()
    conn.close()

    sync_workers()
    return jsonify({"ok": True})

@app.route("/api/channels/<channel_code>/zone", methods=["POST"])
def save_channel_zone(channel_code):
    zone = request.json.get("finish_zone", [])
    conn = get_db()
    conn.execute("UPDATE channels SET finish_zone = ? WHERE channel_code = ?", (json.dumps(zone), channel_code))
    conn.commit()
    conn.close()

    if channel_code in workers:
        workers[channel_code].update_zone(zone)

    return jsonify({"ok": True})

@app.route("/api/channels/<channel_code>/recalibrate", methods=["POST"])
def recalibrate_channel_zone(channel_code):
    if channel_code in workers:
        workers[channel_code].trigger_recalibrate()
    return jsonify({"ok": True})

# ==================== 2. 通道監看與誤判更正 API ====================

@app.route("/api/monitor/stream/<channel_code>")
def stream_channel(channel_code):
    def generate():
        last_bytes = None
        while True:
            rt = channel_runtime.get(channel_code)
            if rt and rt.get("online") and rt.get("frame_jpg"):
                jpg = rt["frame_jpg"]
                if jpg is not last_bytes:
                    last_bytes = jpg
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                    )
            time.sleep(0.03)  # 約每秒最多推送 30 幀

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/monitor/status", methods=["GET"])
def get_monitor_status():
    conn = get_db()
    channels = conn.execute("SELECT * FROM channels ORDER BY id ASC").fetchall()
    runners_map = {
        r["student_id"]: dict(r)
        for r in conn.execute("SELECT student_id, class_name, name, group_name FROM runners").fetchall()
    }
    result = []

    for ch in channels:
        code = ch["channel_code"]
        rt = channel_runtime.get(code, {})
        latest_log = conn.execute("""
            SELECT d.*, r.class_name, r.name, r.gender, r.group_name
            FROM detection_logs d
            LEFT JOIN runners r ON d.student_id = r.student_id
            WHERE d.channel_code = ?
            ORDER BY d.id DESC LIMIT 1
        """, (code,)).fetchone()

        enriched_detections = []
        for det in rt.get("current_detections", []):
            sid = det["student_id"]
            if det["recognized"] and sid in runners_map:
                info = runners_map[sid]
                enriched_detections.append({
                    **det,
                    "name": info["name"],
                    "class_name": info["class_name"],
                    "group_name": info["group_name"]
                })
            else:
                enriched_detections.append({
                    **det,
                    "name": "",
                    "class_name": "",
                    "group_name": ""
                })

        result.append({
            "id": ch["id"],
            "channel_code": code,
            "source_type": ch["source_type"],
            "source_url": ch["source_url"],
            "enabled": ch["enabled"],
            "finish_zone": json.loads(ch["finish_zone"] or "[]"),
            "online": rt.get("online", False),
            "fps": rt.get("fps", 0.0),
            "occlusion_ratio": rt.get("occlusion_ratio", 0.0),
            "live_frame": rt.get("frame_base64", ""),
            "current_detections": enriched_detections,
            "latest_detection": dict(latest_log) if latest_log else None
        })

    conn.close()
    return jsonify(result)

@app.route("/api/monitor/logs/<channel_code>", methods=["GET"])
def get_channel_logs(channel_code):
    conn = get_db()
    rows = conn.execute("""
        SELECT d.id, d.channel_code, d.student_id, d.timestamp, d.time_str, d.image_base64, d.is_corrected,
               r.class_name, r.name, r.gender, r.group_name
        FROM detection_logs d
        LEFT JOIN runners r ON d.student_id = r.student_id
        WHERE d.channel_code = ?
        ORDER BY d.id DESC LIMIT 50
    """, (channel_code,)).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route("/api/monitor/correct", methods=["POST"])
def correct_detection():
    data = request.json
    log_id = data.get("log_id")
    correct_student_id = data.get("correct_student_id", "").strip()

    conn = get_db()
    log = conn.execute("SELECT * FROM detection_logs WHERE id = ?", (log_id,)).fetchone()
    if not log:
        conn.close()
        return jsonify({"error": "找不到該筆影像紀錄"}), 404

    old_student_id = log["student_id"]
    conn.execute("DELETE FROM race_results WHERE student_id = ? AND log_id = ?", (old_student_id, log_id))
    conn.execute("UPDATE detection_logs SET student_id = ?, is_corrected = 1 WHERE id = ?", (correct_student_id, log_id))
    calculate_and_upsert_result(conn, correct_student_id, log["timestamp"], log["time_str"], log_id)

    conn.commit()
    conn.close()
    return jsonify({"ok": True})

# ==================== 3. 參賽人員管理 API ====================

@app.route("/api/runners", methods=["GET", "POST"])
def manage_runners():
    conn = get_db()
    if request.method == "GET":
        rows = conn.execute("SELECT * FROM runners ORDER BY group_name, class_name, student_id").fetchall()
        conn.close()
        return jsonify([dict(r) for r in rows])

    data = request.json
    conn.execute("""
        INSERT OR REPLACE INTO runners (student_id, class_name, name, gender, group_name)
        VALUES (?, ?, ?, ?, ?)
    """, (data["student_id"], data["class_name"], data["name"], data["gender"], data["group_name"]))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})

@app.route("/api/runners/delete", methods=["POST"])
def delete_runners():
    ids = request.json.get("student_ids", [])
    conn = get_db()
    for sid in ids:
        conn.execute("DELETE FROM runners WHERE student_id = ?", (sid,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})

@app.route("/api/runners/import_csv", methods=["POST"])
def import_runners_csv():
    if "file" not in request.files:
        return jsonify({"error": "未上傳檔案"}), 400
    file = request.files["file"]
    content = file.stream.read().decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(content))

    conn = get_db()
    count = 0
    for row in reader:
        sid = row.get("學號", "").strip()
        if not sid:
            continue
        conn.execute("""
            INSERT OR REPLACE INTO runners (student_id, class_name, name, gender, group_name)
            VALUES (?, ?, ?, ?, ?)
        """, (
            sid,
            row.get("班級", "").strip(),
            row.get("姓名", "").strip(),
            row.get("性別", "").strip(),
            row.get("組別", "").strip()
        ))
        count += 1
    conn.commit()
    conn.close()
    return jsonify({"ok": True, "imported": count})

@app.route("/api/runners/export_csv", methods=["GET"])
def export_runners_csv():
    conn = get_db()
    rows = conn.execute("SELECT * FROM runners ORDER BY group_name, class_name, student_id").fetchall()
    conn.close()

    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow(["學號", "班級", "姓名", "性別", "組別"])
    for r in rows:
        writer.writerow([r["student_id"], r["class_name"], r["name"], r["gender"], r["group_name"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=runners.csv"}
    )

# ==================== 4. 起跑設定與系統重置 API ====================

@app.route("/api/groups", methods=["GET"])
def get_groups():
    conn = get_db()
    groups = conn.execute("SELECT DISTINCT group_name FROM runners WHERE group_name != ''").fetchall()
    starts = {r["group_name"]: dict(r) for r in conn.execute("SELECT * FROM group_starts").fetchall()}
    conn.close()

    res = []
    for g in groups:
        gname = g["group_name"]
        info = starts.get(gname, {})
        res.append({
            "group_name": gname,
            "start_time": info.get("start_time"),
            "start_str": info.get("start_str", "尚未起跑"),
            "stop_time": info.get("stop_time")
        })
    return jsonify(res)

@app.route("/api/groups/start", methods=["POST"])
def set_group_start():
    group_name = request.json.get("group_name")
    if not group_name:
        return jsonify({"error": "未指定組別"}), 400

    now_ts = time.time()
    now_str = datetime.now().strftime("%H:%M:%S.%f")[:-4]

    conn = get_db()
    conn.execute(
        "INSERT OR REPLACE INTO group_starts (group_name, start_time, start_str, stop_time) VALUES (?, ?, ?, NULL)",
        (group_name, now_ts, now_str)
    )
    conn.commit()
    conn.close()
    return jsonify({"ok": True, "start_time": now_ts, "start_str": now_str})

@app.route("/api/groups/stop", methods=["POST"])
def stop_group_start():
    """僅停止計時（鎖定經過時間），不刪除起跑時間與成績"""
    data = request.json or {}
    group_name = data.get("group_name")
    if not group_name:
        return jsonify({"error": "未指定組別"}), 400

    now_ts = time.time()
    conn = get_db()
    row = conn.execute("SELECT start_time FROM group_starts WHERE group_name = ?", (group_name,)).fetchone()
    if row and row["start_time"]:
        conn.execute(
            "UPDATE group_starts SET stop_time = ? WHERE group_name = ?",
            (now_ts, group_name)
        )
    conn.commit()
    conn.close()
    return jsonify({"ok": True, "stop_time": now_ts})

@app.route("/api/groups/reset", methods=["POST"])
def reset_group_start():
    """重置該組（清除起跑與停止時間，並可選擇清除成績與冷卻）"""
    data = request.json or {}
    group_name = data.get("group_name")
    clear_results = data.get("clear_results", False)

    if not group_name:
        return jsonify({"error": "未指定組別"}), 400

    conn = get_db()
    conn.execute("DELETE FROM group_starts WHERE group_name = ?", (group_name,))

    if clear_results:
        conn.execute("""
            DELETE FROM race_results
            WHERE student_id IN (SELECT student_id FROM runners WHERE group_name = ?)
        """, (group_name,))
        for w in workers.values():
            w.last_triggered.clear()

    conn.commit()
    conn.close()
    return jsonify({"ok": True})

@app.route("/api/system/reset_records", methods=["POST"])
def reset_all_records():
    """清空所有起跑、辨識紀錄與成績，但保留通道設定、終點線、參賽人員與人臉資料庫"""
    conn = get_db()
    conn.execute("DELETE FROM group_starts")
    conn.execute("DELETE FROM detection_logs")
    conn.execute("DELETE FROM race_results")
    conn.execute("DELETE FROM sqlite_sequence WHERE name = 'detection_logs'")
    conn.commit()
    conn.close()

    for w in workers.values():
        w.last_triggered.clear()

    return jsonify({"ok": True})

# ==================== 5. 成績管理與審核 API ====================

@app.route("/api/results", methods=["GET"])
def get_results():
    conn = get_db()
    rows = conn.execute("""
        SELECT res.student_id, res.finish_time, res.finish_str, res.duration_sec, res.duration_str, res.status, res.log_id,
               r.class_name, r.name, r.gender, r.group_name,
               d.image_base64, d.channel_code
        FROM race_results res
        JOIN runners r ON res.student_id = r.student_id
        LEFT JOIN detection_logs d ON res.log_id = d.id
        ORDER BY res.duration_sec ASC
    """).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])

@app.route("/api/results/approve", methods=["POST"])
def approve_result():
    student_id = request.json.get("student_id")
    conn = get_db()
    conn.execute("UPDATE race_results SET status = 'approved' WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})

@app.route("/api/results/reject", methods=["POST"])
def reject_result():
    student_id = request.json.get("student_id")
    conn = get_db()
    conn.execute("DELETE FROM race_results WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})

@app.route("/api/results/batch_approve", methods=["POST"])
def batch_approve_results():
    ids = request.json.get("student_ids", [])
    if ids:
        conn = get_db()
        placeholders = ",".join("?" for _ in ids)
        conn.execute(f"UPDATE race_results SET status = 'approved' WHERE student_id IN ({placeholders})", ids)
        conn.commit()
        conn.close()
    return jsonify({"ok": True})

@app.route("/api/results/batch_reject", methods=["POST"])
def batch_reject_results():
    ids = request.json.get("student_ids", [])
    if ids:
        conn = get_db()
        placeholders = ",".join("?" for _ in ids)
        conn.execute(f"DELETE FROM race_results WHERE student_id IN ({placeholders})", ids)
        conn.commit()
        conn.close()
    return jsonify({"ok": True})

@app.route("/api/results/export_csv", methods=["GET"])
def export_results_csv():
    conn = get_db()
    rows = conn.execute("""
        SELECT res.student_id, r.class_name, r.name, r.gender, r.group_name, res.duration_str, res.status
        FROM race_results res
        JOIN runners r ON res.student_id = r.student_id
        WHERE res.status = 'approved'
        ORDER BY r.group_name, res.duration_sec ASC
    """).fetchall()
    conn.close()

    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow(["學號", "班級", "姓名", "性別", "組別", "成績"])
    for r in rows:
        writer.writerow([r["student_id"], r["class_name"], r["name"], r["gender"], r["group_name"], r["duration_str"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=race_results.csv"}
    )

@app.route("/api/reload_face_db", methods=["POST"])
def reload_face_db():
    global runner_db
    if os.path.exists(FACE_DB_PATH):
        with open(FACE_DB_PATH, "rb") as f:
            runner_db = pickle.load(f)
    return jsonify({"ok": True, "count": len(runner_db)})

def handle_exit_signal(signum, frame):
    stop_all_workers()
    sys.exit(0)

atexit.register(stop_all_workers)
signal.signal(signal.SIGINT, handle_exit_signal)
signal.signal(signal.SIGTERM, handle_exit_signal)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, threaded=True, use_reloader=False)