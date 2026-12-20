import os
import re
import csv
import io
import json
import time
import base64
import sqlite3
import threading
from datetime import datetime
import cv2
import numpy as np
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from ultralytics import YOLO
from rapidocr_onnxruntime import RapidOCR

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

DB_PATH = "race_bib_system.db"
YOLO_CUSTOM_MODEL = "bib_detector.pt"
YOLO_FALLBACK_MODEL = "yolov8n.pt"

DET_CONF_THRESHOLD = 0.40       # YOLO 偵測信心度門檻
OCR_CONF_THRESHOLD = 0.65       # RapidOCR 字元辨識信心度門檻
BIB_MIN_LEN = 2                 # 號碼牌最少字元數
BIB_MAX_LEN = 8                 # 號碼牌最多字元數
COOLDOWN_SEC = 15.0             # 同一號碼牌重複觸發冷卻秒數
LINE_OCCLUSION_RATIO = 0.28     # 終點線區域內有 28% 以上像素顏色改變即判定為踩線

# 載入 YOLO 區域偵測模型
use_custom_bib_model = os.path.exists(YOLO_CUSTOM_MODEL)
yolo_model_path = YOLO_CUSTOM_MODEL if use_custom_bib_model else YOLO_FALLBACK_MODEL
print(f"[系統初始化] 載入 YOLO 模型: {yolo_model_path} (自訂號碼牌模型={use_custom_bib_model})")
yolo_model = YOLO(yolo_model_path)

# 載入 RapidOCR (PaddleOCR ONNX) 字元辨識引擎
print("[系統初始化] 載入 RapidOCR 字元辨識引擎...")
ocr_engine = RapidOCR()

# 全域推論鎖，確保多執行緒安全
inference_lock = threading.Lock()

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
            bib_number TEXT PRIMARY KEY,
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
            start_str TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS detection_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            channel_code TEXT,
            bib_number TEXT,
            confidence REAL DEFAULT 0.0,
            timestamp REAL,
            time_str TEXT,
            image_base64 TEXT,
            is_corrected INTEGER DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS race_results (
            bib_number TEXT PRIMARY KEY,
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


def clean_bib_text(raw_text):
    """清除空白與非英數符號，轉大寫"""
    cleaned = re.sub(r"[^A-Za-z0-9]", "", raw_text or "").upper()
    return cleaned


def is_valid_bib(text):
    """驗證是否符合號碼牌格式（長度範圍內且至少包含數字）"""
    if not text:
        return False
    if len(text) < BIB_MIN_LEN or len(text) > BIB_MAX_LEN:
        return False
    if not re.search(r"\d", text):
        return False
    return True


def preprocess_roi_for_ocr(roi_bgr):
    """針對號碼牌裁切圖進行適度增強以提升 OCR 辨識率"""
    if roi_bgr is None or roi_bgr.size == 0:
        return roi_bgr
    h, w = roi_bgr.shape[:2]
    if w < 120:
        scale = 120.0 / float(w)
        roi_bgr = cv2.resize(roi_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return roi_bgr


def recognize_bib_from_roi(roi_bgr):
    """
    呼叫 RapidOCR 辨識裁切區域中的號碼牌文字。
    回傳 (bib_text, confidence)
    """
    proc_img = preprocess_roi_for_ocr(roi_bgr)
    if proc_img is None or proc_img.size == 0:
        return None, 0.0

    ocr_result, _ = ocr_engine(proc_img)
    if not ocr_result:
        return None, 0.0

    best_bib = None
    best_conf = 0.0

    for item in ocr_result:
        # item 格式: [box_points, text, score]
        if len(item) < 3:
            continue
        raw_text = str(item[1])
        score = float(item[2])
        cleaned = clean_bib_text(raw_text)

        if score >= OCR_CONF_THRESHOLD and is_valid_bib(cleaned):
            if score > best_conf:
                best_conf = score
                best_bib = cleaned

    return best_bib, best_conf


def calculate_and_upsert_result(conn, bib_number, finish_ts, finish_str, log_id):
    runner = conn.execute("SELECT group_name FROM runners WHERE bib_number = ?", (bib_number,)).fetchone()
    if not runner:
        return
    group_row = conn.execute("SELECT start_time FROM group_starts WHERE group_name = ?", (runner["group_name"],)).fetchone()
    if not group_row or not group_row["start_time"]:
        return

    duration = finish_ts - group_row["start_time"]
    if duration <= 0:
        return

    dur_str = format_duration(duration)
    existing = conn.execute("SELECT status FROM race_results WHERE bib_number = ?", (bib_number,)).fetchone()
    if existing is None:
        conn.execute("""
            INSERT INTO race_results (bib_number, finish_time, finish_str, duration_sec, duration_str, status, log_id)
            VALUES (?, ?, ?, ?, ?, 'pending', ?)
        """, (bib_number, finish_ts, finish_str, duration, dur_str, log_id))


class CameraWorker(threading.Thread):
    def __init__(self, channel_code, source_type, source_url, finish_zone_norm):
        super().__init__(daemon=True)
        self.channel_code = channel_code
        self.source_type = source_type
        self.source_url = source_url
        self.finish_zone_norm = finish_zone_norm
        self.stop_event = threading.Event()
        self.baseline_hsv = None
        self.need_recalibrate = True
        self.last_triggered = {}

    def update_zone(self, zone_norm):
        self.finish_zone_norm = zone_norm
        self.need_recalibrate = True

    def trigger_recalibrate(self):
        self.need_recalibrate = True

    def check_finish_line_stepped(self, frame):
        if not self.finish_zone_norm or len(self.finish_zone_norm) < 3:
            return False, None, 0.0

        h, w = frame.shape[:2]
        pts = np.array([[int(px * w), int(py * h)] for px, py in self.finish_zone_norm], dtype=np.int32)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hsv_blur = cv2.GaussianBlur(hsv, (5, 5), 0)

        if self.need_recalibrate or self.baseline_hsv is None or self.baseline_hsv.shape != hsv_blur.shape:
            self.baseline_hsv = hsv_blur.copy()
            self.need_recalibrate = False
            return False, pts, 0.0

        diff = cv2.absdiff(hsv_blur, self.baseline_hsv)
        changed = ((diff[:, :, 0] > 18) | (diff[:, :, 1] > 45) | (diff[:, :, 2] > 45)) & (mask == 255)
        total_zone_pixels = np.count_nonzero(mask == 255)
        if total_zone_pixels == 0:
            return False, pts, 0.0

        occlusion_ratio = np.count_nonzero(changed) / float(total_zone_pixels)
        is_stepped = occlusion_ratio >= LINE_OCCLUSION_RATIO
        return is_stepped, pts, occlusion_ratio

    def run(self):
        src = int(self.source_url) if (self.source_type == "usb" and self.source_url.isdigit()) else self.source_url
        cap = cv2.VideoCapture(src)
        prev_time = time.time()

        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                channel_runtime[self.channel_code] = {
                    "online": False,
                    "fps": 0.0,
                    "frame_base64": channel_runtime.get(self.channel_code, {}).get("frame_base64", ""),
                    "occlusion_ratio": 0.0
                }
                time.sleep(1.0)
                cap.release()
                cap = cv2.VideoCapture(src)
                continue

            now_ts = time.time()
            fps = 1.0 / max(now_ts - prev_time, 0.001)
            prev_time = now_ts
            now_str = datetime.now().strftime("%H:%M:%S.%f")[:-4]
            h, w = frame.shape[:2]

            # 1. 偵測是否踩到終點線
            is_stepped, poly_pts, occ_ratio = self.check_finish_line_stepped(frame)

            # 2. YOLO 區域偵測 + RapidOCR 字元辨識
            display_frame = frame.copy()
            if poly_pts is not None:
                line_color = (0, 255, 255) if is_stepped else (255, 160, 0)
                cv2.polylines(display_frame, [poly_pts], isClosed=True, color=line_color, thickness=2)
                status_label = f"LINE STEPPED ({occ_ratio*100:.0f}%)" if is_stepped else f"LINE READY ({occ_ratio*100:.0f}%)"
                cv2.putText(display_frame, status_label, (poly_pts[0][0], max(poly_pts[0][1] - 8, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, line_color, 2)

            with inference_lock:
                # 若使用預設 yolov8n，僅偵測 class 0 (person)
                if use_custom_bib_model:
                    results = yolo_model.predict(frame, conf=DET_CONF_THRESHOLD, verbose=False)
                else:
                    results = yolo_model.predict(frame, conf=DET_CONF_THRESHOLD, classes=[0], verbose=False)

                for r in results:
                    if r.boxes is None:
                        continue
                    for box in r.boxes:
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(w, x2), min(h, y2)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        if use_custom_bib_model:
                            roi_x1, roi_y1, roi_x2, roi_y2 = x1, y1, x2, y2
                        else:
                            # Fallback 模式：針對人像框裁切胸前至腰部區域 (高度 20% ~ 68%)
                            bh = y2 - y1
                            bw = x2 - x1
                            roi_x1 = max(0, x1 + int(bw * 0.10))
                            roi_x2 = min(w, x2 - int(bw * 0.10))
                            roi_y1 = max(0, y1 + int(bh * 0.20))
                            roi_y2 = min(h, y1 + int(bh * 0.68))

                        if roi_x2 <= roi_x1 or roi_y2 <= roi_y1:
                            continue

                        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]
                        bib_text, ocr_conf = recognize_bib_from_roi(roi)

                        if bib_text:
                            cv2.rectangle(display_frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 255, 0), 2)
                            label = f"{bib_text} ({ocr_conf:.2f})"
                            cv2.putText(display_frame, label, (roi_x1, max(roi_y1 - 8, 20)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                            # 必須同時滿足：辨識到號碼牌 + 終點線被踩踏 + 超過冷卻時間
                            if is_stepped and (now_ts - self.last_triggered.get(bib_text, 0) > COOLDOWN_SEC):
                                self.last_triggered[bib_text] = now_ts
                                snap_b64 = encode_frame_base64(display_frame, width=480, quality=75)
                                self.record_finish(bib_text, ocr_conf, now_ts, now_str, snap_b64)
                        else:
                            cv2.rectangle(display_frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (0, 0, 255), 1)

            channel_runtime[self.channel_code] = {
                "online": True,
                "fps": round(fps, 1),
                "frame_base64": encode_frame_base64(display_frame, width=480, quality=65),
                "occlusion_ratio": round(occ_ratio * 100, 1)
            }

        cap.release()

    def record_finish(self, bib_number, conf, ts, time_str, img_b64):
        try:
            conn = get_db()
            cur = conn.cursor()
            cur.execute(
                "INSERT INTO detection_logs (channel_code, bib_number, confidence, timestamp, time_str, image_base64) VALUES (?, ?, ?, ?, ?, ?)",
                (self.channel_code, bib_number, round(conf, 3), ts, time_str, img_b64)
            )
            log_id = cur.lastrowid
            calculate_and_upsert_result(conn, bib_number, ts, time_str, log_id)
            conn.commit()
            conn.close()
            print(f"[{self.channel_code}] 壓線結算 -> 號碼牌 {bib_number} (信心度 {conf:.2f}) @ {time_str}")
        except Exception as e:
            print(f"[{self.channel_code}] 寫入成績失敗: {e}")


def sync_workers():
    for code, w in list(workers.items()):
        w.stop_event.set()
    workers.clear()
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

@app.route("/api/monitor/status", methods=["GET"])
def get_monitor_status():
    conn = get_db()
    channels = conn.execute("SELECT * FROM channels ORDER BY id ASC").fetchall()
    result = []

    for ch in channels:
        code = ch["channel_code"]
        rt = channel_runtime.get(code, {})
        latest_log = conn.execute("""
            SELECT d.*, r.class_name, r.name, r.gender, r.group_name
            FROM detection_logs d
            LEFT JOIN runners r ON d.bib_number = r.bib_number
            WHERE d.channel_code = ?
            ORDER BY d.id DESC LIMIT 1
        """, (code,)).fetchone()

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
            "latest_detection": dict(latest_log) if latest_log else None
        })

    conn.close()
    return jsonify(result)


@app.route("/api/monitor/logs/<channel_code>", methods=["GET"])
def get_channel_logs(channel_code):
    conn = get_db()
    rows = conn.execute("""
        SELECT d.id, d.channel_code, d.bib_number, d.confidence, d.timestamp, d.time_str, d.image_base64, d.is_corrected,
               r.class_name, r.name, r.gender, r.group_name
        FROM detection_logs d
        LEFT JOIN runners r ON d.bib_number = r.bib_number
        WHERE d.channel_code = ?
        ORDER BY d.id DESC LIMIT 50
    """, (channel_code,)).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/monitor/correct", methods=["POST"])
def correct_detection():
    data = request.json
    log_id = data.get("log_id")
    correct_bib = clean_bib_text(data.get("correct_bib_number", ""))

    if not correct_bib:
        return jsonify({"error": "請輸入正確號碼牌"}), 400

    conn = get_db()
    log = conn.execute("SELECT * FROM detection_logs WHERE id = ?", (log_id,)).fetchone()
    if not log:
        conn.close()
        return jsonify({"error": "找不到該筆影像紀錄"}), 404

    old_bib = log["bib_number"]
    conn.execute("DELETE FROM race_results WHERE bib_number = ? AND log_id = ?", (old_bib, log_id))
    conn.execute("UPDATE detection_logs SET bib_number = ?, is_corrected = 1 WHERE id = ?", (correct_bib, log_id))
    calculate_and_upsert_result(conn, correct_bib, log["timestamp"], log["time_str"], log_id)

    conn.commit()
    conn.close()
    return jsonify({"ok": True})


# ==================== 3. 參賽人員管理 API ====================

@app.route("/api/runners", methods=["GET", "POST"])
def manage_runners():
    conn = get_db()
    if request.method == "GET":
        rows = conn.execute("SELECT * FROM runners ORDER BY group_name, class_name, bib_number").fetchall()
        conn.close()
        return jsonify([dict(r) for r in rows])

    data = request.json
    bib = clean_bib_text(data.get("bib_number", ""))
    conn.execute("""
        INSERT OR REPLACE INTO runners (bib_number, class_name, name, gender, group_name)
        VALUES (?, ?, ?, ?, ?)
    """, (bib, data["class_name"], data["name"], data["gender"], data["group_name"]))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/runners/delete", methods=["POST"])
def delete_runners():
    ids = request.json.get("bib_numbers", [])
    conn = get_db()
    for bid in ids:
        conn.execute("DELETE FROM runners WHERE bib_number = ?", (bid,))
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
        raw_bib = row.get("號碼牌") or row.get("學號") or ""
        bib = clean_bib_text(raw_bib)
        if not bib:
            continue
        conn.execute("""
            INSERT OR REPLACE INTO runners (bib_number, class_name, name, gender, group_name)
            VALUES (?, ?, ?, ?, ?)
        """, (
            bib,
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
    rows = conn.execute("SELECT * FROM runners ORDER BY group_name, class_name, bib_number").fetchall()
    conn.close()

    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow(["號碼牌", "班級", "姓名", "性別", "組別"])
    for r in rows:
        writer.writerow([r["bib_number"], r["class_name"], r["name"], r["gender"], r["group_name"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=runners_bib.csv"}
    )


# ==================== 4. 起跑設定 API ====================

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
            "start_str": info.get("start_str", "尚未起跑")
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
        "INSERT OR REPLACE INTO group_starts (group_name, start_time, start_str) VALUES (?, ?, ?)",
        (group_name, now_ts, now_str)
    )
    conn.commit()
    conn.close()
    return jsonify({"ok": True, "start_time": now_ts, "start_str": now_str})


# ==================== 5. 成績管理與審核 API ====================

@app.route("/api/results", methods=["GET"])
def get_results():
    conn = get_db()
    rows = conn.execute("""
        SELECT res.bib_number, res.finish_time, res.finish_str, res.duration_sec, res.duration_str, res.status, res.log_id,
               r.class_name, r.name, r.gender, r.group_name,
               d.image_base64, d.channel_code, d.confidence
        FROM race_results res
        JOIN runners r ON res.bib_number = r.bib_number
        LEFT JOIN detection_logs d ON res.log_id = d.id
        ORDER BY res.duration_sec ASC
    """).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@app.route("/api/results/approve", methods=["POST"])
def approve_result():
    bib_number = request.json.get("bib_number")
    conn = get_db()
    conn.execute("UPDATE race_results SET status = 'approved' WHERE bib_number = ?", (bib_number,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/results/reject", methods=["POST"])
def reject_result():
    bib_number = request.json.get("bib_number")
    conn = get_db()
    conn.execute("DELETE FROM race_results WHERE bib_number = ?", (bib_number,))
    conn.commit()
    conn.close()
    return jsonify({"ok": True})


@app.route("/api/results/batch_approve", methods=["POST"])
def batch_approve_results():
    ids = request.json.get("bib_numbers", [])
    if ids:
        conn = get_db()
        placeholders = ",".join("?" for _ in ids)
        conn.execute(f"UPDATE race_results SET status = 'approved' WHERE bib_number IN ({placeholders})", ids)
        conn.commit()
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/results/batch_reject", methods=["POST"])
def batch_reject_results():
    ids = request.json.get("bib_numbers", [])
    if ids:
        conn = get_db()
        placeholders = ",".join("?" for _ in ids)
        conn.execute(f"DELETE FROM race_results WHERE bib_number IN ({placeholders})", ids)
        conn.commit()
        conn.close()
    return jsonify({"ok": True})


@app.route("/api/results/export_csv", methods=["GET"])
def export_results_csv():
    conn = get_db()
    rows = conn.execute("""
        SELECT res.bib_number, r.class_name, r.name, r.gender, r.group_name, res.duration_str, res.status
        FROM race_results res
        JOIN runners r ON res.bib_number = r.bib_number
        WHERE res.status = 'approved'
        ORDER BY r.group_name, res.duration_sec ASC
    """).fetchall()
    conn.close()

    output = io.StringIO()
    output.write("\ufeff")
    writer = csv.writer(output)
    writer.writerow(["號碼牌", "班級", "姓名", "性別", "組別", "成績"])
    for r in rows:
        writer.writerow([r["bib_number"], r["class_name"], r["name"], r["gender"], r["group_name"], r["duration_str"]])

    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment;filename=race_results_bib.csv"}
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, threaded=True)