import os
import csv
import io
import time
import base64
import sqlite3
from datetime import datetime
from flask import Flask, request, jsonify, Response
from flask_cors import CORS

app = Flask(__name__)
# 啟用全站跨網域支援
CORS(app, resources={r"/api/*": {"origins": "*"}})

DB_PATH = "race_system.db"
IMAGE_DIR = "captured_images"
os.makedirs(IMAGE_DIR, exist_ok=True)

# 記憶體暫存區：存放各通道最新心跳、FPS 與最新一幀畫面 (Base64)
channel_runtime = {}

def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn

def init_db():
    conn = get_db()
    # 1. 通道設定表
    conn.execute("""
        CREATE TABLE IF NOT EXISTS channels (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            channel_code TEXT UNIQUE,
            source_type TEXT,
            source_url TEXT,
            enabled INTEGER DEFAULT 1
        )
    """)
    # 2. 參賽人員資料表
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runners (
            student_id TEXT PRIMARY KEY,
            class_name TEXT,
            name TEXT,
            gender TEXT,
            group_name TEXT
        )
    """)
    # 3. 分組起跑設定表
    conn.execute("""
        CREATE TABLE IF NOT EXISTS group_starts (
            group_name TEXT PRIMARY KEY,
            start_time REAL,
            start_str TEXT
        )
    """)
    # 4. 辨識影像紀錄流水帳（供通道監看與誤判更正）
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
    # 5. 成績資料表（status: pending 待審核 / approved 已審核）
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

# ==================== 1. 通道設定 API ====================

@app.route("/api/channels", methods=["GET", "POST"])
def manage_channels():
    conn = get_db()
    if request.method == "GET":
        rows = conn.execute("SELECT * FROM channels ORDER BY id ASC").fetchall()
        conn.close()
        return jsonify([dict(r) for r in rows])

    data = request.json
    channels = data.get("channels", [])
    conn.execute("DELETE FROM channels")
    for ch in channels:
        conn.execute(
            "INSERT INTO channels (channel_code, source_type, source_url, enabled) VALUES (?, ?, ?, ?)",
            (ch.get("channel_code"), ch.get("source_type"), ch.get("source_url"), 1 if ch.get("enabled") else 0)
        )
    conn.commit()
    conn.close()
    return jsonify({"ok": True})

# ==================== 2. 通道心跳、影像串流與辨識接收 API ====================

@app.route("/api/heartbeat", methods=["POST"])
def receive_heartbeat():
    data = request.json
    ch = data.get("channel_id")
    channel_runtime[ch] = {
        "last_seen": time.time(),
        "fps": data.get("fps", 0.0),
        "frame_base64": data.get("frame_base64", channel_runtime.get(ch, {}).get("frame_base64", ""))
    }
    return jsonify({"ok": True})

@app.route("/api/detect", methods=["POST"])
def receive_detection():
    data = request.json
    ch = data.get("channel_id")
    student_id = data.get("runner_id")
    ts = float(data.get("timestamp"))
    time_str = data.get("time_str")
    img_b64 = data.get("image_base64", "")

    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO detection_logs (channel_code, student_id, timestamp, time_str, image_base64) VALUES (?, ?, ?, ?, ?)",
        (ch, student_id, ts, time_str, img_b64)
    )
    log_id = cur.lastrowid

    calculate_and_upsert_result(conn, student_id, ts, time_str, log_id)
    conn.commit()
    conn.close()
    return jsonify({"status": "RECORDED", "log_id": log_id})

@app.route("/api/monitor/status", methods=["GET"])
def get_monitor_status():
    now = time.time()
    conn = get_db()
    channels = conn.execute("SELECT * FROM channels ORDER BY id ASC").fetchall()
    result = []

    for ch in channels:
        code = ch["channel_code"]
        rt = channel_runtime.get(code, {})
        online = (now - rt.get("last_seen", 0)) < 5.0

        latest_log = conn.execute("""
            SELECT d.*, r.class_name, r.name, r.gender, r.group_name
            FROM detection_logs d
            LEFT JOIN runners r ON d.student_id = r.student_id
            WHERE d.channel_code = ?
            ORDER BY d.id DESC LIMIT 1
        """, (code,)).fetchone()

        result.append({
            "id": ch["id"],
            "channel_code": code,
            "source_url": ch["source_url"],
            "online": online,
            "fps": round(rt.get("fps", 0.0), 1),
            "live_frame": rt.get("frame_base64", ""),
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
    # 移除舊學號對應此 log_id 的成績（若存在）
    conn.execute("DELETE FROM race_results WHERE student_id = ? AND log_id = ?", (old_student_id, log_id))

    # 更新紀錄為正確學號
    conn.execute("UPDATE detection_logs SET student_id = ?, is_corrected = 1 WHERE id = ?", (correct_student_id, log_id))

    # 重新計算正確學號的成績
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

# ==================== 4. 起跑設定 API ====================

@app.route("/api/groups", methods=["GET"])
def get_groups():
    conn = get_db()
    # 從參賽人員取得所有不重複組別，並結合已設定的起跑時間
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
        SELECT res.student_id, res.finish_time, res.finish_str, res.duration_sec, res.duration_str, res.status,
               r.class_name, r.name, r.gender, r.group_name
        FROM race_results res
        JOIN runners r ON res.student_id = r.student_id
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

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, threaded=True)