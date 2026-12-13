import os
import re
import io
import csv
import base64
import pickle
import sqlite3
import threading
import cv2
import numpy as np
from flask import Flask, request, jsonify, Response
from flask_cors import CORS
from insightface.app import FaceAnalysis

app = Flask(__name__)
CORS(app, resources={r"/api/*": {"origins": "*"}})

DB_PATH = "race_system.db"
FACE_DB_PATH = "runners_db.pkl"
AVATAR_DIR = "face_avatars"
os.makedirs(AVATAR_DIR, exist_ok=True)

# 載入與 server.py 相同的人臉辨識模型
face_app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
face_app.prepare(ctx_id=0, det_size=(640, 640))
model_lock = threading.Lock()
file_lock = threading.Lock()


def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db():
    conn = get_db()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS runners (
            student_id TEXT PRIMARY KEY,
            class_name TEXT,
            name TEXT,
            gender TEXT,
            group_name TEXT
        )
    """)
    conn.commit()
    conn.close()


init_db()


def load_face_db():
    if not os.path.exists(FACE_DB_PATH):
        return {}
    with open(FACE_DB_PATH, "rb") as f:
        return pickle.load(f)


def save_face_db(db_dict):
    with file_lock:
        with open(FACE_DB_PATH, "wb") as f:
            pickle.dump(db_dict, f)


def extract_face_embedding_and_crop(img_bgr):
    """
    從 BGR 影像中偵測最大的人臉，回傳 (normed_embedding, 裁切後頭像BGR, 錯誤訊息)
    """
    if img_bgr is None or img_bgr.size == 0:
        return None, None, "無法讀取影像內容"

    with model_lock:
        faces = face_app.get(img_bgr)

    if not faces:
        return None, None, "畫面中未偵測到清晰人臉，請確認正面光線充足"

    # 若畫面中有多張人臉，選取面積最大者（主要受試者）
    best_face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))

    # 檢查人臉傾斜角度（若有 pose 資訊，避免過度側臉）
    if hasattr(best_face, "pose") and best_face.pose is not None:
        pitch, yaw, roll = best_face.pose
        if abs(yaw) > 35 or abs(pitch) > 35:
            return None, None, f"臉部角度過偏 (Yaw:{yaw:.0f}°, Pitch:{pitch:.0f}°)，請使用正面照"

    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = map(int, best_face.bbox)
    pad_w = int((x2 - x1) * 0.25)
    pad_h = int((y2 - y1) * 0.25)
    cx1 = max(0, x1 - pad_w)
    cy1 = max(0, y1 - pad_h)
    cx2 = min(w, x2 + pad_w)
    cy2 = min(h, y2 + pad_h)

    crop = img_bgr[cy1:cy2, cx1:cx2]
    if crop.size > 0:
        crop = cv2.resize(crop, (160, 160))

    return best_face.normed_embedding, crop, None


def get_avatar_base64(student_id):
    path = os.path.join(AVATAR_DIR, f"{student_id}.jpg")
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return "data:image/jpeg;base64," + base64.b64encode(f.read()).decode("utf-8")


# ==================== API 路由 ====================

@app.route("/api/dataset/list", methods=["GET"])
def list_dataset():
    conn = get_db()
    rows = conn.execute("SELECT * FROM runners ORDER BY group_name, class_name, student_id").fetchall()
    conn.close()

    face_db = load_face_db()
    result = []
    for r in rows:
        sid = r["student_id"]
        has_face = sid in face_db
        result.append({
            "student_id": sid,
            "class_name": r["class_name"] or "",
            "name": r["name"] or "",
            "gender": r["gender"] or "",
            "group_name": r["group_name"] or "",
            "has_face": has_face,
            "avatar_base64": get_avatar_base64(sid) if has_face else ""
        })

    # 若 runners_db.pkl 中有尚未建立文字資料的孤立特徵，也一併列出
    known_ids = {r["student_id"] for r in rows}
    for sid in face_db.keys():
        if sid not in known_ids:
            result.append({
                "student_id": sid,
                "class_name": "",
                "name": "(未填寫資料)",
                "gender": "",
                "group_name": "",
                "has_face": True,
                "avatar_base64": get_avatar_base64(sid)
            })

    return jsonify(result)


@app.route("/api/dataset/bind", methods=["POST"])
def bind_runner_face():
    """
    單筆新增或更新參賽者資料，並同時綁定正面照人臉特徵（支援檔案上傳或 Base64 拍照）
    """
    student_id = request.form.get("student_id", "").strip()
    class_name = request.form.get("class_name", "").strip()
    name = request.form.get("name", "").strip()
    gender = request.form.get("gender", "").strip()
    group_name = request.form.get("group_name", "").strip()
    image_b64 = request.form.get("image_base64", "").strip()

    if not student_id:
        return jsonify({"ok": False, "error": "學號為必填欄位"}), 400

    img_bgr = None
    if "photo" in request.files and request.files["photo"].filename != "":
        file_bytes = np.frombuffer(request.files["photo"].read(), np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    elif image_b64:
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        raw = base64.b64decode(image_b64)
        img_bgr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)

    conn = get_db()
    existing = conn.execute("SELECT * FROM runners WHERE student_id = ?", (student_id,)).fetchone()

    # 若未重新上傳照片，僅更新文字資料
    if img_bgr is None:
        if not existing:
            conn.close()
            return jsonify({"ok": False, "error": "初次建檔請提供正面照片"}), 400
        conn.execute("""
            UPDATE runners
            SET class_name = ?, name = ?, gender = ?, group_name = ?
            WHERE student_id = ?
        """, (
            class_name or existing["class_name"],
            name or existing["name"],
            gender or existing["gender"],
            group_name or existing["group_name"],
            student_id
        ))
        conn.commit()
        conn.close()
        return jsonify({"ok": True, "message": "已更新文字資料"})

    # 萃取人臉特徵
    emb, crop, err = extract_face_embedding_and_crop(img_bgr)
    if err:
        conn.close()
        return jsonify({"ok": False, "error": err}), 400

    # 寫入特徵檔與頭像
    face_db = load_face_db()
    face_db[student_id] = emb
    save_face_db(face_db)

    if crop is not None and crop.size > 0:
        cv2.imwrite(os.path.join(AVATAR_DIR, f"{student_id}.jpg"), crop)

    # 寫入或更新 SQLite 參賽者資料（保留既有欄位若本次留空）
    final_class = class_name if class_name else (existing["class_name"] if existing else "")
    final_name = name if name else (existing["name"] if existing else "")
    final_gender = gender if gender else (existing["gender"] if existing else "")
    final_group = group_name if group_name else (existing["group_name"] if existing else "")

    conn.execute("""
        INSERT OR REPLACE INTO runners (student_id, class_name, name, gender, group_name)
        VALUES (?, ?, ?, ?, ?)
    """, (student_id, final_class, final_name, final_gender, final_group))
    conn.commit()
    conn.close()

    return jsonify({"ok": True, "message": f"已完成 {student_id} {final_name} 人臉特徵綁定"})


@app.route("/api/dataset/batch_photos", methods=["POST"])
def batch_upload_photos():
    """
    批次上傳正面照，依檔名解析學號（例如：113001.jpg 或 113001_王小明.jpg）
    """
    files = request.files.getlist("photos")
    if not files:
        return jsonify({"ok": False, "error": "未選擇任何照片"}), 400

    face_db = load_face_db()
    conn = get_db()
    success_list = []
    failed_list = []

    for f in files:
        filename = os.path.basename(f.filename)
        stem = os.path.splitext(filename)[0].strip()
        # 支援 "學號" 或 "學號_姓名" 或 "學號-姓名" 格式
        parts = re.split(r"[_\-\s]+", stem, maxsplit=1)
        student_id = parts[0].strip()
        parsed_name = parts[1].strip() if len(parts) > 1 else ""

        if not student_id:
            failed_list.append({"file": filename, "reason": "無法從檔名解析學號"})
            continue

        file_bytes = np.frombuffer(f.read(), np.uint8)
        img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        emb, crop, err = extract_face_embedding_and_crop(img_bgr)

        if err:
            failed_list.append({"file": filename, "reason": err})
            continue

        face_db[student_id] = emb
        if crop is not None and crop.size > 0:
            cv2.imwrite(os.path.join(AVATAR_DIR, f"{student_id}.jpg"), crop)

        existing = conn.execute("SELECT * FROM runners WHERE student_id = ?", (student_id,)).fetchone()
        if existing:
            if parsed_name and not existing["name"]:
                conn.execute("UPDATE runners SET name = ? WHERE student_id = ?", (parsed_name, student_id))
        else:
            conn.execute("""
                INSERT INTO runners (student_id, class_name, name, gender, group_name)
                VALUES (?, '', ?, '', '')
            """, (student_id, parsed_name))

        success_list.append(student_id)

    save_face_db(face_db)
    conn.commit()
    conn.close()

    return jsonify({
        "ok": True,
        "success_count": len(success_list),
        "failed_count": len(failed_list),
        "failed_details": failed_list
    })


@app.route("/api/dataset/import_csv", methods=["POST"])
def import_runners_csv():
    if "file" not in request.files:
        return jsonify({"ok": False, "error": "未上傳 CSV 檔案"}), 400

    content = request.files["file"].stream.read().decode("utf-8-sig")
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


@app.route("/api/dataset/delete_face", methods=["POST"])
def delete_face_only():
    """僅移除人臉特徵，保留參賽者文字名冊"""
    student_id = request.json.get("student_id", "").strip()
    face_db = load_face_db()
    if student_id in face_db:
        del face_db[student_id]
        save_face_db(face_db)

    avatar_path = os.path.join(AVATAR_DIR, f"{student_id}.jpg")
    if os.path.exists(avatar_path):
        os.remove(avatar_path)

    return jsonify({"ok": True})


@app.route("/api/dataset/delete_runner", methods=["POST"])
def delete_runner_all():
    """同時刪除參賽者資料與人臉特徵"""
    student_id = request.json.get("student_id", "").strip()
    conn = get_db()
    conn.execute("DELETE FROM runners WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()

    face_db = load_face_db()
    if student_id in face_db:
        del face_db[student_id]
        save_face_db(face_db)

    avatar_path = os.path.join(AVATAR_DIR, f"{student_id}.jpg")
    if os.path.exists(avatar_path):
        os.remove(avatar_path)

    return jsonify({"ok": True})


@app.route("/api/dataset/export_pkl", methods=["GET"])
def export_pkl():
    if not os.path.exists(FACE_DB_PATH):
        save_face_db({})
    with open(FACE_DB_PATH, "rb") as f:
        data = f.read()
    return Response(
        data,
        mimetype="application/octet-stream",
        headers={"Content-Disposition": "attachment;filename=runners_db.pkl"}
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8001, threaded=True)