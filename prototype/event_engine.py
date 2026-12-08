import os
import cv2
import sqlite3
import numpy as np
from ultralytics import YOLO

VIDEO_PATH = r"test_videos\test_6_people.mp4"
DB_PATH = "security_events.db"
EVIDENCE_DIR = "evidence_crops"
CAMERA_ID = "Cam_01_Entrance"

os.makedirs(EVIDENCE_DIR, exist_ok=True)

def get_dominant_color_name(bgr_img):
    if bgr_img.size == 0:
        return "غير محدد"
    # التركيز على منتصف الجسم (الملابس) وتجاهل الأطراف والخلفية
    h, w, _ = bgr_img.shape
    center_crop = bgr_img[int(h*0.2):int(h*0.75), int(w*0.2):int(w*0.8)]
    if center_crop.size == 0:
        center_crop = bgr_img

    hsv = cv2.cvtColor(center_crop, cv2.COLOR_BGR2HSV)
    mean_h, mean_s, mean_v = cv2.mean(hsv)[:3]

    if mean_v < 65:
        return "داكن / أسود"
    if mean_s < 40 and mean_v > 170:
        return "فاتح / أبيض"
    if mean_s < 45:
        return "رمادي"

    if mean_h < 10 or mean_h > 165:
        return "أحمر"
    elif 10 <= mean_h < 25:
        return "برتقالي / بني"
    elif 25 <= mean_h < 35:
        return "أصفر"
    elif 35 <= mean_h < 85:
        return "أخضر"
    elif 85 <= mean_h < 135:
        return "أزرق"
    else:
        return "بنفسجي"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS person_events (
            track_id INTEGER PRIMARY KEY,
            camera_id TEXT,
            first_seen_sec REAL,
            last_seen_sec REAL,
            max_confidence REAL,
            clothing_color TEXT,
            evidence_image TEXT
        )
    ''')
    c.execute('DELETE FROM person_events')
    conn.commit()
    return conn

def main():
    conn = init_db()
    c = conn.cursor()

    model = YOLO("yolo11n.pt")
    cap = cv2.VideoCapture(VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0

    tracks_data = {}
    frame_idx = 0

    print("جاري تحليل الفيديو وتسجيل الأدلة في قاعدة البيانات...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        current_sec = round(frame_idx / fps, 2)

        results = model.track(
            frame,
            persist=True,
            classes=[0],
            tracker="botsort_reid.yaml",
            verbose=False
        )

        if results and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()
            confs = results[0].boxes.conf.cpu().tolist()

            for box, track_id, conf in zip(boxes, ids, confs):
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)

                person_crop = frame[y1:y2, x1:x2]

                if track_id not in tracks_data:
                    img_path = os.path.join(EVIDENCE_DIR, f"person_ID_{track_id}.jpg")
                    cv2.imwrite(img_path, person_crop)
                    color_name = get_dominant_color_name(person_crop)

                    tracks_data[track_id] = {
                        "first_seen": current_sec,
                        "last_seen": current_sec,
                        "max_conf": round(conf, 2),
                        "color": color_name,
                        "img_path": img_path
                    }
                else:
                    tracks_data[track_id]["last_seen"] = current_sec
                    # تحديث الصورة واللون إذا ظهر الشخص بوضوح أكبر
                    if conf > tracks_data[track_id]["max_conf"]:
                        tracks_data[track_id]["max_conf"] = round(conf, 2)
                        cv2.imwrite(tracks_data[track_id]["img_path"], person_crop)
                        tracks_data[track_id]["color"] = get_dominant_color_name(person_crop)

    cap.release()

    for t_id, data in tracks_data.items():
        c.execute('''
            INSERT INTO person_events (track_id, camera_id, first_seen_sec, last_seen_sec, max_confidence, clothing_color, evidence_image)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        ''', (t_id, CAMERA_ID, data["first_seen"], data["last_seen"], data["max_conf"], data["color"], data["img_path"]))

    conn.commit()

    print("\n" + "="*70)
    print("سجل الأحداث المسجل في قاعدة البيانات (SQLite):")
    print("="*70)
    for row in c.execute("SELECT * FROM person_events ORDER BY first_seen_sec"):
        print(f"ID: {row[0]} | الكاميرا: {row[1]} | من: {row[2]}ث إلى: {row[3]}ث | الثقة: {row[4]} | اللون: {row[5]} | الدليل: {row[6]}")
    print("="*70)
    conn.close()

if __name__ == "__main__":
    main()
