import os
import cv2
import numpy as np
import pickle
import json
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from insightface.app import FaceAnalysis
from google.cloud import storage

# ==========================================
# 🔑 (สำคัญ) ตั้งค่าไฟล์กุญแจ Google Cloud
# ==========================================
# os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "key.json"

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BUCKET_NAME = "my-face-cuopen"
BASE_URL = f"https://storage.googleapis.com/{BUCKET_NAME}/"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# 2. โหลดโมเดล AI และฐานข้อมูล
# ==========================================
print("⏳ กำลังโหลดโมเดล AI (Buffalo_L)...")
face_app = FaceAnalysis(name='buffalo_l')
face_app.prepare(ctx_id=-1, det_size=(640, 640))

# --- โหลด Vector รูปภาพ (แก้ไขให้ดึงซ้ำได้) ---
db_faces = []

def load_face_database():
    """ฟังก์ชันสำหรับดึงไฟล์ pkl จาก GCS มาอัปเดตใน RAM"""
    global db_faces
    print("\n☁️ กำลังพยายามโหลดสมุดหน้าเหลือง (face_index.pkl)...")
    try:
        client = storage.Client()
        bucket = client.bucket(BUCKET_NAME)
        blob = bucket.blob('face_index.pkl')
        db_faces = pickle.loads(blob.download_as_bytes())
        print(f"✅ โหลดข้อมูลใบหน้าสำเร็จ: {len(db_faces)} รายการ")
        return True
    except Exception as e:
        try:
            with open(os.path.join(BASE_DIR, 'face_index.pkl'), 'rb') as f:
                db_faces = pickle.load(f)
            print(f"✅ โหลดไฟล์ใบหน้าจากในเครื่องสำเร็จ: {len(db_faces)} รายการ")
            return True
        except:
            print("❌ ไม่พบไฟล์ face_index.pkl")
            db_faces = []
            return False

# เรียกใช้งาน 1 ครั้งตอนเปิดรันเซิร์ฟเวอร์
load_face_database()


# --- 🌟 โหลดระบบข้อความลอยฟ้า (Global Messages) ---
global_messages = []
MSG_FILE = 'sky_messages.json'

print("☁️ กำลังพยายามโหลดข้อความลอยฟ้า...")
try:
    client = storage.Client()
    bucket = client.bucket(BUCKET_NAME)
    msg_blob = bucket.blob(MSG_FILE)
    if msg_blob.exists():
        global_messages = json.loads(msg_blob.download_as_string())
        print(f"✅ โหลดข้อความลอยฟ้าสำเร็จ: {len(global_messages)} ข้อความ\n")
except Exception as e:
    try:
        with open(os.path.join(BASE_DIR, MSG_FILE), 'r', encoding='utf-8') as f:
            global_messages = json.load(f)
        print(f"✅ โหลดข้อความลอยฟ้าจากในเครื่องสำเร็จ\n")
    except:
        global_messages = []

def save_messages_to_cloud():
    """ฟังก์ชันสำหรับเซฟข้อความอัปเดตขึ้น GCS"""
    try:
        client = storage.Client()
        bucket = client.bucket(BUCKET_NAME)
        blob = bucket.blob(MSG_FILE)
        blob.upload_from_string(json.dumps(global_messages), content_type="application/json")
    except Exception as e:
        # ถ้าพังให้เซฟลงเครื่องแทน
        with open(os.path.join(BASE_DIR, MSG_FILE), 'w', encoding='utf-8') as f:
            json.dump(global_messages, f, ensure_ascii=False)

# ฟังก์ชันคำนวณความเหมือน
def compute_similarity(emb1, emb2):
    return np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))

# ==========================================
# 3. API ข้อความลอยฟ้า
# ==========================================
class MessagePayload(BaseModel):
    html_content: str

@app.get("/messages")
async def get_messages():
    """ดึงข้อความทั้งหมดไปแสดงบนหน้าเว็บ"""
    return {"messages": global_messages}

@app.post("/messages")
async def add_message(payload: MessagePayload):
    """รับข้อความใหม่จากผู้ใช้ แล้วอัปเดตขึ้น GCS"""
    global global_messages
    global_messages.append(payload.html_content)
    
    # เก็บสูงสุด 100 ข้อความล่าสุด (กันไฟล์ใหญ่เกินไป)
    if len(global_messages) > 100:
        global_messages.pop(0)
        
    save_messages_to_cloud()
    return {"status": "success"}

# ==========================================
# 4. API รีโหลดฐานข้อมูลใบหน้า (ใหม่ 🌟)
# ==========================================
@app.get("/reload-faces")
async def reload_faces():
    """ใช้ยิง API นี้เพื่อบอกให้เซิร์ฟเวอร์ดึงไฟล์ pkl ล่าสุดจาก GCS"""
    success = load_face_database()
    if success:
        return {"status": "success", "message": f"อัปเดตฐานข้อมูลสำเร็จ ตอนนี้มี {len(db_faces)} ใบหน้า"}
    else:
        return {"status": "error", "message": "ไม่สามารถโหลดฐานข้อมูลใหม่ได้"}

# ==========================================
# 5. API ค้นหาใบหน้า
# ==========================================
@app.post("/search")
async def search_face(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if img is None: return {"matches": []}

    faces = face_app.get(img)
    if not faces: return {"matches": []}

    faces = sorted(faces, key=lambda x: (x.bbox[2]-x.bbox[0])*(x.bbox[3]-x.bbox[1]), reverse=True)
    query_emb = faces[0].normed_embedding

    matches = []
    threshold = 0.40

    for db_face in db_faces:
        # --- 🌟 เพิ่มบรรทัดนี้: ข้ามรูปที่ไม่มีคีย์ embedding ไปซะ ---
        if 'embedding' not in db_face:
            continue
        # ---------------------------------------------------

        sim = compute_similarity(query_emb, db_face['embedding'])
        if sim > threshold:
            matches.append({
                "image": BASE_URL + db_face['gcs_web_path'],  
                "original": BASE_URL + db_face['gcs_original_path'], 
                "bbox": BASE_URL + db_face['gcs_bbox_path'],
                "drive_link": db_face.get('drive_link', ''), # ใช้ .get() เผื่อรูปไหนไม่มีลิงก์จะได้ไม่พัง
                "score": float(sim)
            })

    matches = sorted(matches, key=lambda x: x['score'], reverse=True)
    return {"matches": matches}