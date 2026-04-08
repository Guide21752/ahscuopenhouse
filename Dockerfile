# ใช้ Python Image ที่มีขนาดเหมาะสม
FROM python:3.10-slim

# เปลี่ยนจาก libgl1-mesa-glx เป็น libgl1
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ก๊อปปี้ไฟล์ requirements และลง library
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ก๊อปปี้โค้ดทั้งหมดเข้า Container
COPY . .

# กำหนด Port สำหรับ Cloud Run
ENV PORT 8080

# รัน uvicorn
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]