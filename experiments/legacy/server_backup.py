import os
import sys
import tempfile
import torch
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, r"C:\Users\PC_1\Desktop\ablehub-model")
from inference_cnn import predict_emotion, load_model

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 서버 시작 시 모델 미리 로딩
load_model()

@app.get("/")
def root():
    return {"status": "에이블허브 감정 인식 서버 실행 중"}

@app.post("/predict-emotion")
async def predict_emotion_endpoint(file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        result = predict_emotion(tmp_path)
        return {
            "emotion": result['predicted_emotion'],
            "confidence": result['confidence'],
            "probabilities": result['probabilities']
        }
    except Exception as e:
        return {"error": str(e)}
    finally:
        os.unlink(tmp_path)