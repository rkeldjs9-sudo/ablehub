# server.py  (v2-converse)
# 기존 /predict-emotion 은 그대로 두고, /converse(감정 분석 + 응답 정책 + GPT)를 추가했다.
import os
import sys
import json
import tempfile
from typing import Optional

import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware

sys.path.insert(0, r"C:\Users\PC_1\Desktop\ablehub-model")
from inference_cnn import predict_emotion, load_model
import policy
import gpt_service

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 서버 시작 시 모델 미리 로딩
load_model()

if gpt_service.key_loaded():
    print("[server] OpenAI 키를 .env에서 불러왔어요 (키 값은 출력하지 않아요)")
else:
    print("[server] 경고: .env에 OPENAI_API_KEY가 없어요. /converse 는 GPT 답변을 만들지 못해요.")


@app.get("/")
def root():
    return {
        "status": "에이블허브 감정 인식 서버 실행 중",
        "openai_key_loaded": gpt_service.key_loaded(),
    }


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


@app.post("/converse")
async def converse(
    text: str = Form(""),
    history: str = Form("[]"),
    file: Optional[UploadFile] = File(None),
):
    """
    한 번의 발화를 처리한다.
      file    : 음성(WAV). 없으면 타이핑 메시지로 보고 음성 감정은 쓰지 않는다.
      text    : STT 텍스트 또는 타이핑한 글
      history : 이전 대화 JSON [{"role": "user"|"assistant", "content": "..."}]
    흐름: (음성이 있으면) CNN 감정/확신도 -> 위기 확인 + 응답 정책 -> GPT -> 결과 반환
    """
    text = (text or "").strip()

    # 1) 음성이 있으면 CNN으로 감정과 확신도 계산
    emotion = confidence = probabilities = None
    emotion_error = None
    used_audio = False
    if file is not None:
        content = await file.read()
        if content:
            used_audio = True
            tmp_path = None
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                    tmp.write(content)
                    tmp_path = tmp.name
                r = predict_emotion(tmp_path)
                emotion = r["predicted_emotion"]
                confidence = r["confidence"]
                probabilities = r["probabilities"]
            except Exception as e:
                emotion_error = str(e)
            finally:
                if tmp_path and os.path.exists(tmp_path):
                    os.unlink(tmp_path)

    # 2) 응답 정책 결정 (위기 키워드가 있으면 안전 규칙이 최우선)
    decision = policy.decide(emotion, confidence, text)

    # 3) GPT 호출
    reply = None
    gpt_error = None
    if not text:
        gpt_error = "발화 텍스트가 없어 GPT를 호출하지 않았어요."
    else:
        system_prompt = gpt_service.build_system_prompt(decision["response_mode"], emotion, confidence)
        try:
            reply = await gpt_service.ask_gpt(system_prompt, gpt_service.sanitize_history(history), text)
        except gpt_service.GptError as e:
            gpt_error = str(e)

    # 4) 위기 여부: 서버 키워드 또는 GPT의 [위기감지] 태그
    crisis_source = None
    if decision["crisis_keyword"]:
        crisis_source = "keyword"
        if reply is not None and not reply.lstrip().startswith(gpt_service.CRISIS_TAG):
            reply = f"{gpt_service.CRISIS_TAG} {reply}"
    elif reply is not None and gpt_service.CRISIS_TAG in reply:
        crisis_source = "gpt"

    return {
        "text": text,
        "used_audio": used_audio,
        "emotion": emotion,
        "confidence": confidence,
        "probabilities": probabilities,
        "emotion_error": emotion_error,
        "grade": decision["grade"],
        "threshold": decision["threshold"],
        "applied": decision["applied"],
        "response_mode": decision["response_mode"],
        "reason": decision["reason"],
        "crisis": crisis_source is not None,
        "crisis_source": crisis_source,
        "gpt_reply": reply,
        "gpt_error": gpt_error,
    }
