# server_v4.py  (v4: 응답 정책 v3 = 10개 감정 전부 응답 지침 + 약한 힌트)
# server_v3.py 에서 POLICY=v3(기본) 분기만 추가. POLICY=tier 로 켜면 server_v3 와 같은 동작(되돌리기용).
# server.py(v2-converse)의 /converse 흐름은 그대로 두고, 감정 분석을 SE-CNN(inference_cnn)에서
# XLS-R 모델(emotion_infer + deploy_model.npz)로 바꾼 서버. gpt_service.py, policy.py 는 수정 없이 그대로 쓴다.
#
# 실행 (cmd, ablehub-model 폴더):  py -m uvicorn server_v3:app --host 0.0.0.0 --port 8000
# 필요한 파일: emotion_infer.py(수정본), deploy_model.npz, policy.py, gpt_service.py, .env(OPENAI_API_KEY)
# 선택 환경변수:  POLICY=tier(기본, 확신도 3단계) | legacy(기존 등급별 기준, 감정 이름이 같아 그대로 동작)
#                 PROFILE_PATH=user_profiles.json   SHORT_SEC=4 (짧은 발화 수준을 한 단계 낮춤, 기본 꺼짐)
#                 DEBUG_SAVE=1 (받은 녹음을 debug_audio 폴더에 보관, 시험용)
import json
import os
import tempfile
import threading
from typing import Optional

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware

HERE = os.path.dirname(os.path.abspath(__file__))
import sys
sys.path.insert(0, HERE)

import gpt_service
import policy
import prompts_v3
from emotion_infer import EmotionModel, UserProfile, MIN_USER_UTTS

MODEL_PATH = os.path.join(HERE, "deploy_model.npz")
PROFILE_PATH = os.environ.get("PROFILE_PATH", os.path.join(HERE, "user_profiles.json"))
USE_WINDOWS = os.environ.get('WINDOW_MODE', '').lower() == 'multi'   # multi: 3초 뒤쪽 구간도 합침 (기본 꺼짐)
POLICY_MODE = os.environ.get("POLICY", "v3").lower()   # v3(기본) | tier | legacy
SHORT_SEC = float(os.environ["SHORT_SEC"]) if os.environ.get("SHORT_SEC") else None

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---------------------------------------------------------------- 모델과 사용자 평균 저장소
_model = None
_model_lock = threading.Lock()      # XLS-R 추론은 한 번에 하나씩 (CPU 사용량과 메모리 보호)
_prof_lock = threading.Lock()
_profiles = {}                      # user_id -> UserProfile.to_dict()


def get_model():
    global _model
    if _model is None:
        _model = EmotionModel(MODEL_PATH, threads=4)
    return _model


def _load_profiles():
    global _profiles
    try:
        with open(PROFILE_PATH, encoding="utf-8") as f:
            _profiles = json.load(f)
    except (OSError, ValueError):
        _profiles = {}


def _save_profiles():
    tmp = PROFILE_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(_profiles, f)
    os.replace(tmp, PROFILE_PATH)   # 쓰다 끊겨도 기존 파일이 깨지지 않게 교체 방식


_load_profiles()
print(f"[server_v3] 모델 {MODEL_PATH} | 정책 {POLICY_MODE} | 사용자 프로필 {len(_profiles)}명 | 정규화 시작 발화 수 {MIN_USER_UTTS}")


@app.on_event("startup")
def _warm():
    get_model()     # 서버 시작 때 XLS-R를 미리 올려 첫 요청이 느려지지 않게 한다
    print("[server_v3] 모델 로딩 완료")
    if gpt_service.key_loaded():
        print("[server_v3] OpenAI 키를 .env에서 불러왔어요 (값은 출력하지 않아요)")
    else:
        print("[server_v3] 경고: .env에 OPENAI_API_KEY가 없어요. /converse 는 GPT 답변을 만들지 못해요.")


# ---------------------------------------------------------------- 감정 분석
def _analyze_blocking(path, user_id):
    em = get_model()
    with _prof_lock:
        prof = UserProfile.from_dict(_profiles.get(user_id)) if user_id else None
    with _model_lock:
        res = em.analyze_file(path, profile=prof, use_windows=USE_WINDOWS, short_sec=SHORT_SEC)
    if user_id and res["valid"]:
        with _prof_lock:
            p = UserProfile.from_dict(_profiles.get(user_id))
            p.update(res["first_feat"])
            _profiles[user_id] = p.to_dict()
            _save_profiles()
        res["user_utts"] = p.n
    else:
        res["user_utts"] = prof.n if prof else 0
    res.pop("first_feat", None)
    return res


async def analyze_upload(file: UploadFile, user_id: str):
    content = await file.read()
    if not content:
        return None
    suffix = os.path.splitext(file.filename or "")[1].lower() or ".wav"   # 브라우저 녹음이 webm이면 그 확장자를 유지
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        res = await run_in_threadpool(_analyze_blocking, tmp_path, user_id)
        print(f"[server_v3] 분석 {res['label']} {res['confidence']:.2f} level={res['level']} used={res['used']} "
              f"길이 {res['audio_seconds']:.1f}s 처리 {res['seconds']:.2f}s valid={res['valid']}")
        if os.environ.get("DEBUG_SAVE"):        # 시험용: 받은 녹음을 보관해 직접 들어 보고 점검한다 (개인 음성이므로 점검 후 지울 것)
            import shutil, time
            os.makedirs(os.path.join(HERE, "debug_audio"), exist_ok=True)
            shutil.copy(tmp_path, os.path.join(HERE, "debug_audio", f"{time.strftime('%H%M%S')}_{res['label']}_{res['confidence']:.2f}{suffix}"))
        return res
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


# ---------------------------------------------------------------- 응답 정책
def decide(res, text):
    """res: analyze 결과(없으면 None). policy.decide 와 같은 모양의 dict 를 돌려준다."""
    emotion = res["label"] if res and res.get("valid") else None
    conf = res["confidence"] if emotion else None
    if POLICY_MODE == "v3":
        d = prompts_v3.decide_v3(emotion, conf, text)
        d_level = res["level"] if emotion else None
        r = policy._result(d["mode"], d_level, prompts_v3.HEDGED, d["strength"] is not None and d["mode"] != "NEUTRAL_ASSISTANT",
                           d["reason"], d["crisis_keyword"])
        r["strength"] = d["strength"]
        return r
    if POLICY_MODE == "legacy" or emotion is None:
        return policy.decide(emotion, conf, text)

    kw = policy.find_crisis_keyword(text)                       # 위기 키워드가 항상 먼저
    if kw:
        return policy._result(policy.CRISIS_MODE, None, None, False, f"위기 키워드 '{kw}' 감지 → 감정 정책보다 안전 규칙 우선", kw)
    level = res["level"]
    mode = policy.MODE_BY_EMOTION.get(emotion)
    if level == "assertive" and mode:
        return policy._result(mode, level, 0.6, True, f"{emotion}, 확신도 {conf * 100:.1f}% ≥ 60% → 감정 맞춤 응답", None)
    why = {"assertive": "맞춤 모드 없는 감정 → 일반 응답", "hedged": "확신도 40~60% → 감정 정보를 쓰지 않는 일반 응답",
           "unknown": "확신도 40% 미만 → 감정 정보 제외"}[level]
    return policy._result(policy.NEUTRAL_MODE, level, 0.6, False, f"{emotion}, {why}", None)


# ---------------------------------------------------------------- 엔드포인트
@app.get("/")
def root():
    return {"status": "감정 인식 서버(XLS-R) 실행 중", "model": "xlsr_mlp_ensemble", "policy": POLICY_MODE,
            "openai_key_loaded": gpt_service.key_loaded(), "users": len(_profiles)}


@app.post("/predict-emotion")
async def predict_emotion_endpoint(file: UploadFile = File(...), user_id: str = Form("")):
    try:
        res = await analyze_upload(file, user_id.strip())
        if res is None:
            return {"error": "빈 파일이에요."}
        return {"valid": res["valid"], "reason": res.get("reason"), "emotion": res["label"], "confidence": res["confidence"],
                "probabilities": res["probs"], "level": res["level"], "used": res["used"], "user_utts": res["user_utts"],
                "group": res.get("group5"), "group_confidence": res.get("group5_confidence"), "seconds": res["seconds"]}
    except Exception as e:
        return {"error": str(e)}


@app.post("/converse")
async def converse(
    text: str = Form(""),
    history: str = Form("[]"),
    user_id: str = Form(""),
    file: Optional[UploadFile] = File(None),
):
    """한 번의 발화 처리. 음성(file)이 있으면 XLS-R 감정/확신도 -> 위기 확인 + 응답 정책 -> GPT. user_id 가 있으면 사용자 정규화."""
    text = (text or "").strip()
    user_id = (user_id or "").strip()

    res = None
    emotion_error = None
    used_audio = False
    if file is not None:
        try:
            res = await analyze_upload(file, user_id)
            used_audio = res is not None
        except Exception as e:
            emotion_error = str(e)
    if res is not None and not res["valid"]:
        emotion_error = f"음성을 분석하지 않았어요({res['reason']})"

    decision = decide(res, text)
    emotion = res["label"] if res and res.get("valid") else None
    confidence = res["confidence"] if emotion else None

    reply = None
    gpt_error = None
    if not text:
        gpt_error = "발화 텍스트가 없어 GPT를 호출하지 않았어요."
    else:
        if POLICY_MODE == "v3":
            system_prompt = prompts_v3.build_system_prompt_v3(
                {"mode": decision["response_mode"], "strength": decision.get("strength")}, emotion, confidence)
        else:
            system_prompt = gpt_service.build_system_prompt(decision["response_mode"], emotion, confidence)
        try:
            reply = await gpt_service.ask_gpt(system_prompt, gpt_service.sanitize_history(history), text)
        except gpt_service.GptError as e:
            gpt_error = str(e)

    crisis_source = None
    if decision["crisis_keyword"]:
        crisis_source = "keyword"
        if reply is not None and not reply.lstrip().startswith(gpt_service.CRISIS_TAG):
            reply = f"{gpt_service.CRISIS_TAG} {reply}"
    elif reply is not None and gpt_service.CRISIS_TAG in reply:
        crisis_source = "gpt"

    ok = res is not None and res.get("valid")
    return {
        "text": text,
        "used_audio": used_audio,
        "emotion": emotion,
        "confidence": confidence,
        "probabilities": res["probs"] if ok else None,
        "level": res["level"] if res else None,
        "group": res.get("group5") if ok else None,
        "group_confidence": res.get("group5_confidence") if ok else None,
        "model_used": res["used"] if ok else None,          # nat(사용자 정규화) / base(콜드 스타트)
        "user_utts": res["user_utts"] if res else None,
        "n_windows": res.get("n_windows") if ok else None,
        "audio_seconds": res.get("audio_seconds") if ok else None,
        "window_mode": USE_WINDOWS,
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
