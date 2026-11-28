# gpt_service.py  (v2-converse)
"""
OpenAI 호출. API 키는 같은 폴더의 .env 파일(OPENAI_API_KEY)에서만 읽는다.
React 앱에는 키가 없다.
"""
import json
import os
import re

import httpx
from dotenv import load_dotenv

# .env는 이 파일과 같은 폴더에서 읽는다 (실행 위치와 무관). 메모장이 붙이는 BOM도 처리한다.
_ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(_ENV_PATH, encoding="utf-8-sig")

# ---------------------------------------------------------------
# 설정값
# ---------------------------------------------------------------
OPENAI_MODEL = "gpt-4o"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
TIMEOUT_SECONDS = 30
MAX_HISTORY_MESSAGES = 20   # 앱이 보낸 이전 대화 중 최근 몇 개만 쓸지
MAX_CONTENT_CHARS = 1000    # 메시지 하나당 최대 글자 수

CRISIS_TAG = "[위기감지]"

# 테스트에서 가짜 OpenAI로 바꿔 끼우는 용도 (평소에는 None)
_TRANSPORT = None

# 기존 앱(App.js)의 시스템 프롬프트 5규칙 그대로
SYSTEM_PROMPT = """당신은 지적장애인을 위한 전담 AI 비서입니다.
규칙:
1. 항상 짧고 쉬운 문장으로 말하세요 (1~2문장)
2. 따뜻하고 친근하게 대화하세요
3. 이모지를 적절히 사용하세요
4. "무서워", "싫어", "도와줘", "힘들어" 같은 말이 나오면 응답 맨 앞에 [위기감지] 태그를 붙이세요
5. 칭찬과 격려를 자주 해주세요"""

# 모드별 지침 (이번 발화의 시스템 프롬프트에 덧붙인다)
MODE_INSTRUCTIONS = {
    "CRISIS_SAFETY": [
        "응답 맨 앞에 반드시 [위기감지] 태그를 붙인다.",
        "먼저 안심시키는 짧고 따뜻한 문장으로 답한다.",
        "지금 안전한지, 곁에 도와줄 사람이 있는지 부드럽게 묻는다.",
        "감정을 분석하거나 단정하지 않는다.",
    ],
    "SAD_EMPATHETIC": [
        "사용자의 감정을 먼저 인정한다.",
        "공감과 위로를 우선한다.",
        "해결책을 바로 강요하지 않는다.",
        "자연스럽게 추가 이야기를 할 수 있도록 한다.",
    ],
    "ANGRY_CALMING": [
        "사용자의 화난 감정을 먼저 인정한다.",
        "차분하고 부드러운 톤으로 무슨 일이 있었는지 묻는다.",
        "반박하거나 훈계하지 않는다.",
    ],
    "JOY_BRIGHT": [
        "함께 기뻐하는 밝고 따뜻한 톤으로 맞장구친다.",
        "무슨 좋은 일인지 궁금해하며 물어본다.",
    ],
    "DRY_BRIEF": [
        "짧고 담백하게 답한다.",
        "과한 감정 표현이나 장황한 설명을 피한다.",
    ],
    "NEUTRAL_ASSISTANT": [
        "사용자의 감정을 추측하거나 단정하지 않는다.",
        "일반적인 따뜻한 비서 톤으로 답한다.",
    ],
}

# 음성 감정 분석 결과(감정, 신뢰도)를 GPT에 알려주는 모드. 그 외 모드(중립, 위기)에는 감정을 넘기지 않는다.
EMOTION_AWARE_MODES = {"SAD_EMPATHETIC", "ANGRY_CALMING", "JOY_BRIGHT", "DRY_BRIEF"}


class GptError(Exception):
    """GPT 호출 실패(키 없음, 네트워크, OpenAI 오류 등). 메시지에 키는 들어가지 않는다."""


def get_api_key():
    key = os.getenv("OPENAI_API_KEY", "").strip().strip('"').strip("'")
    # 비었거나 한글 자리표시 문구가 그대로 있으면 '없음'으로 본다
    if not key or not key.isascii():
        return None
    return key


def key_loaded():
    return get_api_key() is not None


def _redact(text):
    """OpenAI 오류 문구에 섞여 올 수 있는 키 조각(sk-...)을 지운다."""
    return re.sub(r"sk-[A-Za-z0-9_\-\*\.]+", "sk-***", text or "")


def sanitize_history(raw):
    """
    앱이 보낸 이전 대화를 안전하게 정리한다.
    user/assistant 메시지만 남기고(system 등 다른 역할은 버림), 길이를 제한한다.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except Exception:
            return []
    if not isinstance(raw, list):
        return []
    cleaned = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str):
            continue
        content = content.strip()
        if not content:
            continue
        cleaned.append({"role": role, "content": content[:MAX_CONTENT_CHARS]})
    return cleaned[-MAX_HISTORY_MESSAGES:]


def build_system_prompt(mode, emotion=None, confidence=None):
    lines = MODE_INSTRUCTIONS.get(mode, MODE_INSTRUCTIONS["NEUTRAL_ASSISTANT"])
    parts = [SYSTEM_PROMPT, ""]
    if mode in EMOTION_AWARE_MODES and emotion and confidence is not None:
        parts.append("[이번 발화의 음성 감정 분석]")
        parts.append(f"음성 감정 분석: {emotion}")
        parts.append(f"신뢰도: {confidence * 100:.1f}%")
        parts.append("응답 정책:")
    else:
        parts.append("[이번 발화의 응답 정책]")
    parts.extend(f"- {line}" for line in lines)
    return "\n".join(parts)


async def ask_gpt(system_prompt, history, user_text):
    key = get_api_key()
    if not key:
        raise GptError("OPENAI_API_KEY가 .env에 없어요. ablehub-model 폴더의 .env 파일에 새 키를 넣고 서버를 다시 켜세요.")

    messages = [{"role": "system", "content": system_prompt}, *history,
                {"role": "user", "content": user_text}]
    payload = {"model": OPENAI_MODEL, "messages": messages}

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS, transport=_TRANSPORT) as client:
            resp = await client.post(OPENAI_URL, headers={"Authorization": f"Bearer {key}"}, json=payload)
    except httpx.TimeoutException:
        raise GptError("OpenAI 응답 시간이 초과됐어요.")
    except httpx.HTTPError as e:
        raise GptError(f"OpenAI에 연결하지 못했어요 ({type(e).__name__}).")

    if resp.status_code != 200:
        detail = ""
        try:
            detail = resp.json().get("error", {}).get("message", "")
        except Exception:
            pass
        raise GptError(f"OpenAI 오류 {resp.status_code}: {_redact(detail)[:200]}")

    try:
        return resp.json()["choices"][0]["message"]["content"]
    except Exception:
        raise GptError("OpenAI 응답 형식이 예상과 달라요.")
