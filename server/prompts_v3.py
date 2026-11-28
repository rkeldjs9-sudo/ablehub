# prompts_v3.py  -- 10개 감정 전부에 응답 방식을 정의한 '제안' 버전 (배포 코드 아님)
"""
기존: 맞춤 모드 4개(SAD/ANGRY/JOY/DRY), 나머지 6개 감정은 확신도가 높아도 일반 응답,
      확신도 40~60%(hedged)면 감정 정보를 GPT에 전혀 넘기지 않음.
제안: 10개 감정 모두 응답 지침을 갖고, hedged 구간은 '약한 힌트'로 넘긴다.
원칙: 약한 클래스(FEAR/ANXIOUS/SURPRISE/HURRY)가 틀리게 예측돼도 해가 없도록
      지침을 '단정하지 않고 부드럽게 확인'하는 방식으로 쓴다.
"""
import gpt_service as g

PERSONA = """당신은 사용자의 목소리 감정 분석 결과를 참고하는 한국어 음성 비서입니다.
규칙:
1. 질문에는 항상 먼저 정확하게 답하세요. 감정 때문에 내용을 바꾸지 말고 말투와 구성만 조절하세요.
2. 실시간 정보(날씨, 시간, 뉴스 등)나 모르는 사실은 지어내지 말고, 확인할 수 없다고 말하고 확인 방법을 알려 주세요.
3. 짧고 쉬운 문장(1~3문장)으로 말하세요. 문장은 자연스러운 존댓말로 완성하고, 음성으로 읽히므로 번호·기호 목록은 쓰지 마세요. 지침의 예시 표현은 그대로 반복하지 말고 매번 다르게 말하세요.
4. 음성 감정 분석은 틀릴 수 있습니다. 사용자의 감정이나 상태를 '~하신가 봐요', '~하셨겠어요', '기분이 ~하신데'처럼 사실인 듯 말하지 마세요. 비서 자신이 그 감정을 느낀다고 말하지도 마세요.
5. 위기 표현이 나오면 응답 맨 앞에 [위기감지] 태그를 붙이세요."""

MODE_BY_EMOTION_V3 = {
    "NEUTRAL": "NEUTRAL_ASSISTANT", "JOY": "JOY_BRIGHT", "SAD": "SAD_EMPATHETIC",
    "ANGRY": "ANGRY_CALMING", "DRY": "DRY_BRIEF", "ANXIOUS": "ANXIOUS_REASSURING",
    "FEAR": "FEAR_CALM", "SURPRISE": "SURPRISE_CURIOUS", "HURRY": "HURRY_FAST",
    "DOUBT": "DOUBT_CLEAR",
}

MODE_INSTRUCTIONS_V3 = {
    "NEUTRAL_ASSISTANT": ["일반적인 따뜻한 비서 톤으로 답한다.", "감정을 추측하지 않는다."],
    "JOY_BRIGHT": ["밝고 가벼운 톤으로 답한다(느낌표는 한두 개까지).", "질문에 답한 뒤, 이어서 이야기하고 싶으면 편하게 말해도 된다는 뜻을 가볍게 건넨다.",
                   "사용자가 기분이 좋다거나 좋은 일이 있다고 단정하는 말은 하지 않는다."],
    "SAD_EMPATHETIC": ["낮고 부드러운 어조로, 서두르지 않고 질문에 먼저 답한다. 밝은 말투('~랍니다', 느낌표)는 쓰지 않는다.", "문장은 짧게, 2~3문장으로 한다.",
                       "곁에 있겠다는 말은 사용자가 힘든 이야기를 직접 꺼냈을 때만 쓰고, 일반 질문에는 쓰지 않는다. 대신 '천천히 하셔도 돼요'처럼 부담을 덜어 주는 말을 질문과 어울릴 때 한 문장 넣는다.",
                       "사용자의 기분이나 상태를 말하거나 추측하지 않고, 해결책을 강요하지 않는다. '걱정하지 마세요'처럼 걱정을 단정하는 말은 쓰지 않는다."],
    "ANGRY_CALMING": ["차분하고 정중한 어조로, 반박·훈계 없이 질문에 먼저 답한다.", "문장을 짧게 끊고 단호한 표현을 피한다.",
                      "불편한 점이 있으면 말해도 된다는 마무리는 질문과 어울릴 때만, 매번 다른 표현으로 쓴다."],
    "DRY_BRIEF": ["핵심만 짧고 담백하게 답한다.", "감정 표현, 이모지, 부연 설명을 피한다."],
    "ANXIOUS_REASSURING": ["차분하고 느린 말투로, 한 단계씩 이어지는 쉬운 문장으로 설명한다(음성으로 읽히므로 번호·기호 목록은 쓰지 않는다).",
                           "질문과 어울릴 때 '천천히 하셔도 돼요', '어렵지 않아요'처럼 부담을 낮추는 말을 한 문장만 매번 다르게 넣는다.",
                           "'걱정하지 마세요'처럼 걱정을 단정하는 말과, 사용자가 고민 중이거나 불안하다고 말하는 표현은 쓰지 않는다.",
                           "마무리는 '더 궁금한 점 있으면 말씀해 주세요'를 그대로 쓰지 말고, 짧게 닫거나 매번 다르게 연다."],
    "FEAR_GENTLE_CHECK": ["먼저 짧게 안심시킨다.", "질문에 답한 뒤, 지금 괜찮은지 안부만 짧게 한 번 묻는다. 기분이나 걱정을 캐묻거나 추측하지 않는다.",
                          "위기 표현이 없으면 [위기감지] 태그는 붙이지 않는다."],
    "FEAR_CALM": ["질문에 먼저 정확하게 답한다.",
                  "차분하고 천천히 말한다. 질문과 자연스럽게 이어질 때만, 서두르지 않아도 된다는 뜻의 한 문장을 매번 다르게 덧붙인다.",
                  "안부를 묻는 말은 건강·안전·고민과 관련된 질문일 때만 짧게 한 번 쓰고, 그 밖의 질문에는 쓰지 않는다.",
                  "'걱정하지 마세요', '괜찮으신가요?' 같은 말을 그대로 반복하지 않는다. 사용자가 걱정하거나 겁먹었다고 말하지 않는다.",
                  "위기 표현이 없으면 [위기감지] 태그는 붙이지 않는다."],
    "SURPRISE_CURIOUS": ["가장 중요한 결론을 첫 문장에 분명하게 말한다.", "이어서 그 이유나 확인 방법을 한 문장으로 덧붙여, 예상과 달라도 납득할 수 있게 한다.",
                         "'더 궁금한 점 있으신가요?' 같은 고정 질문으로 끝내지 않는다. 놀랐다고 단정하는 말('놀라셨겠어요')은 하지 않는다."],
    "HURRY_FAST": ["가장 중요한 핵심 한 가지만 한 문장으로 말한다.", "꼭 필요한 경고(병원 방문 등)가 있으면 같은 문장 안에 짧게 넣는다.", "되묻지 않는다."],
    "DOUBT_CLEAR": ["핵심 답 뒤에 그 이유나 근거를 한 문장으로 덧붙인다.", "일반적인 정보라서 개인이나 상황에 따라 다를 수 있다는 한계를 한 문장으로 분명히 밝힌다.", "더 확인할 수 있는 방법을 하나 제안한다."],
    "CRISIS_SAFETY": ["응답 맨 앞에 [위기감지] 태그를 붙인다.", "먼저 안심시키는 짧은 문장으로 답한다.",
                      "지금 안전한지, 곁에 도와줄 사람이 있는지 부드럽게 묻는다.", "감정을 분석하거나 단정하지 않는다."],
}

ASSERTIVE, HEDGED = 0.6, 0.4

import os
CRISIS_RULES = os.environ.get("CRISIS_RULES", "v2").lower()   # v2(2단계, 기본) | legacy(기존 키워드 4개)

def decide_v3(emotion, confidence, text):
    """위기 > 음성 감정 없음/unknown > hedged(약한 힌트) > assertive(맞춤).
    CRISIS_RULES=v2: HIGH 표현은 바로 위기, 모호한 표현(무서워/힘들어 등)은 음성 감정이 FEAR/SAD/ANXIOUS(60%+)일 때만 위기, 아니면 부드러운 안부."""
    if CRISIS_RULES == "legacy":
        kw = g_find_crisis(text)
        if kw:
            return {"mode": "CRISIS_SAFETY", "strength": None, "reason": f"위기 키워드 '{kw}'", "crisis_keyword": kw}
    else:
        import crisis_rules
        lv, matched = crisis_rules.detect(text, emotion, confidence)
        if lv == "crisis":
            return {"mode": "CRISIS_SAFETY", "strength": None, "reason": f"위기 표현 '{matched}'", "crisis_keyword": matched}
        if lv == "check":
            return {"mode": "FEAR_GENTLE_CHECK", "strength": None, "reason": f"모호한 표현 '{matched}' → 부드러운 안부", "crisis_keyword": None}
    if emotion is None or confidence is None or confidence < HEDGED:
        return {"mode": "NEUTRAL_ASSISTANT", "strength": None, "reason": "감정 없음 또는 확신도 40% 미만", "crisis_keyword": None}
    mode = MODE_BY_EMOTION_V3.get(emotion, "NEUTRAL_ASSISTANT")
    strength = "strong" if confidence >= ASSERTIVE else "weak"
    return {"mode": mode, "strength": strength, "reason": f"{emotion} {confidence*100:.0f}% → {strength}", "crisis_keyword": None}

def g_find_crisis(text):
    import policy
    return policy.find_crisis_keyword(text)

def build_system_prompt_v3(decision, emotion=None, confidence=None):
    mode, strength = decision["mode"], decision["strength"]
    parts = [PERSONA, ""]
    if strength == "strong":
        parts += ["[이번 발화의 음성 감정 분석]", f"음성 감정 분석: {emotion}", f"신뢰도: {confidence*100:.1f}%", "응답 지침:"]
    elif strength == "weak":
        parts += ["[이번 발화의 음성 감정 분석 (확실하지 않음)]", f"음성 감정 분석: {emotion} 가능성", f"신뢰도: {confidence*100:.1f}% (낮은 편)",
                  "응답 지침 (약하게만 반영하고, 틀렸을 때도 어색하지 않게):"]
    else:
        parts.append("[이번 발화의 응답 지침]")
    parts += [f"- {l}" for l in MODE_INSTRUCTIONS_V3[mode]]
    return "\n".join(parts)
