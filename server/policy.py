# policy.py  (v2-converse)
"""
응답 정책: CNN 감정 + 확신도 + 발화 텍스트  ->  response_mode 결정

모델이나 OpenAI 없이 단독으로 테스트할 수 있는 순수 로직이다.

※ 아래 상수들은 검증된 최종값이 아니라 '초기 설정값'이다.
   값을 바꾸려면 이 파일의 상수만 고치고 서버를 다시 켜면 된다.
"""

# ---------------------------------------------------------------
# 조정 가능한 설정값
# ---------------------------------------------------------------

# 감정별 등급: 성우 Test 데이터에서 Baseline CNN의 감정별 F1 기준
#   A: F1 0.5 이상 / B: 0.4 이상 0.5 미만 / C: 0.4 미만
GRADE_BY_EMOTION = {
    "NEUTRAL": "A", "SAD": "A",
    "DRY": "B", "ANGRY": "B", "JOY": "B",
    "DOUBT": "C", "ANXIOUS": "C", "SURPRISE": "C", "HURRY": "C", "FEAR": "C",
}

# 등급별 '감정 맞춤 응답'으로 가는 최소 확신도 (이상일 때 적용).
# C등급은 기준값이 없다 = 확신도가 아무리 높아도 항상 중립 응답.
THRESHOLD_BY_GRADE = {"A": 0.70, "B": 0.85}

# 감정 맞춤 응답 모드. 여기에 없는 감정(NEUTRAL 등)은 맞춤 모드가 없다.
MODE_BY_EMOTION = {
    "SAD": "SAD_EMPATHETIC",
    "ANGRY": "ANGRY_CALMING",
    "JOY": "JOY_BRIGHT",
    "DRY": "DRY_BRIEF",
}

NEUTRAL_MODE = "NEUTRAL_ASSISTANT"
CRISIS_MODE = "CRISIS_SAFETY"

# 위기 키워드: 기존 앱의 안전 규칙과 같은 4개. 글자 그대로 포함되는지만 확인한다.
# (넓히거나 활용형을 추가하지 않았다. 필요하면 여기에서 조정)
CRISIS_KEYWORDS = ["무서워", "싫어", "도와줘", "힘들어"]


# ---------------------------------------------------------------
# 로직
# ---------------------------------------------------------------

def find_crisis_keyword(text):
    """텍스트에 위기 키워드가 있으면 그 키워드를, 없으면 None을 돌려준다."""
    if not text:
        return None
    for kw in CRISIS_KEYWORDS:
        if kw in text:
            return kw
    return None


def _pct(x):
    return f"{x * 100:.1f}%"


def _result(mode, grade, threshold, applied, reason, crisis_keyword):
    return {
        "response_mode": mode,
        "grade": grade,
        "threshold": threshold,
        "applied": applied,
        "reason": reason,
        "crisis_keyword": crisis_keyword,
    }


def decide(emotion, confidence, text):
    """
    emotion: CNN이 예측한 감정(없으면 None: 타이핑이거나 분석 실패)
    confidence: 0~1 확신도(없으면 None)
    text: 사용자 발화(STT 또는 타이핑)

    반환: response_mode / grade / threshold / applied / reason / crisis_keyword
      applied = CNN 감정이 응답 모드에 실제로 반영되었는지
    우선순위: 위기 키워드 > 음성 감정 없음 > C등급 > 확신도 미달 > 감정 맞춤
    """
    grade = GRADE_BY_EMOTION.get(emotion, "C") if emotion else None
    threshold = THRESHOLD_BY_GRADE.get(grade) if grade else None

    kw = find_crisis_keyword(text)
    if kw:
        return _result(CRISIS_MODE, grade, threshold, False,
                       f"위기 키워드 '{kw}' 감지 → 감정 정책보다 안전 규칙 우선", kw)

    if emotion is None or confidence is None:
        return _result(NEUTRAL_MODE, None, None, False,
                       "음성 감정 없음(타이핑이거나 분석 실패) → 중립 응답", None)

    if threshold is None:  # C등급
        return _result(NEUTRAL_MODE, grade, None, False,
                       f"{emotion}는 {grade}등급 → 확신도({_pct(confidence)})와 무관하게 중립 응답", None)

    if confidence < threshold:
        return _result(NEUTRAL_MODE, grade, threshold, False,
                       f"{emotion}는 {grade}등급, 확신도 {_pct(confidence)} < 기준 {_pct(threshold)} → 중립 응답", None)

    mode = MODE_BY_EMOTION.get(emotion)
    if mode:
        return _result(mode, grade, threshold, True,
                       f"{emotion}는 {grade}등급, 확신도 {_pct(confidence)} ≥ 기준 {_pct(threshold)} → 감정 맞춤 응답", None)

    return _result(NEUTRAL_MODE, grade, threshold, False,
                   f"{emotion}는 {grade}등급, 확신도 {_pct(confidence)} ≥ 기준 {_pct(threshold)} → 일반 비서 응답(맞춤 모드 없음)", None)
