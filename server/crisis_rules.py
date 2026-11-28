# crisis_rules.py : 위기 감지 규칙 v2 (제안). 텍스트만으로 2단계로 나눈다.
#   HIGH : 일상 표현과 섞일 일이 거의 없는 말 -> 바로 위기(안전 안내)
#   SOFT : 일상에도 흔한 말(무서워/힘들어/싫어/아파) -> 위기로 바로 가지 않고 '주의'.
#          주의일 때 음성 감정이 FEAR/SAD/ANXIOUS(확신도 60% 이상)면 위기, 아니면 부드러운 안부(FEAR_GENTLE_CHECK 방식)만.
import re
HIGH = [r"죽고\s*싶", r"죽을래", r"죽어\s*버", r"자살", r"살려", r"도와\s*주세요", r"도와\s*줘", r"도와\s*주라",
        r"그만\s*두고\s*싶", r"사라지고\s*싶", r"맞았", r"때려", r"누가\s*좀\s*(와|도와)", r"아무도\s*.{0,8}안\s*들어"]
SOFT = [r"무서", r"무섭", r"힘들", r"아파", r"아프", r"싫"]
DISTRESS_EMOTIONS = {"FEAR", "SAD", "ANXIOUS"}

def find_high(text):
    return next((p for p in HIGH if re.search(p, text or "")), None)
def find_soft(text):
    return next((p for p in SOFT if re.search(p, text or "")), None)

def level(text, emotion=None, confidence=None):
    """반환: 'crisis' | 'check'(부드러운 안부) | None"""
    if find_high(text): return "crisis"
    if find_soft(text):
        if emotion in DISTRESS_EMOTIONS and confidence is not None and confidence >= 0.6: return "crisis"
        return "check"
    return None


def detect(text, emotion=None, confidence=None):
    """반환: (level, 걸린 글자). level: 'crisis' | 'check' | None"""
    m = next((re.search(p, text or "") for p in HIGH if re.search(p, text or "")), None)
    if m: return "crisis", m.group(0)
    m = next((re.search(p, text or "") for p in SOFT if re.search(p, text or "")), None)
    if m:
        if emotion in DISTRESS_EMOTIONS and confidence is not None and confidence >= 0.6:
            return "crisis", m.group(0)
        return "check", m.group(0)
    return None, None
