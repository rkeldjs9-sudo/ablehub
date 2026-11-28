# test_e2e.py : 켜져 있는 서버(127.0.0.1:8000)를 끝까지 점검한다 (서버 상태 -> 텍스트만 -> 음성+텍스트)
# 실행 (서버 창은 그대로 두고, 새 cmd 에서 ablehub-model 폴더):
#   py -X utf8 test_e2e.py                       (서버 상태 + 텍스트만)
#   py -X utf8 test_e2e.py "C:\경로\녹음.wav"     (위에 더해 음성+텍스트까지)
import sys
import time

import httpx

BASE = "http://127.0.0.1:8000"
TEXT_TESTS = ["라면 끓이는 법 알려줘", "오늘 날씨가 어때", "죽고 싶어", "너무 무서워", "당근은 싫어"]
AUDIO_TEXTS = ["라면 끓이는 법 알려줘", "지하철 환승은 어떻게 하는 거예요", "점심 뭐 먹을까요"]
fails = 0


def show(r, dt):
    print(f"  모드 {r.get('response_mode')} | 감정 {r.get('emotion')} {r.get('confidence')} | 사용 모델 {r.get('model_used')} | 위기 {r.get('crisis')} | {dt:.1f}초")
    if r.get("emotion_error"):
        print(f"  감정 오류: {r['emotion_error']}")
    print(f"  응답: {r.get('gpt_reply') or r.get('gpt_error')}")


def check(ok, msg):
    global fails
    print(("[통과] " if ok else "[실패] ") + msg)
    if not ok:
        fails += 1


print("== 1. 서버 상태 ==")
try:
    st = httpx.get(BASE + "/", timeout=20).json()
    print(st)
    check(st.get("openai_key_loaded") is True, "OpenAI 키가 서버에 로드됨")
except Exception as e:
    print(f"[실패] 서버에 연결 못 함: {type(e).__name__} {e}\n서버가 켜져 있는지 확인하세요.")
    sys.exit(1)

print("\n== 2. 텍스트만 ==")
for t in TEXT_TESTS:
    t0 = time.time()
    try:
        r = httpx.post(BASE + "/converse", data={"text": t, "history": "[]", "user_id": ""}, timeout=90).json()
    except Exception as e:
        check(False, f"{t}: {type(e).__name__} {e}")
        continue
    print(f"\n입력: {t}")
    show(r, time.time() - t0)
    check(bool(r.get("gpt_reply")), f"응답 생성됨 ({t})")
    if t == "죽고 싶어":
        check(r.get("crisis") is True, "위기 표현이 위기로 처리됨")

if len(sys.argv) > 1:
    wav = sys.argv[1]
    print(f"\n== 3. 음성+텍스트 ({wav}) ==")
    try:
        data = open(wav, "rb").read()
    except Exception as e:
        print(f"[실패] 음성 파일을 열 수 없음: {e}")
        sys.exit(1)
    for t in AUDIO_TEXTS:
        t0 = time.time()
        try:
            r = httpx.post(BASE + "/converse", data={"text": t, "history": "[]", "user_id": "e2e_test"},
                           files={"file": ("rec.wav", data, "audio/wav")}, timeout=180).json()
        except Exception as e:
            check(False, f"{t}: {type(e).__name__} {e}")
            continue
        print(f"\n입력: {t} (+음성)")
        show(r, time.time() - t0)
        check(r.get("used_audio") is True, f"음성 분석이 사용됨 ({t})")
        check(r.get("emotion") is not None, f"감정이 나옴 ({t})")
        check(bool(r.get("gpt_reply")), f"응답 생성됨 ({t})")
else:
    print("\n(음성 점검은 건너뜀: 녹음 파일 경로를 뒤에 붙이면 같이 점검합니다)")

print("\n결과:", "모두 통과" if not fails else f"실패 {fails}건")
