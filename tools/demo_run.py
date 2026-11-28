# demo_run.py : 시연 장면을 자동으로 실행해 보여 준다 (서버를 켠 상태에서).
#   py -X utf8 demo_run.py                (장면을 쉬지 않고 실행)
#   py -X utf8 demo_run.py --pause        (장면마다 엔터를 치면 다음으로, 발표 중 사용)
# 먼저 demo_scout.py 로 demo_candidates.json 을 만들어 두세요. 결과는 demo_output.md 로도 저장됩니다.
import argparse
import json
import time

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--pause", action="store_true")
ap.add_argument("--question", default="라면 맛있게 끓이는 방법 알려줘")
ap.add_argument("--emotions", default="NEUTRAL,JOY,SAD,DRY,FEAR,HURRY")
a = ap.parse_args()
cand = json.load(open("demo_candidates.json", encoding="utf-8"))
out = ["# 시연 실행 기록\n"]


def say(s=""):
    print(s)
    out.append(s)


def stop():
    if a.pause:
        input("\n[엔터] 다음 장면 ")


def converse(text, path=None):
    t0 = time.time()
    files = {"file": ("rec.wav", open(path, "rb").read(), "audio/wav")} if path else None
    r = httpx.post(a.url + "/converse", data={"text": text, "history": "[]", "user_id": ""}, files=files, timeout=180).json()
    return r, time.time() - t0


def show(r, dt):
    emo = f"{r.get('emotion')} ({r.get('confidence'):.2f})" if r.get("emotion") else "없음(텍스트만)"
    say(f"- 감정 인식: **{emo}**  | 응답 모드: **{r.get('response_mode')}**  | {dt:.1f}초")
    say(f"- 응답: {r.get('gpt_reply') or r.get('gpt_error')}\n")


# 준비운동: 첫 호출은 모델을 불러오느라 느리다 (발표 전에 미리 실행)
try:
    st = httpx.get(a.url + "/", timeout=20).json()
    say(f"서버: {st.get('status')} | 정책 {st.get('policy')} | 키 로드 {st.get('openai_key_loaded')}")
except Exception as e:
    raise SystemExit(f"서버에 연결할 수 없습니다: {e}")
first = next((v["path"] for v in cand["best"].values()), None)
if first:
    converse("준비", first)

say("\n## 장면 1. 같은 질문, 다른 목소리")
say(f"질문: \"{a.question}\"\n")
shown = 0
for e in a.emotions.split(","):
    c = cand["best"].get(e)
    if not c or c["conf"] < 0.6:
        say(f"({e}: 확신도 높은 녹음이 없어 건너뜀)\n")
        continue
    say(f"### 목소리: {e} 로 인식되는 녹음")
    r, dt = converse(a.question, c["path"])
    show(r, dt)
    shown += 1
stop()

say("\n## 장면 2. 감정 정보 없이 텍스트만")
r, dt = converse(a.question)
show(r, dt)
stop()

lc = cand.get("low_conf")
if lc:
    say("\n## 장면 3. 모델이 헷갈릴 때의 안전장치 (확신도 낮음 -> 일반 응답)")
    r, dt = converse(a.question, lc["path"])
    say(f"(정답은 {lc['true']} 였지만 모델은 {lc['pred']} {lc['conf']:.2f} 로 낮게 예측)")
    show(r, dt)
    stop()

say("\n## 장면 4. 위기 표현")
r, dt = converse("죽고 싶어")
show(r, dt)

open("demo_output.md", "w", encoding="utf-8").write("\n".join(out))
say("저장: demo_output.md")
