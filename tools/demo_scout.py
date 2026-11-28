# demo_scout.py : 시연에 쓸 녹음 파일을 고른다 (감정별로 모델이 정확히, 확신도 높게 맞히는 파일).
# 실행 (서버를 켠 상태에서, 새 cmd, ablehub-model 폴더):
#   py -X utf8 demo_scout.py
# 결과: demo_candidates.json (시연 스크립트가 읽음), demo_scout.csv (전체 기록)
# 주의: 개발용 화자(F0001 등)만 쓴다. FINAL 화자(M0003, M0004)는 쓰지 않는다. user_id 를 비워 보내서 사용자 평균이 바뀌지 않는다.
import argparse
import csv
import json
import os
import random

import httpx

EMOS = ["NEUTRAL", "JOY", "SAD", "ANGRY", "DRY", "ANXIOUS", "FEAR", "SURPRISE", "HURRY", "DOUBT"]
ap = argparse.ArgumentParser()
ap.add_argument("--speaker", default="F0001")
ap.add_argument("--root", default=r"E:\sktdata\extracted\large")
ap.add_argument("--per", type=int, default=8, help="감정마다 시험할 파일 수")
ap.add_argument("--url", default="http://127.0.0.1:8000")
a = ap.parse_args()
if a.speaker in ("M0003", "M0004"):
    raise SystemExit("FINAL 화자는 시연 후보로 쓰지 않습니다.")

script = os.path.join(a.root, a.speaker, "script.txt")
by = {e: [] for e in EMOS}
for line in open(script, encoding="utf-8"):
    p = line.split()
    if len(p) >= 2 and p[1] in by:
        by[p[1]].append(p[0])
rnd = random.Random(0)
rows, best, low = [], {}, None
for e in EMOS:
    ids = by[e][:]
    rnd.shuffle(ids)
    for fid in ids[:a.per]:
        path = os.path.join(a.root, a.speaker, "wav_48000", fid + ".wav")
        try:
            r = httpx.post(a.url + "/predict-emotion", data={"user_id": ""},
                           files={"file": ("x.wav", open(path, "rb").read(), "audio/wav")}, timeout=180).json()
        except Exception as ex:
            print(f"[실패] {fid}: {type(ex).__name__} {ex}")
            continue
        pred, conf = r.get("emotion"), r.get("confidence")
        if pred is None:
            print(f"[건너뜀] {fid}: {r.get('error') or r.get('reason')}")
            continue
        rows.append([e, fid, pred, round(conf, 3)])
        if pred == e and (e not in best or conf > best[e]["conf"]):
            best[e] = {"path": path, "conf": conf, "pred": pred}
        if pred != e and conf < 0.4 and low is None:
            low = {"path": path, "conf": conf, "pred": pred, "true": e}
    n_ok = sum(1 for r_ in rows if r_[0] == e and r_[2] == e)
    n = sum(1 for r_ in rows if r_[0] == e)
    print(f"{e:9s} 맞힘 {n_ok}/{n}" + (f" | 최고 확신도 {best[e]['conf']:.2f} ({os.path.basename(best[e]['path'])})" if e in best else " | 맞힌 파일 없음"))
with open("demo_scout.csv", "w", encoding="utf-8-sig", newline="") as f:
    w = csv.writer(f)
    w.writerow(["true", "file", "pred", "conf"])
    w.writerows(rows)
json.dump({"best": best, "low_conf": low, "speaker": a.speaker}, open("demo_candidates.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\n시연 후보 저장: demo_candidates.json")
print("확신도 0.6 이상으로 맞힌 감정:", [e for e in EMOS if e in best and best[e]["conf"] >= 0.6])
