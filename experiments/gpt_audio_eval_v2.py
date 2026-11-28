"""
gpt_audio_eval.py - 음성을 직접 듣는 GPT(gpt-audio-1.5)가 FINAL 시험 파일에서 감정을 얼마나 맞히는지 재는 비교 실험.
우리 모델의 FINAL 결과(final_result.txt)는 건드리지 않고, 같은 파일(A 집합)을 GPT 에 주어 같은 지표로만 비교한다.

공정성 설계 (결과를 보기 전에 정함)
  - 입력: 우리 모델과 같은 앞 3초(16 kHz 모노). --seconds 로 늘릴 수 있으나 주 비교는 3초.
  - 라벨: 10개 감정 이름 중 정확히 하나 고르게 함 (제로샷, 설명 없이 이름과 한 단어 뜻만 줌).
  - 평가 파일: FINAL 화자(M0003, M0004)의 시험 파일 중 '기존 특징이 있던' A 집합 (우리 final_eval.py 의 A 와 같은 정의, 1,299개 예상).
  - 지표: Macro F1, 정확도, 클래스별 정밀도/재현율/F1 (우리와 같은 계산). 파싱 실패는 틀린 것으로 센다.
  - 프롬프트는 DEV 파일로만 점검(--dev-check)하고 고정한 뒤 FINAL 은 한 번만 돌린다(잠금 파일 gpt_final_lock.txt, 프롬프트 해시 기록).
  - 한계(논문에 같이 쓸 것): GPT 는 학습 없이(제로샷) 푸는 것이고 우리 모델은 이 데이터로 학습했다. 우리 모델은 사용자 정규화(N30)를 쓰지만 GPT 는 사용자 정보가 없다.
    동일 조건 비교가 아니라 '학습 없이 범용 모델을 쓰는 방법과의 위치 비교'로 해석해야 한다.

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서; OPENAI_API_KEY 환경변수에 기존 키가 설정되어 있어야 함: 새 키 불필요)
  pip install openai soundfile librosa            (한 번만)
  py gpt_audio_eval.py --list                      (파일 개수와 비용 범위만 계산, API 호출 없음)
  py gpt_audio_eval.py --dev-check 100 --yes       (DEV 파일 100개로 프롬프트 점검; 점수는 참고용)
  py gpt_audio_eval.py --final --yes               (FINAL A 집합 본 평가, 한 번만)
  py gpt_audio_eval.py --final --yes --resume      (중간에 끊겼을 때 이어서)
  (--fake: API 없이 흐름만 점검하는 시험용)
주의: 데이터 음원을 외부 서비스(OpenAI)로 보내게 된다. AI-Hub 이용 약관이 허용하는지 먼저 확인하고 --yes 를 붙일 것.
만드는 파일: gpt_dev_check.txt, gpt_final_results.csv, gpt_final_report.txt, gpt_final_lock.txt
"""
import argparse
import base64
import csv
import hashlib
import io
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LABELS = ["ANGRY", "ANXIOUS", "DOUBT", "DRY", "FEAR", "HURRY", "JOY", "NEUTRAL", "SAD", "SURPRISE"]
# 한 단어 뜻은 이름을 보고 붙인 것이다. DRY, HURRY, DOUBT 의 데이터셋 정의를 확인해서 필요하면 고칠 것(고치면 해시가 바뀜).
GLOSS = {"ANGRY": "angry", "ANXIOUS": "anxious or worried", "DOUBT": "doubtful or questioning",
         "DRY": "dry, flat or curt", "FEAR": "fearful", "HURRY": "hurried or urgent", "JOY": "joyful",
         "NEUTRAL": "neutral", "SAD": "sad", "SURPRISE": "surprised"}
SYSTEM = ("You are an expert at recognizing emotion in Korean speech. Listen to the audio and judge the speaker's "
          "emotion from the voice itself (tone, pitch, speed, intensity), not only from the words.")
USER = ("Choose exactly one label for the speaker's emotion from this list:\n" +
        "\n".join("- %s (%s)" % (k, GLOSS[k]) for k in LABELS) +
        "\nReply with JSON only, no other text: {\"label\": \"<LABEL>\", \"confidence\": <number between 0 and 1>}")
PROMPT_HASH = hashlib.sha256((SYSTEM + "\n" + USER).encode("utf-8")).hexdigest()[:12]

# 우리 모델의 기록된 FINAL 값 (A 집합, 화자 정규화 N30, 앞 3초 / 창 합치기 / 정규화 없음 앞 3초). final_result.txt 기준, 여기서는 읽기만 한다.
OURS_A = {"N30 앞 3초": 0.5860, "N30 창 합치기(주 결과)": 0.5785, "정규화 없음 앞 3초": 0.5477}
PRICE_AUDIO_IN, PRICE_TEXT_OUT = 32.0, 10.0          # USD / 1M tokens, 공식 모델 페이지 기준(확인일 2026-10-29)


def read_rows(root):
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def subset_ids(root):
    """final_eval.py 의 A 집합 정의와 같게: 기존 특징(feats\\WAV2VEC2_XLSR_300M)과 추가 특징(_x)에 있던 행(약 26,208개)."""
    import glob
    ids = set()
    for suf in ("", "_x"):
        for p in glob.glob(os.path.join(root, "feats", "WAV2VEC2_XLSR_300M" + suf, "part_*.npz")):
            ids |= {int(v) for v in np.load(p)["row_id"]}
    if not ids:
        raise SystemExit("feats\\WAV2VEC2_XLSR_300M(, _x) 특징이 없어 A 집합을 정할 수 없습니다. ablehub-model 폴더에서 실행했는지 확인하세요.")
    return ids


def final_a(root):
    rows, sub = read_rows(root), subset_ids(root)
    out = []
    for i, r in enumerate(rows):
        if i in sub and (r.get("fold_M0003") == "te" or r.get("fold_M0004") == "te"):
            out.append((i, r["audio_path"], r["emotion"], r["speaker_id"]))
    return out


def dev_sample(root, n, seed=0):
    rows, sub = read_rows(root), subset_ids(root)
    pool = {}
    for i, r in enumerate(rows):
        if i in sub and r.get("fold_F0001") == "te":
            pool.setdefault(r["emotion"], []).append((i, r["audio_path"], r["emotion"], r["speaker_id"]))
    rg = np.random.RandomState(seed)
    per = max(1, n // max(len(pool), 1))
    out = []
    for k in sorted(pool):
        idx = rg.permutation(len(pool[k]))[:per]
        out += [pool[k][j] for j in idx]
    return out


def make_audio_b64(path, seconds):
    import librosa
    import soundfile as sf
    y, sr = librosa.load(path, sr=16000, mono=True, duration=seconds)
    if len(y) < 16000:
        y = np.pad(y, (0, 16000 - len(y)))
    buf = io.BytesIO()
    sf.write(buf, y, 16000, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def parse(text):
    m = re.search(r"\{.*?\}", text or "", flags=re.S)
    if not m:
        return None, None
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None, None
    lab = str(d.get("label", "")).strip().upper()
    try:
        cf = float(d.get("confidence"))
    except Exception:
        cf = None
    return (lab if lab in LABELS else None), cf


class Caller:
    def __init__(self, model, fake=False, seconds=3.0):
        self.model, self.fake, self.seconds = model, fake, seconds
        self.no_temp = False
        if not fake:
            from openai import OpenAI
            self.client = OpenAI()          # OPENAI_API_KEY 환경변수 사용, 키를 출력하거나 저장하지 않는다

    def __call__(self, item):
        i, path, emo, spk = item
        if self.fake:
            rg = np.random.RandomState(i)
            lab = LABELS[rg.randint(len(LABELS))]
            return dict(row_id=i, true=emo, speaker=spk, pred=lab, conf=0.5, raw="fake", pt=0, at=0, ct=0)
        b64 = make_audio_b64(path, self.seconds)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "text", "text": USER},
                                             {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}]}]
        last = None
        for attempt in range(5):
            try:
                kw = dict(model=self.model, messages=msgs, modalities=["text"], max_completion_tokens=60)
                if not self.no_temp:
                    kw["temperature"] = 0
                r = self.client.chat.completions.create(**kw)
                txt = r.choices[0].message.content
                lab, cf = parse(txt)
                u = r.usage
                at = getattr(getattr(u, "prompt_tokens_details", None), "audio_tokens", 0) or 0
                return dict(row_id=i, true=emo, speaker=spk, pred=lab or "UNPARSED", conf=cf if cf is not None else "",
                            raw=(txt or "").replace("\n", " ")[:120], pt=u.prompt_tokens, at=at, ct=u.completion_tokens)
            except Exception as e:      # noqa: BLE001
                last = e
                if "temperature" in str(e).lower():
                    self.no_temp = True
                time.sleep(2 ** attempt)
        return dict(row_id=i, true=emo, speaker=spk, pred="ERROR", conf="", raw=str(last)[:120], pt=0, at=0, ct=0)


def macro_f1(y, p, labels):
    res = {}
    for k in labels:
        tp = sum(1 for a, b in zip(y, p) if a == k and b == k)
        fp = sum(1 for a, b in zip(y, p) if a != k and b == k)
        fn = sum(1 for a, b in zip(y, p) if a == k and b != k)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        res[k] = (pr, rc, 0.0 if tp == 0 else 2 * pr * rc / (pr + rc), tp + fn)
    return float(np.mean([v[2] for v in res.values()])), res


def report(res, title, bootstrap=1000):
    y = [r["true"] for r in res]
    p = [r["pred"] for r in res]
    labs = sorted(set(y))
    mf, per = macro_f1(y, p, labs)
    acc = float(np.mean([a == b for a, b in zip(y, p)]))
    bad = sum(1 for b in p if b in ("UNPARSED", "ERROR"))
    rg = np.random.RandomState(0)
    yy, pp = np.array(y), np.array(p)
    bs = []
    for _ in range(bootstrap):
        idx = rg.randint(0, len(y), len(y))
        bs.append(macro_f1(list(yy[idx]), list(pp[idx]), labs)[0])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    L = ["=== %s (파일 %d개, 모델 출력 파싱 실패/오류 %d개는 틀린 것으로 셈) ===" % (title, len(y), bad),
         "Macro F1 %.4f (부트스트랩 95%% 구간 %.3f~%.3f, 파일 단위), 정확도 %.3f | 무작위 0.100, 항상 최빈 클래스 정확도 %.3f" % (
             mf, lo, hi, acc, max(y.count(k) for k in labs) / len(y))]
    if bad:
        ex = [r["raw"] for r in res if r["pred"] in ("UNPARSED", "ERROR")][:3]
        L.append("  실패 예시(앞 3개): " + " | ".join(ex))
    L.append("  %-9s %6s %6s %6s %6s %6s" % ("클래스", "개수", "정밀도", "재현율", "F1", "예측수"))
    for k in labs:
        L.append("  %-9s %6d %6.3f %6.3f %6.3f %6d" % (k, per[k][3], per[k][0], per[k][1], per[k][2], p.count(k)))
    for spk in sorted(set(r["speaker"] for r in res)):
        sub = [r for r in res if r["speaker"] == spk]
        L.append("  화자 %s: 파일 %d개, Macro F1 %.4f, 정확도 %.3f" % (
            spk, len(sub), macro_f1([r["true"] for r in sub], [r["pred"] for r in sub], labs)[0],
            float(np.mean([r["true"] == r["pred"] for r in sub]))))
    pt, at, ct = sum(r["pt"] for r in res), sum(r["at"] for r in res), sum(r["ct"] for r in res)
    L.append("  토큰: 입력 %d (그중 음성 %d), 출력 %d | 음성 입력+출력 비용 대략 $%.2f (텍스트 입력 요금 제외)" % (
        pt, at, ct, at / 1e6 * PRICE_AUDIO_IN + ct / 1e6 * PRICE_TEXT_OUT))
    return L, mf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--model", default="gpt-audio-1.5")
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--dev-check", type=int, default=0)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--yes", action="store_true", help="AI-Hub 약관 확인 후 외부 API 사용에 동의")
    ap.add_argument("--fake", action="store_true")
    a = ap.parse_args()
    if not (a.list or a.dev_check or a.final):
        ap.print_help()
        return
    items = final_a(a.root)
    if a.list:
        from collections import Counter
        c = Counter(e for _, _, e, _ in items)
        print("FINAL A 집합 파일 %d개 (화자 %s)" % (len(items), dict(Counter(s for *_, s in items))))
        print("클래스별:", dict(sorted(c.items())))
        bad = set(c) - set(LABELS)
        if bad:
            print("경고: 데이터의 감정 이름이 LABELS 와 다릅니다:", sorted(bad), "-> 스크립트의 LABELS/GLOSS 를 고치세요")
        secs = len(items) * a.seconds
        print("음성 길이 합 약 %.0f초(%.1f분). 음성 토큰 환산을 초당 10~25개로 가정하면 음성 입력 약 $%.2f~$%.2f (가정이며 실제 사용량은 --dev-check 로 확인)" % (
            secs, secs / 60, secs * 10 / 1e6 * PRICE_AUDIO_IN, secs * 25 / 1e6 * PRICE_AUDIO_IN))
        print("프롬프트 해시:", PROMPT_HASH, "| 모델:", a.model)
        return
    if not a.fake and not a.yes:
        raise SystemExit("AI-Hub 이용 약관이 음원을 외부 서비스로 보내는 것을 허용하는지 확인한 뒤 --yes 를 붙이세요.")
    if not a.fake and not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("OPENAI_API_KEY 환경변수가 없습니다 (기존 키를 사용; 새 키는 필요 없음).")
    caller = Caller(a.model, a.fake, a.seconds)

    if a.dev_check:
        sample = dev_sample(a.root, a.dev_check)
        t0 = time.time()
        with ThreadPoolExecutor(a.workers) as ex:
            res = list(ex.map(caller, sample))
        L, mf = report(res, "DEV 점검 (F0001 시험 파일, 프롬프트 %s, 점수는 참고용)" % PROMPT_HASH, bootstrap=200)
        L.append("소요 %.1f분. 프롬프트를 고쳤다면 해시가 바뀐다. 마음에 들면 그대로 --final 을 돌린다(FINAL 파일로는 프롬프트를 고르지 않는다)." % ((time.time() - t0) / 60))
        print("\n".join(L))
        open(os.path.join(a.root, "gpt_dev_check.txt"), "w", encoding="utf-8").write("\n".join(L))
        return

    lock = os.path.join(a.root, "gpt_final_lock.txt")
    out_csv = os.path.join(a.root, "gpt_final_results.csv")
    if os.path.exists(lock) and not (a.resume or a.force):
        raise SystemExit("이미 FINAL 평가를 시작했습니다(gpt_final_lock.txt). 끊겼다면 --resume, 다시 하려면 --force (결과를 보고 프롬프트를 고르는 일을 막기 위한 안전장치).")
    if not os.path.exists(lock) or a.force:
        open(lock, "w", encoding="utf-8").write("시작 %s | 모델 %s | 프롬프트 해시 %s | 입력 %.1f초 | 파일 %d개\n" % (
            time.strftime("%Y-%m-%d %H:%M"), a.model, PROMPT_HASH, a.seconds, len(items)))
    done = {}
    if os.path.exists(out_csv) and not a.force:
        with open(out_csv, newline="", encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                done[int(r["row_id"])] = dict(row_id=int(r["row_id"]), true=r["true"], speaker=r["speaker"], pred=r["pred"],
                                              conf=r["conf"], raw=r["raw"], pt=int(r["pt"]), at=int(r["at"]), ct=int(r["ct"]))
    todo = [it for it in items if it[0] not in done or done[it[0]]["pred"] in ("ERROR",)]
    for it in items:
        if done.get(it[0], {}).get("pred") == "ERROR":
            done.pop(it[0])
    print("FINAL A 집합 %d개 중 완료 %d개, 이번에 %d개 호출 (모델 %s, 프롬프트 %s)" % (len(items), len(done), len(todo), a.model, PROMPT_HASH))
    fields = ["row_id", "true", "speaker", "pred", "conf", "raw", "pt", "at", "ct"]
    t0 = time.time()
    new = not os.path.exists(out_csv) or a.force
    with open(out_csv, "w" if new else "a", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        with ThreadPoolExecutor(a.workers) as ex:
            for n, r in enumerate(ex.map(caller, todo), 1):
                w.writerow(r); fh.flush(); done[r["row_id"]] = r
                if n % 50 == 0:
                    print("  %d/%d (%.1f분)" % (n, len(todo), (time.time() - t0) / 60))
    res = [done[i[0]] for i in items if i[0] in done]
    L, mf = report(res, "GPT(%s) FINAL A 집합, 앞 %.0f초, 프롬프트 %s" % (a.model, a.seconds, PROMPT_HASH))
    L.append("\n[우리 모델의 기록된 값, 같은 A 집합] " + ", ".join("%s %.4f" % kv for kv in OURS_A.items()))
    L.append("해석 주의: GPT 는 학습 없이(제로샷) 푸는 것이고 우리 모델은 이 데이터로 학습함. 우리는 사용자 정규화를 쓰고 GPT 는 사용자 정보 없음. 화자 2명, 신뢰구간 넓음.")
    L.append("프롬프트와 모델은 DEV 점검으로만 정했고 FINAL 결과를 보고 바꾸지 않았다(잠금 파일 참조).")
    print("\n".join(L))
    open(os.path.join(a.root, "gpt_final_report.txt"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    main()
