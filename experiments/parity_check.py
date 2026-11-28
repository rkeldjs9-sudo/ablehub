"""
parity_check.py - 서버용 추론 코드(emotion_infer.py)가 학습/평가에 쓴 특징과 같은 값을 만드는지 확인 (점수 계산 없음)

왜: 오프라인에서 잰 점수는 '저장된 특징'으로 만든 것이다. 서버가 같은 오디오에서 다른 특징을 만들면 점수가 재현되지 않는다.
무엇을: 저장된 FINAL 시험 파일 특징(feats\\WAV2VEC2_XLSR_300M_xf, _wf2)에서 N개를 골라,
        원본 wav 에서 emotion_infer.XlsrFeatures 로 다시 만들어 비교한다 (최대 절대 차이, 상대 L2 차이, 코사인).
        --model 을 주면 두 특징으로 낸 예측 라벨이 같은지도 본다 (비교용, 정확도 계산 아님).
판정: 상대 L2 차이 < 0.005 이면 '일치' (float16 반올림과 CPU 연산 순서 차이 수준). 더 크면 '불일치 의심'.
한계: 이 점검은 같은 wav 파일을 같은 로더(librosa)로 읽는다. 서버가 브라우저 녹음(webm/opus, m4a 등)을 디코딩해 받으면
      코덱 손실로 값이 달라질 수 있는데, 그 영향은 여기서 재지 않는다 (별도 점검 필요).

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서; emotion_infer.py 와 같은 폴더)
  py parity_check.py --n 20
  py parity_check.py --n 20 --model deploy_model.npz
만드는 파일: parity_check.txt
"""
import argparse
import csv
import glob
import os
import time

import numpy as np

import emotion_infer as EI

XLSR = "WAV2VEC2_XLSR_300M"


def rel_l2(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))


def cos(a, b):
    return float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default=None)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()

    paths = {}
    with open(os.path.join(a.root, "final_first_list.csv"), newline="", encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            paths[int(r["row_id"])] = r["audio_path"]
    # 저장된 앞 3초 특징 (층 평균, 학습 때와 같은 방식)
    F, R = [], []
    for p in sorted(glob.glob(os.path.join(a.root, "feats", XLSR + "_xf", "part_*.npz"))):
        z = np.load(p)
        lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in EI.LAYERS]
        F.append(z["feats"][:, want, :].astype(np.float32).mean(axis=1))
        R.append(z["row_id"])
    F, R = np.concatenate(F), np.concatenate(R)
    # 저장된 뒤쪽 창 특징
    W = {}
    for p in sorted(glob.glob(os.path.join(a.root, "feats", XLSR + "_wf2", "part_*.npz"))):
        z = np.load(p)
        if len(z["row_id"]) == 0:
            continue
        lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in EI.LAYERS]
        f = z["feats"][:, want, :].astype(np.float32).mean(axis=1)
        for i, r in enumerate(z["row_id"]):
            W.setdefault(int(r), []).append((int(z["win_idx"][i]), f[i], float(z["win_dur"][i])))
    rg = np.random.RandomState(a.seed)
    pick = rg.choice(len(R), size=min(a.n, len(R)), replace=False)

    import librosa
    fx = EI.XlsrFeatures(a.threads or None)
    head = EI.EmotionHead(a.model) if a.model else None
    t0 = time.time()
    rows, same_label, n_win_cmp = [], 0, 0
    wrows = []
    for k in pick:
        rid = int(R[k])
        audio, sr = librosa.load(paths[rid], sr=None, mono=False)
        wav, orig = fx.to_wave(audio, sr)
        f_new = fx.first(wav)
        f_old = F[k]
        rows.append((rid, float(np.abs(f_new - f_old).max()), float(np.abs(f_new - f_old).mean()), rel_l2(f_new, f_old), cos(f_new, f_old)))
        if head is not None:
            same_label += int(head.probs("base", f_new).argmax() == head.probs("base", f_old).argmax())
        if rid in W:
            lf, ld = fx.later(wav, orig)
            old = sorted(W[rid])
            if len(lf) == len(old):
                for (wi, fo, do), fn, dn in zip(old, lf, ld):
                    wrows.append((rid, wi, float(np.abs(fn - fo).max()), rel_l2(fn, fo), abs(dn - do)))
            else:
                wrows.append((rid, -1, float("nan"), float("nan"), float("nan")))
    lines = ["=== 서버 특징 일치 점검 (저장된 특징 대비 emotion_infer 로 다시 만든 특징, 파일 %d개) ===" % len(rows)]
    lines.append("[앞 3초 특징]  row_id  최대|차이|  평균|차이|  상대L2    코사인")
    for r in rows:
        lines.append("  %-8d %-11.2e %-10.2e %-9.2e %.6f" % r)
    rl = np.array([r[3] for r in rows])
    lines.append("  상대 L2 차이: 평균 %.2e, 최대 %.2e | 판정(<0.005): %s" % (
        rl.mean(), rl.max(), "일치" if rl.max() < 0.005 else "불일치 의심: 로딩/전처리/모델 가중치를 확인"))
    if head is not None:
        lines.append("  예측 라벨(base 모델) 일치: %d/%d" % (same_label, len(rows)))
    if wrows:
        ok = [w for w in wrows if w[1] >= 0]
        lines.append("\n[뒤쪽 창 특징] %d개 비교, 창 개수 불일치 %d개" % (len(ok), len(wrows) - len(ok)))
        if ok:
            wl = np.array([w[3] for w in ok])
            lines.append("  상대 L2 차이: 평균 %.2e, 최대 %.2e | 창 길이 차이 최대 %.4f초 | 판정(<0.005): %s" % (
                wl.mean(), wl.max(), max(w[4] for w in ok), "일치" if wl.max() < 0.005 else "불일치 의심"))
    lines.append("\n소요 %.1f분" % ((time.time() - t0) / 60))
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "parity_check.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))


if __name__ == "__main__":
    main()
