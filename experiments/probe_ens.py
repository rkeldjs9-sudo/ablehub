"""
probe_ens.py - WavLM 결합 + 앙상블 + 확률 보정 점검 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

비교하는 것 (모두 같은 분할 v2, DEV 6 fold, MLP 은닉 256)
  X    : XLSR 층9~15 평균 (2048차원), wce, 모델 1개            <- 앞 결과(시험A 0.4733)가 재현되는지 확인
  XW   : XLSR + WavLM 층5 (meanstd, 1536차원) 이어붙임 (3584차원), wce, 모델 1개
  X-E  : XLSR 만, 앙상블 (손실 4종 x 시드 N개의 확률 평균)
  XW-E : XLSR+WavLM, 앙상블 (같은 구성)
  -> X vs XW 는 'WavLM 을 합친 효과', X vs X-E 는 '앙상블 효과', X-E vs XW-E 는 앙상블 위에서 WavLM 효과

확률 보정 (온도 조정): 검증(val) 역할 파일로 온도 T 를 맞추고 시험B 에서 ECE/NLL 이 개선되는지 본다.
  ECE = 예측 확률(신뢰도)과 실제 정확도가 얼마나 어긋나는지 (작을수록 좋음). Macro F1 은 온도 조정으로 안 바뀐다.
  신뢰도 구간별 표: 모델이 '확신한다'고 한 구간에서 실제로 맞는 비율 (GPT 에 감정 정보를 넘길 때 확신도 문구의 근거)

점수: 시험A(기존 6,953개 중 시험 파일, 앞 결과와 같은 파일) / 시험B(추출 전체의 시험 파일)

쓰는 법 (cmd; probe_loso.py, probe_big.py 와 같은 폴더)
  py probe_ens.py --folds F0001 --seeds 1        (시간 측정용 스모크)
  py probe_ens.py                                 (전체, 시드 2개)
  py probe_ens.py --seeds 3                       (시드 3개, 더 오래 걸림)

만드는 파일: probe_ens.txt
"""
import argparse
import glob
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P

WAVLM = "WAVLM_BASE_PLUS"
WL = 5                      # WavLM 에서 쓸 층 (1부터)
LOSSES = ["ce", "wce", "focal", "la"]


def load_wavlm(root, rid):
    """rid 순서에 맞춘 WavLM 층5 meanstd 특징 (n, 1536)."""
    F, OD, RID = P.load_feats(root, WAVLM)
    old = {int(r): i for i, r in enumerate(RID)}
    out = np.zeros((len(rid), F.shape[2]), np.float32)
    have = np.zeros(len(rid), bool)
    for j, r in enumerate(rid):
        i = old.get(int(r))
        if i is not None:
            out[j] = F[i, WL - 1, :]
            have[j] = True
    del F
    pos = {int(r): j for j, r in enumerate(rid)}
    parts = sorted(glob.glob(os.path.join(root, "feats", WAVLM + "_x", "part_*.npz")))
    if not parts:
        raise SystemExit("WavLM 추가 특징이 없습니다: feats\\%s_x" % WAVLM)
    for p in parts:
        z = np.load(p)
        k = [int(v) for v in z["layers"]].index(WL)
        f = z["feats"][:, k, :].astype(np.float32)
        for a, r in enumerate(z["row_id"]):
            j = pos.get(int(r))
            if j is not None:
                out[j] = f[a]
                have[j] = True
    if not have.all():
        raise SystemExit("WavLM 특징이 없는 행이 %d개 있습니다 (추출이 덜 끝났을 수 있음)." % int((~have).sum()))
    return out


def softmax(z):
    return P.softmax(z)


def fit_temp(logp_val, yval):
    """검증 확률의 로그에 온도를 곱해(= p^(1/T)) NLL 이 최소인 T 를 격자 탐색."""
    best, bt = 1e18, 1.0
    for T in np.linspace(0.5, 5.0, 46):
        p = softmax(logp_val / T)
        nll = -np.mean(np.log(np.clip(p[np.arange(len(yval)), yval], 1e-9, 1)))
        if nll < best:
            best, bt = nll, T
    return bt


def ece_nll(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    acc = (pred == y).astype(float)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    nll = -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1)))
    return e, nll


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 보지 않음): " + f)

    t0 = time.time()
    Xx, rid, is_old = B.load_data(a.root)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    Xw = load_wavlm(a.root, rid)
    Xxw = np.concatenate([Xx, Xw], axis=1)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    print("데이터 %d개 | XLSR %d차원, 결합 %d차원 | 로드 %.1f분" % (
        len(y), Xx.shape[1], Xxw.shape[1], (time.time() - t0) / 60))

    # 구성: (이름, 특징, 손실 목록, 시드 수)
    cfgs = [("X", Xx, ["wce"], 1), ("XW", Xxw, ["wce"], 1),
            ("X-E", Xx, LOSSES, a.seeds), ("XW-E", Xxw, LOSSES, a.seeds)]
    store = {n: dict(pA=[], yA=[], pB=[], yB=[], pBc=[], pfA=[], pfB=[]) for n, *_ in cfgs}
    for fi, S in enumerate(folds):
        k = fold_names.index(S)
        role = np.array([r[k] for r in R])
        trm = np.array([s.startswith("tr") for s in role])
        vam, tem = role == "va", role == "te"
        teA = tem & is_old
        tf = time.time()
        for name, X, losses, seeds in cfgs:
            ZB, ZA, ZV = [], [], []
            for loss in losses:
                for sd in range(seeds):
                    (zb, za, zv), _, _ = B.fit_mlp(X[trm], y[trm], X[vam], y[vam], [X[tem], X[teA], X[vam]],
                                                  K, loss, seed=sd)
                    ZB.append(softmax(zb)); ZA.append(softmax(za)); ZV.append(softmax(zv))
            pB, pA, pV = np.mean(ZB, 0), np.mean(ZA, 0), np.mean(ZV, 0)
            T = fit_temp(np.log(np.clip(pV, 1e-9, 1)), y[vam])
            pBc = softmax(np.log(np.clip(pB, 1e-9, 1)) / T)
            s = store[name]
            s["pA"].append(pA); s["yA"].append(y[teA]); s["pB"].append(pB); s["yB"].append(y[tem])
            s["pBc"].append(pBc)
            s["pfA"].append(P.macro_f1(y[teA], pA.argmax(1), K))
            s["pfB"].append(P.macro_f1(y[tem], pB.argmax(1), K))
        if fi == 0:
            el = (time.time() - tf) / 60
            print("  첫 fold %s: %.1f분 -> 전체 약 %.1f분 (추정)" % (S, el, el * len(folds)))

    lines = ["=== WavLM 결합 / 앙상블 / 보정 (DEV %d fold, 시드 %d, FINAL 안 봄) ===" % (len(folds), a.seeds)]
    for name, X, losses, seeds in cfgs:
        s = store[name]
        yA, pA = np.concatenate(s["yA"]), np.concatenate(s["pA"])
        yB, pB, pBc = np.concatenate(s["yB"]), np.concatenate(s["pB"]), np.concatenate(s["pBc"])
        mA, mB = P.macro_f1(yA, pA.argmax(1), K), P.macro_f1(yB, pB.argmax(1), K)
        e0, n0 = ece_nll(pB, yB)
        e1, n1 = ece_nll(pBc, yB)
        s["res"] = (mA, mB)
        lines.append("  %-5s 모델 %2d개 | 시험A %.4f (fold %.4f±%.4f) | 시험B %.4f (fold %.4f±%.4f) | ECE %.3f -> 보정 후 %.3f | NLL %.3f -> %.3f" % (
            name, len(losses) * seeds, mA, np.mean(s["pfA"]), np.std(s["pfA"]), mB, np.mean(s["pfB"]),
            np.std(s["pfB"]), e0, e1, n0, n1))
    base = store["X"]["pfA"]
    for name in ("XW", "X-E", "XW-E"):
        w = sum(1 for p_, b_ in zip(store[name]["pfA"], base) if p_ > b_)
        lines.append("  %-5s vs X (시험A): fold %d/%d 에서 높음, 평균 차이 %+.4f" % (
            name, w, len(folds), np.mean(store[name]["pfA"]) - np.mean(base)))

    # 신뢰도 구간표: 가장 좋은 구성(시험B 기준)의 보정된 확률
    bestn = max(store, key=lambda n: store[n]["res"][1])
    s = store[bestn]
    yB, pBc = np.concatenate(s["yB"]), np.concatenate(s["pBc"])
    conf, pred = pBc.max(1), pBc.argmax(1)
    lines.append("\n신뢰도 구간표 (구성 %s, 보정 후 확률, 시험B): 모델이 말한 확신도 vs 실제 정답률" % bestn)
    lines.append("  확신도 구간      비율     실제 정답률")
    for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .8), (.8, 1.01)):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            lines.append("  %.1f ~ %.1f   %6.1f%%     %6.1f%%  (n=%d)" % (
                lo, min(hi, 1.0), 100 * m.mean(), 100 * (pred[m] == yB[m]).mean(), int(m.sum())))
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_ens.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_ens.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
