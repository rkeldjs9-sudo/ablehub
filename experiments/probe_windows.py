"""
probe_windows.py - 3초 창 여러 개의 확률을 합치면 좋아지는가 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

모델: XLSR 층9~15 평균 + MLP(256) 앙상블 (손실 4종 x 시드 N개). 학습은 지금까지와 같이 '앞 3초'로만 한다.
시험: DEV 6 fold 의 시험 파일. 4초 이상 파일은 extract_windows.py 로 뽑은 뒤쪽 창(3~6, 6~9, 9~12초)도 쓴다.

비교하는 합치기 방식
  first  : 앞 3초 창만 (지금 방식)
  mean   : 창별 확률의 평균
  wmean  : 창 길이로 가중한 확률 평균
  logit  : 창별 로그확률의 평균 (기하 평균)
확률 보정: 검증 파일(앞 창만 있음)로 맞춘 온도 T 를 모든 방식에 똑같이 적용 (ECE/신뢰도 표용, F1 은 안 바뀜)
  주의: 합친 확률의 보정은 근사다 (검증 파일에는 뒤쪽 창이 없어서 방식별 T 를 따로 못 맞춤).

쓰는 법 (cmd; probe_big.py, probe_loso.py 와 같은 폴더)
  py probe_windows.py --folds F0001 --seeds 1     (시간 측정용 스모크)
  py probe_windows.py                              (전체, 시드 2개)

만드는 파일: probe_windows.txt
"""
import argparse
import glob
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P
import probe_ens as E

LOSSES = ["ce", "wce", "focal", "la"]
L_LO, L_HI = 9, 15
METHODS = ["first", "mean", "wmean", "logit"]


def load_windows(root, rid):
    """뒤쪽 창 특징. 반환: (X_w, 소유 행 위치 j, win_idx, win_dur)."""
    pos = {int(r): j for j, r in enumerate(rid)}
    parts = sorted(glob.glob(os.path.join(root, "feats", "WAV2VEC2_XLSR_300M_w", "part_*.npz")))
    if not parts:
        raise SystemExit("뒤쪽 창 특징이 없습니다: feats\\WAV2VEC2_XLSR_300M_w (extract_windows.py 먼저)")
    Xs, J, W, D = [], [], [], []
    for p in parts:
        z = np.load(p)
        if len(z["row_id"]) == 0:
            continue
        lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in range(L_LO, L_HI + 1)]
        Xs.append(z["feats"][:, want, :].astype(np.float32).mean(axis=1))
        for r in z["row_id"]:
            if int(r) not in pos:
                raise SystemExit("창 특징의 row_id %d 가 본 데이터에 없습니다." % int(r))
            J.append(pos[int(r)])
        W.append(z["win_idx"])
        D.append(z["win_dur"])
    return np.concatenate(Xs), np.array(J), np.concatenate(W), np.concatenate(D)


def aggregate(p0, owner, pw, wdur, n):
    """p0 (n,K) 앞 창 확률, pw (m,K) 뒤쪽 창 확률, owner (m,) 0..n-1. 반환: 방식별 (n,K)."""
    K = p0.shape[1]
    cnt = np.ones(n)
    s_mean = p0.copy()
    wsum = np.full(n, 3.0)
    s_w = p0 * 3.0
    s_log = np.log(np.clip(p0, 1e-9, 1))
    for i in range(len(owner)):
        o = owner[i]
        cnt[o] += 1
        s_mean[o] += pw[i]
        wsum[o] += wdur[i]
        s_w[o] += pw[i] * wdur[i]
        s_log[o] += np.log(np.clip(pw[i], 1e-9, 1))
    return {"first": p0, "mean": s_mean / cnt[:, None], "wmean": s_w / wsum[:, None],
            "logit": P.softmax(s_log / cnt[:, None])}, cnt.astype(int)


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
    X, rid, is_old = B.load_data(a.root)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    Xw, Jw, Ww, Dw = load_windows(a.root, rid)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    print("데이터 %d개 | 뒤쪽 창 %d개 (파일 %d개) | 로드 %.1f분" % (
        len(y), len(Jw), len(set(Jw.tolist())), (time.time() - t0) / 60))

    store = {m: dict(p=[], pc=[], f1=[]) for m in METHODS}
    ys, ncs, ts = [], [], []
    for fi, S in enumerate(folds):
        k = fold_names.index(S)
        role = np.array([r[k] for r in R])
        trm = np.array([s.startswith("tr") for s in role])
        vam, tem = role == "va", role == "te"
        tidx = np.where(tem)[0]
        local = {int(j): i for i, j in enumerate(tidx)}
        sel = np.array([i for i, j in enumerate(Jw) if int(j) in local], dtype=int)
        owner = np.array([local[int(Jw[i])] for i in sel], dtype=int)
        tf = time.time()
        P0, PW, PV = [], [], []
        for loss in LOSSES:
            for sd in range(a.seeds):
                (z0, zw, zv), _, _ = B.fit_mlp(X[trm], y[trm], X[vam], y[vam], [X[tem], Xw[sel], X[vam]],
                                              K, loss, seed=sd)
                P0.append(P.softmax(z0)); PW.append(P.softmax(zw)); PV.append(P.softmax(zv))
        p0, pw, pv = np.mean(P0, 0), np.mean(PW, 0), np.mean(PV, 0)
        T = E.fit_temp(np.log(np.clip(pv, 1e-9, 1)), y[vam])
        agg, nc = aggregate(p0, owner, pw, Dw[sel], len(tidx))
        for m in METHODS:
            pm = agg[m]
            store[m]["p"].append(pm)
            store[m]["pc"].append(P.softmax(np.log(np.clip(pm, 1e-9, 1)) / T))
            store[m]["f1"].append(P.macro_f1(y[tem], pm.argmax(1), K))
        ys.append(y[tem]); ncs.append(nc); ts.append(T)
        if fi == 0:
            el = (time.time() - tf) / 60
            print("  첫 fold %s: %.1f분 -> 전체 약 %.1f분 (추정)" % (S, el, el * len(folds)))

    y_all, nc_all = np.concatenate(ys), np.concatenate(ncs)
    lines = ["=== 3초 창 합치기 (DEV %d fold, 시드 %d, 모델 %d개 앙상블, FINAL 안 봄) ===" % (
        len(folds), a.seeds, len(LOSSES) * a.seeds)]
    lines.append("시험 파일 %d개 | 창 1개 %d개, 2개 %d개, 3개 이상 %d개" % (
        len(y_all), int((nc_all == 1).sum()), int((nc_all == 2).sum()), int((nc_all >= 3).sum())))
    lines.append("\n[1] 전체 시험 Macro F1 / 정확도 / ECE(보정 후)")
    base = store["first"]["f1"]
    res = {}
    for m in METHODS:
        p = np.concatenate(store[m]["p"]); pc = np.concatenate(store[m]["pc"])
        f1 = P.macro_f1(y_all, p.argmax(1), K)
        acc = float((p.argmax(1) == y_all).mean())
        e, nll = E.ece_nll(pc, y_all)
        w = sum(1 for a_, b_ in zip(store[m]["f1"], base) if a_ > b_)
        res[m] = (p, pc, f1)
        lines.append("  %-6s Macro F1 %.4f (fold %.4f±%.4f) | 정확도 %.3f | ECE %.3f | first 보다 높은 fold %d/%d" % (
            m, f1, np.mean(store[m]["f1"]), np.std(store[m]["f1"]), acc, e, w, len(folds)))

    lines.append("\n[2] 길이(창 개수)별 정확도: 뒤쪽 창이 있는 긴 발화에서 얼마나 달라지나")
    lines.append("  %-12s %6s " % ("창 개수", "n") + " ".join("%7s" % m for m in METHODS))
    for lab, msk in (("1 (3~4초 미만)", nc_all == 1), ("2 (4~7초)", nc_all == 2), ("3개 이상(7초~)", nc_all >= 3),
                     ("2개 이상 전체", nc_all >= 2)):
        if msk.sum() == 0:
            continue
        lines.append("  %-12s %6d " % (lab, int(msk.sum())) + " ".join(
            "%7.3f" % float((res[m][0].argmax(1)[msk] == y_all[msk]).mean()) for m in METHODS))
    msk = nc_all >= 2
    if msk.sum() > 0:
        lines.append("  (2개 이상 파일만의 Macro F1) " + " ".join(
            "%s %.4f" % (m, P.macro_f1(y_all[msk], res[m][0].argmax(1)[msk], K)) for m in METHODS))

    lines.append("\n[3] 클래스별 F1 (전체 시험): first -> 가장 좋은 합치기")
    bestm = max(("mean", "wmean", "logit"), key=lambda m: res[m][2])
    pf1 = [f for f, _ in P.per_class_f1(y_all, res["first"][0].argmax(1), K)]
    pb = [f for f, _ in P.per_class_f1(y_all, res[bestm][0].argmax(1), K)]
    lines.append("  비교 방식: %s" % bestm)
    for c, n in enumerate(names):
        lines.append("  %-9s %.3f -> %.3f (%+.3f) | 긴 발화(창 2개 이상) 비율 %.0f%%" % (
            n, pf1[c], pb[c], pb[c] - pf1[c], 100 * float((nc_all[y_all == c] >= 2).mean())))

    pc = res[bestm][1]
    conf, pred = pc.max(1), pc.argmax(1)
    lines.append("\n[4] 신뢰도 구간표 (%s, 보정 후): 확신도 vs 실제 정답률" % bestm)
    lines.append("  확신도 구간      비율     실제 정답률")
    for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .8), (.8, 1.01)):
        mm = (conf >= lo) & (conf < hi)
        if mm.any():
            lines.append("  %.1f ~ %.1f   %6.1f%%     %6.1f%%  (n=%d)" % (
                lo, min(hi, 1.0), 100 * mm.mean(), 100 * (pred[mm] == y_all[mm]).mean(), int(mm.sum())))
    lines.append("\n해석 기준: 시험 파일이 수천 개라 Macro F1 ±0.01 이내 차이는 '변화 없음'. 6 fold 중 몇 개에서 높은지도 함께 본다.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_windows.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_windows.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
