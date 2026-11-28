"""
probe_spkcurve.py - 학습 화자 수를 늘리면 점수가 오르는가 (화자 수 곡선). DEV 만 사용, FINAL 안 봄, 새 추출 없음, numpy 만 사용.

각 DEV fold 의 시험 화자 S 에 대해, 학습 화자를 S 를 뺀 나머지 중 k 명(무작위 부분집합)으로 제한해 학습하고
같은 시험 파일(S 의 시험 역할 행)에서 Macro F1 을 잰다. k = 1, 2, 3, 4, ..., 전체. 검증 파일도 같은 화자 부분집합으로 제한한다.
설정은 probe_aug.py / probe_aug2.py 와 같다: 손실 wce, 정규화 N30 (시험 화자의 사용자 평균 표본 30개), 앞 3초 특징.

판정 규칙 (결과를 보기 전에 정함; fold 평균 Macro F1, k=3 대 k=전체)
  전체 - k3 >= +0.03 이고 6 fold 중 5개 이상에서 전체가 높음 : 화자 수가 병목 -> 화자를 더 모으는 것이 효과적일 가능성이 큼
  +0.01 ~ +0.03                                               : 완만한 이득 -> 화자 추가 효과는 있으나 크지 않음
  < +0.01                                                     : 평평 -> 화자 수를 늘려도 이득이 작음 (다른 종류의 다양성이 필요)
  참고로 k=4 -> 전체 구간의 기울기도 본다 (끝에서 계속 오르면 아직 포화되지 않은 것).
시드 잡음은 약 0.015 이므로 그 이내의 차이는 의미 없다. 약한 감정(ANXIOUS, FEAR, SURPRISE, HURRY)의 평균 F1 도 따로 보고한다.

쓰는 법 (cmd; probe_head.py 와 같은 폴더, ablehub-model)
  py probe_spkcurve.py --folds F0001 --draws 1 --seeds 1      (스모크: 시간 확인)
  py probe_spkcurve.py                                         (전체. 기본 draws 2, seeds 1, 약 1시간 안팎 예상)
만드는 파일: probe_spkcurve.txt
"""
import argparse
import csv
import glob
import os
import time

import numpy as np

import probe_improve as I
import probe_loso as P

N_USER = 30
WEAK = ["ANXIOUS", "FEAR", "SURPRISE", "HURRY"]


def pick_weighted(rows, y, natv, rng, n):
    cc = np.bincount(y[rows], minlength=len(natv)).astype(float)
    w = natv[y[rows]] / np.maximum(cc[y[rows]], 1)
    w = w / w.sum()
    return rows[rng.choice(len(rows), size=min(n, len(rows)), replace=False, p=w)]


def wmean(Xs, ys, natv, K):
    cc = np.bincount(ys, minlength=K).astype(float)
    w = natv[ys] / np.maximum(cc[ys], 1)
    w /= w.sum()
    return (Xs * w[:, None]).sum(0)


def class_f1(y, p, K):
    out = []
    for c in range(K):
        tp = np.sum((y == c) & (p == c)); fp = np.sum((y != c) & (p == c)); fn = np.sum((y == c) & (p != c))
        out.append(0.0 if tp == 0 else 2.0 * tp / (2 * tp + fp + fn))
    return np.array(out)


def run_curve(X, y, spk, rl_by_fold, is_new, natv, names, folds, draws, seeds, ks_arg=None, log=print):
    """X [N,d], y [N], spk [N], rl_by_fold {fold: [N] 'tr*'/'va'/'te'}, is_new [N] bool, natv [K].
    반환: res[fold][k] = (Macro F1 평균, 약한 감정 평균 F1), kmax_by_fold"""
    K = len(names)
    speakers = sorted(set(spk))
    weak_idx = [names.index(c) for c in WEAK if c in names]
    m_o = {s: wmean(X[(spk == s) & ~is_new], y[(spk == s) & ~is_new], natv, K) for s in speakers}
    Xn = X - np.stack([m_o[s] for s in spk])
    res, kmax_by = {}, {}
    t0 = time.time()
    for fi, S in enumerate(folds):
        rl = rl_by_fold[S]
        trm = np.array([r.startswith("tr") for r in rl]); vam = (rl == "va") & ~is_new; tem = (rl == "te") & ~is_new & (spk == S)
        cand = sorted(set(spk[trm]) - {S})
        kmax = len(cand)
        ks = sorted(set(k for k in (ks_arg or [1, 2, 3, 4, kmax]) if 1 <= k <= kmax) | {kmax})
        kmax_by[S] = kmax
        rg = np.random.RandomState(7000 + fi)
        rows_S = np.where((spk == S) & ~is_new)[0]
        pu = pick_weighted(rows_S, y, natv, rg, N_USER)
        T = X[tem] - X[pu].mean(0); yt = y[tem]
        res[S] = {}
        for k in ks:
            nd = 1 if k == kmax else draws
            subsets = [cand] if k == kmax else [sorted(rg.choice(cand, size=k, replace=False)) for _ in range(nd)]
            f_all, f_weak = [], []
            for sub in subsets:
                sm = np.isin(spk, sub)
                Xt, yt_ = Xn[trm & sm], y[trm & sm]
                Xv, yv = Xn[vam & sm], y[vam & sm]
                if len(Xv) == 0 or len(Xt) == 0:
                    continue
                for sd in range(seeds):
                    zs, _, _ = I.fit_mlp2(Xt, yt_, Xv, yv, [T], K, "wce", seed=sd)
                    pred = P.softmax(zs[0]).argmax(1)
                    f_all.append(P.macro_f1(yt, pred, K))
                    cf = class_f1(yt, pred, K)
                    f_weak.append(float(np.mean(cf[weak_idx])) if weak_idx else float("nan"))
            res[S][k] = (float(np.mean(f_all)), float(np.mean(f_weak)))
        log("  fold %s | %s | 경과 %.1f분" % (S, "  ".join("k%d %.3f" % (k, res[S][k][0]) for k in sorted(res[S])), (time.time() - t0) / 60))
    return res, kmax_by


def report(res, kmax_by, folds, draws, seeds):
    L = ["=== 화자 수 곡선 (DEV %d fold, 손실 wce, 정규화 N%d, 부분집합 %d회, 시드 %d개, FINAL 안 봄) ===" % (len(folds), N_USER, draws, seeds),
         "학습 화자 수 k 를 늘려 가며 시험 화자 한 명의 Macro F1 을 잼 (k=전체 는 fold 마다 %s 명)." % ("/".join(str(kmax_by[f]) for f in folds))]
    kall = sorted({k for f in folds for k in res[f]})
    # 'k=전체' 는 fold 마다 값이 다를 수 있어 별도 열로
    def val(f, k):
        if k == "all":
            return res[f][kmax_by[f]][0]
        return res[f][k][0] if k in res[f] else float("nan")
    cols = [k for k in kall if all(k in res[f] and k != kmax_by[f] for f in folds)] + ["all"]
    L.append("\n[1] Macro F1: fold 별 / 평균")
    L.append("  %-6s %s | 평균" % ("k", " ".join("%-6s" % f for f in folds)))
    means = {}
    for k in cols:
        v = [val(f, k) for f in folds]
        means[k] = float(np.nanmean(v))
        L.append("  %-6s %s | %.3f" % (str(k), " ".join("%-6.3f" % x for x in v), means[k]))
    L.append("\n[2] 약한 감정(ANXIOUS, FEAR, SURPRISE, HURRY) 평균 F1")
    for k in cols:
        v = [(res[f][kmax_by[f]][1] if k == "all" else res[f][k][1]) for f in folds]
        L.append("  k=%-4s %.3f" % (k, float(np.nanmean(v))))
    base_k = 3 if 3 in cols else cols[0]
    dg = np.array([val(f, "all") - val(f, base_k) for f in folds])
    higher = int((dg > 0).sum())
    d4 = [val(f, "all") - val(f, 4) for f in folds] if 4 in cols else []
    L.append("\n[3] 판정")
    L.append("  전체 - k%s: %+.4f (높은 fold %d/%d)%s" % (base_k, dg.mean(), higher, len(folds),
             ("   | k4 -> 전체: %+.4f" % float(np.mean(d4))) if d4 else ""))
    if dg.mean() >= 0.03 and higher >= min(5, len(folds)):
        v = "화자 수가 병목 -> 화자를 더 모으는 것이 효과적일 가능성이 큼"
    elif dg.mean() >= 0.01:
        v = "완만한 이득 -> 화자 추가 효과는 있으나 크지 않음"
    else:
        v = "평평 -> 화자 수를 늘려도 이득이 작음 (다른 종류의 다양성이 필요)"
    L.append("  => " + v)
    L.append("\n해석 기준: 시드 잡음 약 0.015 이내는 변화 없음. 학습 화자는 최대 5~7명이라 8명 이상으로의 외삽은 이 실험이 보장하지 않음.")
    return "\n".join(L)


def build_inputs(root, folds):
    """probe_aug2.py 에서 이미 실제 데이터로 동작이 확인된 로딩 순서를 그대로 쓴다."""
    import probe_big as B
    import probe_head as H
    with open(os.path.join(root, "feat_more_cap6000.csv"), newline="", encoding="utf-8-sig") as fh:
        ids6000 = {int(r["row_id"]) for r in csv.DictReader(fh)}
    LY, rid = H.load_layers(root, ids6000)
    y, names = B.load_labels(root, rid)
    spk, nat = I.read_meta(root, rid)
    X = H.feat_of(LY, "all"); del LY
    x2 = set()
    for p in sorted(glob.glob(os.path.join(root, "feats", B.XLSR + "_x2", "part_*.npz"))):
        x2.update(int(v) for v in np.load(p)["row_id"])
    is_new = np.array([int(r) in x2 and int(r) in ids6000 for r in rid])
    fold_names, roles = P.load_roles(root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    rl = {S: np.array([r[fold_names.index(S)] for r in R]) for S in folds}
    natv = np.array([nat[n] for n in names])
    return X, y, spk, rl, is_new, natv, list(names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용: " + f)
    t0 = time.time()
    X, y, spk, rl, is_new, natv, names = build_inputs(a.root, folds)
    print("행 %d | 화자 %s | 로드 %.1f분" % (len(y), sorted(set(spk)), (time.time() - t0) / 60))
    res, kmax_by = run_curve(X, y, spk, rl, is_new, natv, names, folds, a.draws, a.seeds)
    txt = report(res, kmax_by, folds, a.draws, a.seeds)
    print(txt)
    open(os.path.join(a.root, "probe_spkcurve.txt"), "w", encoding="utf-8").write(txt)
    print("\n저장: probe_spkcurve.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
