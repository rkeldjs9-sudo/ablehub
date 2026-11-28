"""
probe_big.py - 커진 학습 데이터(26,208개)로 불균형 처리 방식 비교 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

데이터
  XLSR 층 9~15 평균(meanstd, 2048차원). 기존 6,953개(feats\\WAV2VEC2_XLSR_300M, 층 9~15만 잘라 평균)
  + 이번에 추가한 19,255개(feats\\WAV2VEC2_XLSR_300M_x) = 26,208개.
  분할은 splits_v2.csv 그대로(화자 순환 + 문장 분리). 선택용 DEV 6개 fold 만 사용.

비교하는 것 (모두 같은 MLP 은닉 256, 같은 조기 종료)
  데이터 양   : OLD  = 기존 6,953개만으로 학습 (앞 결과와 같은 조건)
                BIG  = 26,208개로 학습
  불균형 처리 : ce    가중치 없음
                wce   클래스 역빈도 가중치
                focal 포컬 손실 (gamma 2)
                la    로짓 보정 손실 (logit adjustment, tau 1; 학습 때만 사전확률 반영)
점수 두 가지
  시험A = 기존 6,953개 중 시험 역할 파일 (앞 결과와 같은 시험 파일 -> 데이터 양 효과를 공정하게 비교)
  시험B = 추출한 전체 중 시험 역할 파일 (더 큰 시험 집합, 클래스 구성이 완전 균형은 아님)
시험 파일은 학습/검증에 쓰이지 않는다 (분할표가 화자와 문장을 분리).

쓰는 법 (cmd; probe_loso.py 와 같은 폴더)
  py probe_big.py --folds F0001 --variants wce        (1 fold, 시간 측정용 스모크)
  py probe_big.py                                      (전체: OLD+BIG x 4 방식)
  py probe_big.py --no-old                             (BIG 만)

만드는 파일: probe_big.txt
"""
import argparse
import csv
import glob
import os
import time

import numpy as np

import probe_loso as P

XLSR = "WAV2VEC2_XLSR_300M"
L_LO, L_HI = 9, 15        # 1부터 시작하는 층 번호 (양끝 포함)


def load_data(root):
    sub = P.load_subset(root)                       # (row_id, emotion, speaker) 기존 6,953
    old_ids = {r for r, _, _ in sub}
    F, OD, RID = P.load_feats(root, XLSR)           # 기존: 모든 층
    Xo = F[:, L_LO - 1:L_HI, :].astype(np.float32).mean(axis=1)
    del F
    parts = sorted(glob.glob(os.path.join(root, "feats", XLSR + "_x", "part_*.npz")))
    if not parts:
        raise SystemExit("추가 특징이 없습니다: feats\\%s_x" % XLSR)
    Xs, Rs = [], []
    for p in parts:
        z = np.load(p)
        lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in range(L_LO, L_HI + 1)]
        Xs.append(z["feats"][:, want, :].astype(np.float32).mean(axis=1))
        Rs.append(z["row_id"])
    X = np.concatenate([Xo] + Xs)
    rid = np.concatenate([RID] + Rs)
    _, first = np.unique(rid, return_index=True)    # 혹시 겹치면 첫 번째만
    keep = np.sort(first)
    X, rid = X[keep], rid[keep]
    is_old = np.array([r in old_ids for r in rid])
    return X, rid, is_old


def load_labels(root, rid):
    want = set(int(r) for r in rid)
    emo = {}
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            if i in want:
                emo[i] = r["emotion"]
    names = sorted(set(emo.values()))
    idx = {e: i for i, e in enumerate(names)}
    return np.array([idx[emo[int(r)]] for r in rid]), names


def fit_mlp(Xtr, ytr, Xva, yva, Xtests, K, loss, hidden=256, epochs=30, lr=1e-3, wd=1e-3,
            drop=0.3, bs=256, patience=5, seed=0, gamma=2.0, tau=1.0):
    rng = np.random.RandomState(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, V = (Xtr - mu) / sd, (Xva - mu) / sd
    Ts = [(T - mu) / sd for T in Xtests]
    n, d = A.shape
    cnt = np.bincount(ytr, minlength=K).astype(np.float64)
    prior = (cnt + 1.0) / (cnt.sum() + K)
    cw = np.where(cnt > 0, n / (K * np.maximum(cnt, 1)), 0.0).astype(np.float32)
    logprior = np.log(prior).astype(np.float32)
    W1 = (rng.randn(d, hidden) * np.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = (rng.randn(hidden, K) * np.sqrt(2.0 / hidden)).astype(np.float32)
    b2 = np.zeros(K, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    best, bestp, bad = -1.0, [p.copy() for p in params], 0

    def forward(X, train):
        h = np.maximum(X @ params[0] + params[1], 0)
        mask = None
        if train and drop > 0:
            mask = (rng.rand(*h.shape) > drop).astype(np.float32) / (1 - drop)
            h = h * mask
        return h, mask, h @ params[2] + params[3]

    for ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            xb, yb = A[idx], ytr[idx]
            h, mask, z = forward(xb, True)
            if loss == "la":
                z = z + tau * logprior
            p = P.softmax(z)
            pt = np.clip(p[np.arange(len(idx)), yb], 1e-7, 1.0)
            g = p.copy()
            g[np.arange(len(idx)), yb] -= 1.0
            if loss == "focal":
                c = (1 - pt) ** gamma - gamma * (1 - pt) ** (gamma - 1) * pt * np.log(pt)
                g *= c[:, None]
            if loss == "wce":
                g *= cw[yb][:, None]
            g = (g / len(idx)).astype(np.float32)
            gW2 = h.T @ g + wd * params[2]
            gb2 = g.sum(0)
            gh = g @ params[2].T
            if mask is not None:
                gh = gh * mask
            gh[h <= 0] = 0
            gW1 = xb.T @ gh + wd * params[0]
            gb1 = gh.sum(0)
            step += 1
            for i, gr in enumerate((gW1, gb1, gW2, gb2)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        if len(yva):
            sc = P.macro_f1(yva, forward(V, False)[2].argmax(1), K)
            if sc > best:
                best, bestp, bad = sc, [q.copy() for q in params], 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best >= 0:
        params[:] = bestp
    return [forward(T, False)[2] for T in Ts], best, ep + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--variants", nargs="*", default=["ce", "wce", "focal", "la"])
    ap.add_argument("--no-old", action="store_true")
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 보지 않음): " + f)

    t0 = time.time()
    X, rid, is_old = load_data(a.root)
    y, names = load_labels(a.root, rid)
    K = len(names)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    print("데이터 %d개 (기존 %d + 추가 %d), 차원 %d, 클래스 %d | 로드 %.1f분" % (
        len(y), int(is_old.sum()), int((~is_old).sum()), X.shape[1], K, (time.time() - t0) / 60))
    print("클래스별:", {n: int((y == i).sum()) for i, n in enumerate(names)})

    lines = ["=== 큰 데이터 비교 (XLSR 층9~15 평균, MLP 256; DEV %d fold; FINAL 안 봄) ===" % len(folds)]
    results = {}
    settings = [("BIG", False)] + ([] if a.no_old else [("OLD", True)])
    for setname, old_only in settings:
        for var in a.variants:
            tt = time.time()
            yA, pA, yB, pB, pfA, pfB, clsB = [], [], [], [], [], [], []
            for fi, S in enumerate(folds):
                k = fold_names.index(S)
                role = np.array([r[k] for r in R])
                trm = np.array([s.startswith("tr") for s in role])
                vam = role == "va"
                tem = role == "te"
                if old_only:
                    trm &= is_old
                    vam &= is_old
                teA = tem & is_old
                (zB, zA), vb, ep = fit_mlp(X[trm], y[trm], X[vam], y[vam], [X[tem], X[teA]], K, var)
                pb, pa = zB.argmax(1), zA.argmax(1)
                yB.append(y[tem]); pB.append(pb); pfB.append(P.macro_f1(y[tem], pb, K))
                yA.append(y[teA]); pA.append(pa); pfA.append(P.macro_f1(y[teA], pa, K))
                if fi == 0:
                    print("  [%s/%s] 첫 fold %s: 학습 %d개, 에폭 %d, %.1f분 -> 전체 약 %.1f분 (추정)" % (
                        setname, var, S, int(trm.sum()), ep, (time.time() - tt) / 60,
                        (time.time() - tt) / 60 * len(folds)))
            yA, pA, yB, pB = map(np.concatenate, (yA, pA, yB, pB))
            mA, mB = P.macro_f1(yA, pA, K), P.macro_f1(yB, pB, K)
            pc = [f for f, _ in P.per_class_f1(yB, pB, K)]
            results[(setname, var)] = (mA, mB, pfA, pfB, pc)
            line = "  %-4s %-6s 시험A(기존파일) %.4f (fold평균 %.4f±%.4f) | 시험B(전체) %.4f (fold평균 %.4f±%.4f) | %.1f분" % (
                setname, var, mA, np.mean(pfA), np.std(pfA), mB, np.mean(pfB), np.std(pfB), (time.time() - tt) / 60)
            print(line)
            lines.append(line)

    start = len(lines)
    lines.append("\n클래스별 F1 (시험B, DEV 합산)  " + " ".join("%-8s" % n[:8] for n in names))
    for key, (_, _, _, _, pc) in results.items():
        lines.append("  %-4s %-6s " % key + " ".join("%-8.3f" % v for v in pc))
    if ("BIG", "wce") in results and ("OLD", "wce") in results:
        wa = sum(1 for b, o in zip(results[("BIG", "wce")][2], results[("OLD", "wce")][2]) if b > o)
        lines.append("\n데이터 양 효과 (wce, 시험A): BIG %.4f vs OLD %.4f, fold %d/%d 에서 BIG 이 높음" % (
            results[("BIG", "wce")][0], results[("OLD", "wce")][0], wa, len(folds)))
    for ln in lines[start:]:
        print(ln)
    with open(os.path.join(a.root, "probe_big.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_big.txt")


if __name__ == "__main__":
    main()
