"""
probe_extra.py - 이미 뽑은 특징으로 3가지 추가 비교 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)
  1) 여러 층 평균  : XLSR 층 9~15 평균, 층 9~21 평균  (한 층 대신 쓰면 더 안정적인가)
  2) 모델 이어붙임 : XLSR 층 11 + WavLM 층 5
  3) 작은 MLP      : 선형 대신 은닉층 1개 (256) 분류기
기준(A) = XLSR 층 11 meanstd 선형 (앞 결과 0.4286 이 다시 나와야 정상)

출력: 구성별 DEV 합산 Macro F1, fold 평균±표준편차, 기준 대비 fold별 승/패 (6개 fold 중 몇 개에서 이겼나)
  fold 6개는 표본이 작아서 승패가 5~6개 한쪽으로 쏠리지 않으면 '차이 없음'으로 본다.

쓰는 법 (cmd; probe_loso.py 와 같은 폴더)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py probe_extra.py
  py probe_extra.py --no-mlp          (MLP 생략, 더 빠름)

만드는 파일: probe_extra.txt
"""
import argparse
import os
import time

import numpy as np

import probe_loso as P

XLSR = "WAV2VEC2_XLSR_300M"
WAVLM = "WAVLM_BASE_PLUS"


def load_aligned(root, model, sub):
    F, OD, RID = P.load_feats(root, model)
    order = {r: i for i, r in enumerate(RID)}
    sel = np.array([order[r] for r, _, _ in sub])
    return F[sel]


def fit_predict_mlp(Xtr, ytr, Xva, yva, Xte, K, hidden=256, epochs=40, lr=1e-3, wd=1e-3,
                    drop=0.3, bs=128, patience=6, seed=0):
    rng = np.random.RandomState(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, V, T = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    n, d = A.shape
    cnt = np.bincount(ytr, minlength=K).astype(np.float64)
    cw = np.where(cnt > 0, n / (K * np.maximum(cnt, 1)), 0.0)
    W1 = rng.randn(d, hidden).astype(np.float32) * np.sqrt(2.0 / d)
    b1 = np.zeros(hidden, np.float32)
    W2 = rng.randn(hidden, K).astype(np.float32) * np.sqrt(2.0 / hidden)
    b2 = np.zeros(K, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    best, bestp, bad = -1.0, [p.copy() for p in params], 0

    def forward(X, train):
        h = np.maximum(X @ params[0] + params[1], 0)
        if train and drop > 0:
            mask = (rng.rand(*h.shape) > drop).astype(np.float32) / (1 - drop)
            h = h * mask
        else:
            mask = None
        return h, mask, h @ params[2] + params[3]

    for ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            xb, yb = A[idx], ytr[idx]
            h, mask, z = forward(xb, True)
            p = P.softmax(z)
            g = p
            g[np.arange(len(idx)), yb] -= 1.0
            g *= (cw[yb] / len(idx))[:, None]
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
                best, bestp, bad = sc, [p_.copy() for p_ in params], 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best >= 0:
        params[:] = bestp
    return forward(T, False)[2], best


def evaluate(X, y, roles_idx, fold_names, K, fitter):
    ys, ps, per_fold, vs = [], [], [], []
    for S in P.DEV:
        k = fold_names.index(S)
        tr = np.array([roles_idx[i][k].startswith("tr") for i in range(len(y))])
        va = np.array([roles_idx[i][k] == "va" for i in range(len(y))])
        te = np.array([roles_idx[i][k] == "te" for i in range(len(y))])
        z, vb = fitter(X[tr], y[tr], X[va], y[va], X[te], K)
        p = z.argmax(1)
        ys.append(y[te])
        ps.append(p)
        per_fold.append(P.macro_f1(y[te], p, K))
        vs.append(vb)
    return P.macro_f1(np.concatenate(ys), np.concatenate(ps), K), per_fold, float(np.mean(vs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--no-mlp", action="store_true")
    a = ap.parse_args()

    sub = P.load_subset(a.root)
    emos = sorted({e for _, e, _ in sub})
    K = len(emos)
    eidx = {e: i for i, e in enumerate(emos)}
    fold_names, roles = P.load_roles(a.root, [r for r, _, _ in sub])
    y = np.array([eidx[e] for _, e, _ in sub])
    roles_idx = [roles[r] for r, _, _ in sub]
    FX = load_aligned(a.root, XLSR, sub)
    FW = load_aligned(a.root, WAVLM, sub)

    def lay(F, li):                      # 1부터 시작하는 층, meanstd
        return F[:, li - 1, :].astype(np.float32)

    def lay_avg(F, lo, hi):
        return F[:, lo - 1:hi, :].astype(np.float32).mean(axis=1)

    cfgs = [
        ("A  XLSR 층11 (기준)", lambda: lay(FX, 11), "lin"),
        ("B  XLSR 층9~15 평균", lambda: lay_avg(FX, 9, 15), "lin"),
        ("C  XLSR 층9~21 평균", lambda: lay_avg(FX, 9, 21), "lin"),
        ("D  XLSR층11 + WavLM층5", lambda: np.concatenate([lay(FX, 11), lay(FW, 5)], axis=1), "lin"),
    ]
    if not a.no_mlp:
        cfgs += [("E  MLP: XLSR 층11", lambda: lay(FX, 11), "mlp"),
                 ("F  MLP: XLSR 층9~15 평균", lambda: lay_avg(FX, 9, 15), "mlp"),
                 ("G  MLP: XLSR층11 + WavLM층5", lambda: np.concatenate([lay(FX, 11), lay(FW, 5)], axis=1), "mlp")]

    lines = ["=== 추가 비교 (DEV 6 fold, 선택용; FINAL 은 보지 않음) ==="]
    print(lines[0])
    base_pf = None
    for name, mk, kind in cfgs:
        t0 = time.time()
        X = mk()
        fitter = (lambda Xa, ya, Xv, yv, Xt, K_: P.fit_predict(Xa, ya, Xv, yv, Xt, K_)) if kind == "lin" \
            else (lambda Xa, ya, Xv, yv, Xt, K_: fit_predict_mlp(Xa, ya, Xv, yv, Xt, K_))
        mf, pf, vm = evaluate(X, y, roles_idx, fold_names, K, fitter)
        if base_pf is None:
            base_pf = pf
            cmp_ = "(기준)"
        else:
            w = sum(1 for p_, b_ in zip(pf, base_pf) if p_ > b_)
            l = sum(1 for p_, b_ in zip(pf, base_pf) if p_ < b_)
            cmp_ = "기준 대비 fold %d승 %d패, 평균 차이 %+.4f" % (w, l, np.mean(pf) - np.mean(base_pf))
        line = "  %-26s DEV %.4f | fold 평균 %.4f ± %.4f | val %.4f | %s | %.1f분" % (
            name, mf, np.mean(pf), np.std(pf), vm, cmp_, (time.time() - t0) / 60)
        print(line)
        lines.append(line)
    lines.append("(기준 A 가 0.4286 근처로 재현되는지 먼저 확인할 것)")
    print(lines[-1])
    with open(os.path.join(a.root, "probe_extra.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_extra.txt")


if __name__ == "__main__":
    main()
