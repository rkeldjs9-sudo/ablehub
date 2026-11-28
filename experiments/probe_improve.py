"""
probe_improve.py - 모델 개선 1단계: 화자별 특징 정규화 + 특징 증강 + MLP 조정 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

기준(base): XLSR 층9~15 평균 특징(2048차원) + MLP 256, 클래스 가중 CE, 앞 3초만 (지금까지의 방식)
비교하는 것 (모두 DEV 6 fold, 시험B = 시험 화자의 모든 시험 파일, 같은 시험 파일)
  base    : 기준
  noise   : 학습 때 입력에 가우시안 잡음 (표준화된 특징 단위 0.3)
  mixup   : 학습 때 특징 mixup (alpha 0.4)
  wide    : MLP 은닉 512 + 드롭아웃 0.5
  smean   : 화자별 평균 빼기 (특징 - 그 화자의 평균)
  sms     : 화자별 평균/표준편차 정규화
  smean/sms 는 시험 화자의 통계를 어떻게 구하느냐를 달리해서 평가한다
     full : 그 화자의 추출된 파일 전부의 평균 (이론 상한. 서비스에서는 불가능)
     N10/N30/N100 : 그 화자 발화 N개로만 만든 평균 (서비스에서 '지금까지 들은 N개 발화'에 해당; 자연 분포 비율로 뽑음)
  학습 화자의 통계는 항상 그 화자 전체 파일로 구한다 (학습 데이터는 충분하므로).
  모델 선택용 '배포 가능' 후보는 N30 변형만 인정한다 (full 은 참고용 상한).

단계
  1) 선별: 각 방식 x 시드 2개(손실 wce) 의 확률 평균으로 비교 (빠름)
  2) 조합: 정규화(N30 에서 +0.005 이상, 6 fold 중 4 이상에서 좋아짐)와 학습 보강(noise/mixup/wide 중 같은 기준을 통과한 최고)이
     둘 다 통과하면 합친 방식도 평가
  3) 앙상블 확인(--no-ens 로 끌 수 있음): 가장 좋은 배포 가능 후보 vs base 를 4손실 x 시드 앙상블로 비교
     (앞 결과 'first' 0.4773 과 같은 구성이므로 base 앙상블이 0.47 안팎으로 재현되는지도 확인)
주의: 후보 약 7개 중 DEV 시험 점수로 고르므로 약간 낙관적이다. FINAL 은 여전히 안 봤다.
      N 개 발화 통계는 한 번 뽑은 표본이라 N10 은 특히 흔들린다.

쓰는 법 (cmd; probe_big.py, probe_loso.py 와 같은 폴더)
  py probe_improve.py --folds F0001 --seeds 1 --no-ens     (스모크: 시간 측정)
  py probe_improve.py                                       (전체)

만드는 파일: probe_improve.txt
"""
import argparse
import csv
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P

EPS = 1e-6
LOSSES = ["ce", "wce", "focal", "la"]
NS = (10, 30, 100)


def read_meta(root, rid):
    """행별 화자, 전체 데이터의 자연 클래스 분포."""
    want = set(int(r) for r in rid)
    spk, nat = {}, {}
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            nat[r["emotion"]] = nat.get(r["emotion"], 0) + 1
            if i in want:
                spk[i] = r["speaker_id"]
    tot = float(sum(nat.values()))
    return np.array([spk[int(r)] for r in rid]), {k: v / tot for k, v in nat.items()}


def fit_mlp2(Xtr, ytr, Xva, yva, Xtests, K, loss, hidden=256, epochs=30, lr=1e-3, wd=1e-3, drop=0.3,
             bs=256, patience=5, seed=0, gamma=2.0, tau=1.0, noise=0.0, mixup=0.0):
    """probe_big.fit_mlp 와 같은 학습 + (입력 잡음, mixup). noise=mixup=0 이면 fit_mlp 와 동일."""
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

    use_mix = mixup > 0 and loss != "focal"
    for ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            xb, yb = A[idx], ytr[idx]
            nb = len(idx)
            if noise > 0:
                xb = xb + (noise * rng.randn(*xb.shape)).astype(np.float32)
            lam = 1.0
            if use_mix:
                lam = float(rng.beta(mixup, mixup))
                pp = rng.permutation(nb)
                xb = lam * xb + (1 - lam) * xb[pp]
                yb2 = yb[pp]
            h, mask, z = forward(xb, True)
            if loss == "la":
                z = z + tau * logprior
            p = P.softmax(z)
            ar = np.arange(nb)
            if use_mix:
                w1 = cw[yb] if loss == "wce" else np.ones(nb, np.float32)
                w2 = cw[yb2] if loss == "wce" else np.ones(nb, np.float32)
                g = p * (lam * w1 + (1 - lam) * w2)[:, None]
                g[ar, yb] -= lam * w1
                g[ar, yb2] -= (1 - lam) * w2
            else:
                pt = np.clip(p[ar, yb], 1e-7, 1.0)
                g = p.copy()
                g[ar, yb] -= 1.0
                if loss == "focal":
                    c = (1 - pt) ** gamma - gamma * (1 - pt) ** (gamma - 1) * pt * np.log(pt)
                    g *= c[:, None]
                if loss == "wce":
                    g *= cw[yb][:, None]
            g = (g / nb).astype(np.float32)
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
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--no-ens", action="store_true")
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 보지 않음): " + f)

    t0 = time.time()
    X, rid, is_old = B.load_data(a.root)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    spk, nat = read_meta(a.root, rid)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    # 화자별 전체 통계
    mu_s, sd_s = {}, {}
    for s in sorted(set(spk)):
        mk = spk == s
        mu_s[s] = X[mk].mean(0)
        sd_s[s] = X[mk].std(0) + EPS
    Xm = X - np.stack([mu_s[s] for s in spk])
    Xs = Xm / np.stack([sd_s[s] for s in spk])
    print("데이터 %d개, 차원 %d, 화자 %d명 | 로드 %.1f분" % (len(y), X.shape[1], len(mu_s), (time.time() - t0) / 60))

    # 시험 화자의 N 개 발화 표본 (자연 분포 비율로 뽑음): 클래스 c 의 행 가중치 = 자연비율[c] / (그 화자 추출 행 수[c])
    def draw_idx(S, N, seedoff):
        rows = np.where(spk == S)[0]
        cc = np.bincount(y[rows], minlength=K).astype(float)
        w = np.array([nat[names[c]] for c in range(K)])[y[rows]] / np.maximum(cc[y[rows]], 1)
        w = w / w.sum()
        rg = np.random.RandomState(1234 + seedoff * 7 + N)
        return rows[rg.choice(len(rows), size=min(N, len(rows)), replace=False, p=w)]

    # 학습 방식 정의: 이름 -> (정규화, 학습 인자, 평가 변형 목록)
    TYPES = {
        "base":  dict(norm="none", kw={}, vars=["raw"]),
        "noise": dict(norm="none", kw=dict(noise=0.3), vars=["raw"]),
        "mixup": dict(norm="none", kw=dict(mixup=0.4), vars=["raw"]),
        "wide":  dict(norm="none", kw=dict(hidden=512, drop=0.5), vars=["raw"]),
        "smean": dict(norm="mean", kw={}, vars=["full", "N10", "N30", "N100"]),
        "sms":   dict(norm="ms", kw={}, vars=["full", "N30", "N100"]),
    }
    XTR = {"none": X, "mean": Xm, "ms": Xs}

    def test_feats(norm, var, S, tem, fi):
        Xt = X[tem]
        if norm == "none":
            return Xt
        if var == "full":
            mu, sd = mu_s[S], sd_s[S]
        else:
            N = int(var[1:])
            ii = draw_idx(S, N, fi)
            mu, sd = X[ii].mean(0), X[ii].std(0) + EPS
        return Xt - mu if norm == "mean" else (Xt - mu) / sd

    def run_type(tp, fi, S, seeds, losses=("wce",)):
        """한 fold: 시드/손실 평균 확률을 평가 변형별로 반환 {var: (n,K)} 와 정답."""
        cfg = TYPES[tp]
        k = fold_names.index(S)
        role = np.array([r[k] for r in R])
        trm = np.array([s.startswith("tr") for s in role])
        vam, tem = role == "va", role == "te"
        Xa = XTR[cfg["norm"]]
        tests = [test_feats(cfg["norm"], v, S, tem, fi) for v in cfg["vars"]]
        acc = {v: [] for v in cfg["vars"]}
        for loss in losses:
            for sd_ in range(seeds):
                zs, _, _ = fit_mlp2(Xa[trm], y[trm], Xa[vam], y[vam], tests, K, loss, seed=sd_, **cfg["kw"])
                for v, z in zip(cfg["vars"], zs):
                    acc[v].append(P.softmax(z))
        return {v: np.mean(acc[v], 0) for v in cfg["vars"]}, y[tem]

    res = {}                     # (type, var) -> {"f1": [...], "p": [...], "y": [...]}
    ytrue = {}                   # fold -> y

    def record(tp, out, yt, S):
        for v, p in out.items():
            r = res.setdefault((tp, v), dict(f1=[], p=[], y=[]))
            r["f1"].append(P.macro_f1(yt, p.argmax(1), K))
            r["p"].append(p)
            r["y"].append(yt)

    t1 = time.time()
    for fi, S in enumerate(folds):
        for tp in TYPES:
            out, yt = run_type(tp, fi, S, a.seeds)
            record(tp, out, yt, S)
        if fi == 0:
            el = (time.time() - t1) / 60
            print("  선별 첫 fold %s: %.1f분 -> 선별 전체 약 %.1f분 (추정)" % (S, el, el * len(folds)))
            if not a.no_ens:
                print("  (이후 조합 평가와 앙상블 확인이 추가로 약 %.0f~%.0f분 더 걸릴 수 있음 (추정))" % (
                    el * len(folds) * 0.3, el * len(folds) * 3.0))

    base = res[("base", "raw")]["f1"]
    lines = ["=== 모델 개선 1단계 (DEV %d fold, 시드 %d, 모델 1개 손실 wce, FINAL 안 봄) ===" % (len(folds), a.seeds)]
    lines.append("점수 = 시험B Macro F1 (fold 별), 평균, base 대비 차이, 6 fold 중 base 보다 높은 fold 수")
    lines.append("  %-14s %s | %-7s %-8s %s" % ("방식", " ".join("%-6s" % f for f in folds), "평균", "차이", "승"))

    def row(label, key):
        f1 = res[key]["f1"]
        w = sum(1 for p_, b_ in zip(f1, base) if p_ > b_)
        return "  %-14s %s | %-7.4f %+8.4f %d/%d" % (
            label, " ".join("%-6.3f" % v for v in f1), np.mean(f1), np.mean(f1) - np.mean(base), w, len(folds))

    for tp, cfg in TYPES.items():
        for v in cfg["vars"]:
            lab = tp if v == "raw" else "%s-%s%s" % (tp, v, " (상한)" if v == "full" else "")
            lines.append(row(lab, (tp, v)))

    def verdict(key):
        f1 = res[key]["f1"]
        w = sum(1 for p_, b_ in zip(f1, base) if p_ > b_)
        d = np.mean(f1) - np.mean(base)
        return d, w, (d >= 0.005 and w >= min(4, len(folds)))

    # 2) 조합
    nb = {k: verdict(k) for k in (("smean", "N30"), ("sms", "N30"))}
    norm_pick = max(nb, key=lambda k: nb[k][0])
    norm_ok = nb[norm_pick][2]
    tw = {k: verdict((k, "raw")) for k in ("noise", "mixup", "wide")}
    tw_pick = max(tw, key=lambda k: tw[k][0])
    tw_ok = tw[tw_pick][2]
    lines.append("\n통과 기준: base 대비 평균 +0.005 이상이고 fold 의 대부분(4개 이상)에서 높음")
    lines.append("  정규화 후보(N30): %s -> %s" % (
        ", ".join("%s-N30 %+.4f(%d)" % (k[0], v[0], v[1]) for k, v in nb.items()), "통과: " + norm_pick[0] if norm_ok else "통과 없음"))
    lines.append("  학습 보강 후보: %s -> %s" % (
        ", ".join("%s %+.4f(%d)" % (k, v[0], v[1]) for k, v in tw.items()), "통과: " + tw_pick if tw_ok else "통과 없음"))
    cand_keys = [("base", "raw"), ("noise", "raw"), ("mixup", "raw"), ("wide", "raw"), ("smean", "N30"), ("sms", "N30")]
    if norm_ok and tw_ok:
        TYPES["combo"] = dict(norm=TYPES[norm_pick[0]]["norm"], kw=dict(TYPES[tw_pick]["kw"]), vars=["N30"])
        for fi, S in enumerate(folds):
            out, yt = run_type("combo", fi, S, a.seeds)
            record("combo", out, yt, S)
        lines.append(row("combo(%s+%s)" % (norm_pick[0], tw_pick), ("combo", "N30")))
        cand_keys.append(("combo", "N30"))
    best_key = max(cand_keys, key=lambda k: np.mean(res[k]["f1"]))
    lines.append("  선별 1위(배포 가능 후보 중): %s%s, 평균 %.4f (base %.4f)" % (
        best_key[0], "" if best_key[1] == "raw" else "-" + best_key[1], np.mean(res[best_key]["f1"]), np.mean(base)))

    # 클래스별
    yall = np.concatenate(res[("base", "raw")]["y"])
    pb = np.concatenate(res[("base", "raw")]["p"]).argmax(1)
    pc = np.concatenate(res[best_key]["p"]).argmax(1)
    lines.append("\n클래스별 F1 (선별, 전체 합산): base -> %s" % best_key[0])
    fb = [f for f, _ in P.per_class_f1(yall, pb, K)]
    fc = [f for f, _ in P.per_class_f1(yall, pc, K)]
    for c, n in enumerate(names):
        lines.append("  %-9s %.3f -> %.3f (%+.3f)" % (n, fb[c], fc[c], fc[c] - fb[c]))

    # 3) 앙상블 확인
    dbest = np.mean(res[best_key]["f1"]) - np.mean(base)
    if not a.no_ens and best_key[0] != "base" and dbest >= 0.005:
        lines.append("\n앙상블 확인 (4손실 x 시드 %d): base vs %s%s" % (a.seeds, best_key[0], "" if best_key[1] == "raw" else "-" + best_key[1]))
        ens = {"base": dict(f1=[], p=[], y=[]), best_key[0]: dict(f1=[], p=[], y=[])}
        t2 = time.time()
        for fi, S in enumerate(folds):
            for tp in ("base", best_key[0]):
                out, yt = run_type(tp, fi, S, a.seeds, losses=LOSSES)
                v = best_key[1] if tp == best_key[0] else "raw"
                p = out[v]
                ens[tp]["f1"].append(P.macro_f1(yt, p.argmax(1), K))
                ens[tp]["p"].append(p)
                ens[tp]["y"].append(yt)
            if fi == 0:
                el = (time.time() - t2) / 60
                print("  앙상블 첫 fold %.1f분 -> 약 %.1f분 (추정)" % (el, el * len(folds)))
        yE = np.concatenate(ens["base"]["y"])
        for tp in ("base", best_key[0]):
            pe = np.concatenate(ens[tp]["p"])
            w = sum(1 for p_, b_ in zip(ens[tp]["f1"], ens["base"]["f1"]) if p_ > b_)
            lines.append("  %-8s 전체 Macro F1 %.4f | fold 평균 %.4f±%.4f | 정확도 %.3f | base 보다 높은 fold %d/%d" % (
                tp, P.macro_f1(yE, pe.argmax(1), K), np.mean(ens[tp]["f1"]), np.std(ens[tp]["f1"]),
                float((pe.argmax(1) == yE).mean()), w, len(folds)))
        lines.append("  (참고: 앞 결과 first 앙상블 = 전체 0.4773 / fold 평균 0.4694±0.0730)")
    elif not a.no_ens:
        lines.append("\n선별 1위가 base 보다 평균 +0.005 이상 높지 않아 앙상블 확인은 생략 (후보가 base 와 구별되지 않음).")
    lines.append("\n해석 기준: 평균 +0.01 이상 & 6 fold 중 4개 이상이면 '개선'. 그 이내는 변화 없음. FINAL 은 아직 안 봄.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_improve.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_improve.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
