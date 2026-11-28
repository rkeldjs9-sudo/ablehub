"""
probe_aug2.py - 변형 복사본을 1배 넣을 때(B1)와 2배 넣을 때(B2)의 비교 (DEV 만, FINAL 안 봄). probe_aug.py 와 같은 시험 행/시험 방식.
  시험: 복사본1(_aug)의 시험 행 변형 특징 ('aug')과 원래 특징 ('orig'). 학습: B1 = 원래 + 복사본1, B2 = 원래 + 복사본1 + 복사본2(_aug2, 다른 시드).
필요: feats\\<모델>_aug, feats\\<모델>_aug2 (extract_aug.py --seed-base 5000 --tag _aug2). probe_aug.py 가 같은 폴더에 있어야 함.
쓰는 법: py probe_aug2.py            만드는 파일: probe_aug2.txt
판정(사전 명시): B2 가 B1 보다 변형 시험에서 +0.010 이상이고 6 fold 중 5개 이상 높을 때만 '2배가 낫다'. 아니면 1배로 충분.
"""
import argparse, csv, glob, os, time
import numpy as np
import probe_big as B
import probe_loso as P
import probe_improve as I
import probe_head as H
from probe_aug import N_USER, acc, pick_weighted


def load_copy(root, tag, idx_of):
    fs, ix = [], []
    for p in sorted(glob.glob(os.path.join(root, "feats", B.XLSR + tag, "part_*.npz"))):
        z = np.load(p); lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in range(B.L_LO, B.L_HI + 1)]
        ok = np.array([str(v) != "FAILED" and int(r) in idx_of for v, r in zip(z["recipe"], z["row_id"])])
        if ok.any():
            fs.append(z["feats"][:, want, :][ok].astype(np.float32).mean(axis=1)); ix += [idx_of[int(r)] for r in z["row_id"][ok]]
    if not fs:
        raise SystemExit("변형 특징이 없습니다: feats\\%s%s" % (B.XLSR, tag))
    return np.concatenate(fs), np.array(ix)


def wmean(Xs, ys, natv, K):
    cc = np.bincount(ys, minlength=K).astype(float)
    w = natv[ys] / np.maximum(cc[ys], 1); w /= w.sum()
    return (Xs * w[:, None]).sum(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd()); ap.add_argument("--folds", nargs="*", default=None); ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용: " + f)
    t0 = time.time()
    with open(os.path.join(a.root, "feat_more_cap6000.csv"), newline="", encoding="utf-8-sig") as fh:
        ids6000 = {int(r["row_id"]) for r in csv.DictReader(fh)}
    LY, rid = H.load_layers(a.root, ids6000)
    y, names = B.load_labels(a.root, rid); K = len(names)
    spk, nat = I.read_meta(a.root, rid); X = H.feat_of(LY, "all"); del LY
    x2 = set()
    for p in sorted(glob.glob(os.path.join(a.root, "feats", B.XLSR + "_x2", "part_*.npz"))):
        x2.update(int(v) for v in np.load(p)["row_id"])
    is_new = np.array([int(r) in x2 and int(r) in ids6000 for r in rid])
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    role = {S: np.array([r[fold_names.index(S)] for r in R]) for S in folds}
    natv = np.array([nat[n] for n in names]); speakers = sorted(set(spk))
    idx_of = {int(r): i for i, r in enumerate(rid)}
    X1, i1 = load_copy(a.root, "_aug", idx_of); X2, i2 = load_copy(a.root, "_aug2", idx_of)
    y1, s1, y2, s2 = y[i1], spk[i1], y[i2], spk[i2]
    print("원래 %d | 복사본1 %d | 복사본2 %d | 로드 %.1f분" % (len(rid), len(i1), len(i2), (time.time() - t0) / 60))
    m_o, m_1, m_2 = {}, {}, {}
    for s in speakers:
        r = np.where((spk == s) & ~is_new)[0]; m_o[s] = wmean(X[r], y[r], natv, K)
        r = np.where(s1 == s)[0]; m_1[s] = wmean(X1[r], y1[r], natv, K)
        r = np.where(s2 == s)[0]; m_2[s] = wmean(X2[r], y2[r], natv, K)
    Xn = X - np.stack([m_o[s] for s in spk]); X1n = X1 - np.stack([m_1[s] for s in s1]); X2n = X2 - np.stack([m_2[s] for s in s2])
    rows_o = {s: np.where((spk == s) & ~is_new)[0] for s in speakers}; rows_1 = {s: np.where(s1 == s)[0] for s in speakers}
    keys = ("B1_orig", "B1_aug", "B2_orig", "B2_aug"); out = {k: {"y": [], "p": []} for k in keys}; pf = {k: [] for k in keys}
    for fi, S in enumerate(folds):
        rl = role[S]; trm = np.array([r.startswith("tr") for r in rl]); vam = (rl == "va") & ~is_new
        r1, r2 = rl[i1], rl[i2]
        tr1 = np.array([r.startswith("tr") for r in r1]); va1 = r1 == "va"; te1 = r1 == "te"
        tr2 = np.array([r.startswith("tr") for r in r2]); va2 = r2 == "va"
        rg = np.random.RandomState(9000 + fi * 1000 + N_USER * 10)
        po, _ = pick_weighted(rows_o[S], y, natv, rg, N_USER); pa, _ = pick_weighted(rows_1[S], y1, natv, rg, N_USER)
        T_o = X[i1[te1]] - X[po].mean(0); T_a = X1[te1] - X1[pa].mean(0); yt = y1[te1]
        sets = {"B1": (np.concatenate([Xn[trm], X1n[tr1]]), np.concatenate([y[trm], y1[tr1]]),
                       np.concatenate([Xn[vam], X1n[va1]]), np.concatenate([y[vam], y1[va1]])),
                "B2": (np.concatenate([Xn[trm], X1n[tr1], X2n[tr2]]), np.concatenate([y[trm], y1[tr1], y2[tr2]]),
                       np.concatenate([Xn[vam], X1n[va1], X2n[va2]]), np.concatenate([y[vam], y1[va1], y2[va2]]))}
        for tag, (Xt, yt_, Xv, yv) in sets.items():
            pO, pG = 0, 0
            for sd in range(a.seeds):
                zs, _, _ = I.fit_mlp2(Xt, yt_, Xv, yv, [T_o, T_a], K, "wce", seed=sd)
                pO = pO + P.softmax(zs[0]) / a.seeds; pG = pG + P.softmax(zs[1]) / a.seeds
            for k, p in ((tag + "_orig", pO), (tag + "_aug", pG)):
                out[k]["y"].append(yt); out[k]["p"].append(p.argmax(1)); pf[k].append(P.macro_f1(yt, p.argmax(1), K))
        print("  fold %s | B1 orig %.3f aug %.3f | B2 orig %.3f aug %.3f | 경과 %.1f분" % (
            S, pf["B1_orig"][-1], pf["B1_aug"][-1], pf["B2_orig"][-1], pf["B2_aug"][-1], (time.time() - t0) / 60))
    L = ["=== 변형 1배(B1) 대 2배(B2) (DEV %d fold, 정규화 N%d, 시드 %d개 평균, FINAL 안 봄) ===" % (len(folds), N_USER, a.seeds),
         "  %-8s %s | 평균   정확도" % ("모델/시험", " ".join("%-6s" % f for f in folds))]
    for k in keys:
        yy = np.concatenate(out[k]["y"]); pp = np.concatenate(out[k]["p"])
        L.append("  %-8s %s | %.3f  %.3f" % (k, " ".join("%-6.3f" % v for v in pf[k]), np.mean(pf[k]), acc(yy, pp)))
    dg = np.array(pf["B2_aug"]) - np.array(pf["B1_aug"]); do = np.array(pf["B2_orig"]) - np.array(pf["B1_orig"])
    ok = dg.mean() >= 0.010 and int((dg > 0).sum()) >= min(5, len(folds))
    L.append("\n판정: 변형 시험 B2-B1 %+.4f (높은 fold %d/%d) | 원래 시험 %+.4f" % (dg.mean(), int((dg > 0).sum()), len(folds), do.mean()))
    L.append("  => " + ("2배가 낫다 (배포 학습에 --copies 2)" if ok else "2배의 이득이 기준에 못 미침 -> 1배로 충분"))
    for ln in L:
        print(ln)
    open(os.path.join(a.root, "probe_aug2.txt"), "w", encoding="utf-8").write("\n".join(L))
    print("\n저장: probe_aug2.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
