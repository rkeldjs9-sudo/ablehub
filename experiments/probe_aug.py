"""
probe_aug.py - 마이크 환경을 흉내 낸 변형 음성에서 지금 모델이 얼마나 무너지고, 변형을 학습에 넣으면 회복되는가 (DEV 만, FINAL 안 봄, numpy 만 사용)

필요한 것: extract_aug.py 로 만든 feats\\<모델>_aug 폴더 (변형 특징), 기존 probe_head.py 와 같은 특징/분할 파일.
주의: 변형은 잡음/잔향/대역 제한/말 앞 무음/음량 변화를 '합성'한 것이다. 실제 노트북·휴대폰 마이크 녹음과 같다는 보장이 없으므로,
      이 결과만으로 '실제 마이크에서 좋아졌다'고 쓰지 않는다(그 판단에는 팀원 목소리를 직접 녹음한 시험 세트가 따로 필요).

비교 (모두 DEV fold 별, 손실 wce, 정규화 N30 (사용자 평균 표본 30개), 앞 3초 first)
  A : 지금 설정(변형 없이 학습한 모델)
  B : 학습에 '학습 역할 행의 변형본'도 함께 넣은 모델
  시험은 두 가지를 같은 행 집합에서 잰다 (변형 대상에 들어 있는 시험 역할 행만 쓰므로 fold 당 시험 파일이 수백 개로 적다)
    orig : 원래 음성 특징
    aug  : 같은 행의 변형 특징 (사용자 평균도 변형 발화 30개로 계산: 서비스에서는 사용자 평균도 마이크 녹음에서 나오기 때문)
보고: Macro F1 / 정확도 / 예측 분포(SAD 로 예측한 비율 포함) / A 와 B 의 차이.
판정 규칙 (결과를 보기 전에 정함)
  채택 후보 : B 가 A 보다 aug 시험에서 Macro F1 +0.010 이상이고 6 fold 중 5개 이상에서 높으며, orig 시험에서 -0.010 보다 더 나빠지지 않을 것.
  그 밖 : 변형 학습은 쓰지 않음. 시드 2개 평균을 쓰며 시드 잡음(앞선 실험에서 약 0.015)보다 작은 차이는 의미 없음.

쓰는 법 (cmd; probe_head.py 와 같은 폴더)
  py probe_aug.py --folds F0001 --seeds 1        (스모크: 시간 측정)
  py probe_aug.py                                 (전체)
만드는 파일: probe_aug.txt
"""
import argparse
import csv
import glob
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P
import probe_improve as I
import probe_head as H

N_USER = 30


def acc(y, p):
    return float(np.mean(y == p))


def pick_weighted(rows, y, natv, rng, n):
    cc = np.bincount(y[rows], minlength=len(natv)).astype(float)
    w = natv[y[rows]] / np.maximum(cc[y[rows]], 1)
    w = w / w.sum()
    return rows[rng.choice(len(rows), size=min(n, len(rows)), replace=False, p=w)], w


def evaluate(c, folds, seeds, log=print):
    """c: dict 배열 묶음 (probe_head 와 같은 뜻).
    X  [N,d] 원래 특징, y [N], spk [N], role [fold][N] ('tr*','va','te',...), is_new [N] bool, natv [K],
    Xa [M,d] 변형 특징, aidx [M] (X 의 행 번호)."""
    X, y, spk, natv, is_new = c["X"], c["y"], c["spk"], c["natv"], c["is_new"]
    Xa, aidx = c["Xa"], c["aidx"]
    K = len(natv)
    speakers = sorted(set(spk))
    spk_i = np.array([speakers.index(s) for s in spk])
    yA, spkA = y[aidx], spk[aidx]
    spkA_i = spk_i[aidx]
    rows_o = {s: np.where((spk == s) & ~is_new)[0] for s in speakers}
    rows_a = {s: np.where(spkA == s)[0] for s in speakers}
    mu_o = np.zeros((len(speakers), X.shape[1]), np.float32)
    mu_a = np.zeros_like(mu_o)
    for j, s in enumerate(speakers):
        rr = rows_o[s]
        cc = np.bincount(y[rr], minlength=K).astype(float)
        w = natv[y[rr]] / np.maximum(cc[y[rr]], 1); w /= w.sum()
        mu_o[j] = (X[rr] * w[:, None]).sum(0)
        ra = rows_a[s]
        ca = np.bincount(yA[ra], minlength=K).astype(float)
        wa = natv[yA[ra]] / np.maximum(ca[yA[ra]], 1); wa /= wa.sum()
        mu_a[j] = (Xa[ra] * wa[:, None]).sum(0)
    Xnat = X - mu_o[spk_i]
    XaNat = Xa - mu_a[spkA_i]

    out = {k: {"y": [], "p": []} for k in ("A_orig", "A_aug", "B_orig", "B_aug")}
    per_fold = {k: [] for k in out}
    t0 = time.time()
    for fi, S in enumerate(folds):
        role = c["role"][S]
        trm = np.array([r.startswith("tr") for r in role]); vam = (role == "va") & ~is_new; tem = (role == "te") & ~is_new
        roleA = role[aidx]
        trA = np.array([r.startswith("tr") for r in roleA]); vaA = roleA == "va"; teA = roleA == "te"
        if teA.sum() == 0:
            raise SystemExit("변형 시험 행이 없습니다: " + S)
        rg = np.random.RandomState(9000 + fi * 1000 + N_USER * 10)
        po, _ = pick_weighted(rows_o[S], y, natv, rg, N_USER)
        pa, _ = pick_weighted(rows_a[S], yA, natv, rg, N_USER)
        T_orig = X[aidx[teA]] - X[po].mean(0)
        T_aug = Xa[teA] - Xa[pa].mean(0)
        yt = yA[teA]
        XA, yA_ = Xnat[trm], y[trm]
        XB = np.concatenate([Xnat[trm], XaNat[trA]]); yB = np.concatenate([y[trm], yA[trA]])
        VA, yvA = Xnat[vam], y[vam]
        VB = np.concatenate([Xnat[vam], XaNat[vaA]]); yvB = np.concatenate([y[vam], yA[vaA]])
        res = {}
        for tag, (Xt, yt_, Xv, yv) in (("A", (XA, yA_, VA, yvA)), ("B", (XB, yB, VB, yvB))):
            pO, pG = 0, 0
            for sd in range(seeds):
                zs, _, _ = I.fit_mlp2(Xt, yt_, Xv, yv, [T_orig, T_aug], K, "wce", seed=sd)
                pO = pO + P.softmax(zs[0]) / seeds
                pG = pG + P.softmax(zs[1]) / seeds
            res[tag + "_orig"], res[tag + "_aug"] = pO, pG
        for k, p in res.items():
            out[k]["y"].append(yt); out[k]["p"].append(p.argmax(1))
            per_fold[k].append(P.macro_f1(yt, p.argmax(1), K))
        log("  fold %s 완료 | 시험 %d개 | A orig %.3f aug %.3f | B orig %.3f aug %.3f | 경과 %.1f분" % (
            S, len(yt), per_fold["A_orig"][-1], per_fold["A_aug"][-1], per_fold["B_orig"][-1], per_fold["B_aug"][-1],
            (time.time() - t0) / 60))
    return out, per_fold


def report(out, per_fold, names, folds, seeds):
    K = len(names)
    sad = names.index("SAD") if "SAD" in names else None
    nF = len(folds)
    L = ["=== 마이크 환경 변형 시험 (DEV %d fold, 정규화 N%d, 앞 3초 first, 시드 %d개 평균, FINAL 안 봄) ===" % (nF, N_USER, seeds)]
    yall = np.concatenate(out["A_orig"]["y"])
    L.append("시험 파일 %d개 (변형 대상에 포함된 시험 역할 행만, fold 합)" % len(yall))
    L.append("\n[1] Macro F1 : fold 별 / 평균 / 합산 / 정확도 / SAD 로 예측한 비율 (정답 중 SAD 비율 %.1f%%)" % (
        100 * np.mean(yall == sad) if sad is not None else float("nan")))
    L.append("  %-7s %s | %-6s %-6s %-6s %s" % ("모델/시험", " ".join("%-6s" % f for f in folds), "평균", "합산", "정확도", "SAD예측%"))
    for k in ("A_orig", "A_aug", "B_orig", "B_aug"):
        y = np.concatenate(out[k]["y"]); p = np.concatenate(out[k]["p"])
        L.append("  %-8s %s | %-6.3f %-6.3f %-6.3f %s" % (
            k, " ".join("%-6.3f" % v for v in per_fold[k]), np.mean(per_fold[k]), P.macro_f1(y, p, K), acc(y, p),
            "%.1f" % (100 * np.mean(p == sad)) if sad is not None else "-"))
    dA = np.mean(per_fold["A_aug"]) - np.mean(per_fold["A_orig"])
    L.append("\n[2] 변형으로 인한 하락 (A: 원래 -> 변형 시험): %+.3f" % dA)
    L.append("    예측 분포가 어느 클래스로 쏠렸는가 (A, 변형 시험): 예측 비율 / 정답 비율 가 큰 순서 3개")
    yA, pA = np.concatenate(out["A_aug"]["y"]), np.concatenate(out["A_aug"]["p"])
    ratio = [(np.mean(pA == k) / max(np.mean(yA == k), 1e-9), k) for k in range(K) if np.mean(yA == k) > 0]
    for r, k in sorted(ratio, reverse=True)[:3]:
        L.append("      %-9s 예측 %.1f%% / 정답 %.1f%% (x%.1f)" % (names[k], 100 * np.mean(pA == k), 100 * np.mean(yA == k), r))
    L.append("\n[3] 판정 (B 가 A 보다)")
    dg = np.array(per_fold["B_aug"]) - np.array(per_fold["A_aug"])
    do = np.array(per_fold["B_orig"]) - np.array(per_fold["A_orig"])
    w = int((dg > 0).sum())
    ok = dg.mean() >= 0.010 and w >= min(5, nF) and do.mean() >= -0.010
    L.append("  변형 시험: %+.4f (높은 fold %d/%d) | 원래 시험: %+.4f" % (dg.mean(), w, nF, do.mean()))
    L.append("  => " + ("후보 (실제 마이크 시험 세트로 한 번 더 확인한 뒤 채택 여부 결정)" if ok else "기준 미달 -> 변형 학습은 쓰지 않음"))
    L.append("\n해석 기준: 시험 파일이 fold 당 수백 개라 Macro F1 +-0.02 이내는 '변화 없음'. 합성 변형은 실제 마이크와 같다는 보장이 없음.")
    return L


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
    p6 = os.path.join(a.root, "feat_more_cap6000.csv")
    with open(p6, newline="", encoding="utf-8-sig") as fh:
        ids6000 = {int(r["row_id"]) for r in csv.DictReader(fh)}
    LY, rid = H.load_layers(a.root, ids6000)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    spk, nat = I.read_meta(a.root, rid)
    X = H.feat_of(LY, "all")
    del LY
    x2_ids = set()
    for p in sorted(glob.glob(os.path.join(a.root, "feats", B.XLSR + "_x2", "part_*.npz"))):
        x2_ids.update(int(v) for v in np.load(p)["row_id"])
    is_new = np.array([int(r) in x2_ids and int(r) in ids6000 for r in rid])
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    role = {S: np.array([r[fold_names.index(S)] for r in R]) for S in folds}
    natv = np.array([nat[n] for n in names])
    # 변형 특징
    idx_of = {int(r): i for i, r in enumerate(rid)}
    aidx, feats = [], []
    parts = sorted(glob.glob(os.path.join(a.root, "feats", B.XLSR + "_aug", "part_*.npz")))
    if not parts:
        raise SystemExit("변형 특징(feats\\%s_aug)이 없습니다. extract_aug.py 를 먼저 끝내세요." % B.XLSR)
    for p in parts:
        z = np.load(p)
        lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in range(B.L_LO, B.L_HI + 1)]
        ok = np.array([str(v) != "FAILED" and int(r) in idx_of for v, r in zip(z["recipe"], z["row_id"])])
        if not ok.any():
            continue
        feats.append(z["feats"][:, want, :][ok].astype(np.float32).mean(axis=1))
        aidx += [idx_of[int(r)] for r in z["row_id"][ok]]
    Xa = np.concatenate(feats)
    aidx = np.array(aidx)
    print("원래 %d행 | 변형 %d행 (%d part) | 로드 %.1f분" % (len(rid), len(aidx), len(parts), (time.time() - t0) / 60))
    c = dict(X=X, y=y, spk=spk, natv=natv, is_new=is_new, role=role, Xa=Xa, aidx=aidx)
    out, per_fold = evaluate(c, folds, a.seeds)
    L = report(out, per_fold, names, folds, a.seeds)
    for ln in L:
        print(ln)
    with open(os.path.join(a.root, "probe_aug.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("\n저장: probe_aug.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
