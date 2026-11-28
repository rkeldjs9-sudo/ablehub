"""
probe_final_cfg.py - 최종 설정 확정 검사: 화자 정규화 x 3초 창 합치기 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

지금까지의 결과
  - 3초 창 합치기(wmean): +0.010 (정규화 없이, 6/6 fold)
  - 화자 정규화(자연 분포 가중 평균 빼기, natmean): N30 +0.043, N100 +0.050, 상한(전체 평균) +0.051 (모델 1개, 6/6 fold)
  이 둘을 같이 쓰면 이득이 겹치는지(=창 합치기가 정규화 위에서도 남는지), 사용자 발화가 몇 개 쌓이면 정규화를 켤지를 정한다.

검사하는 것 (모두 DEV 6 fold, 4손실 x 시드 앙상블, 시험 파일 동일)
  C0 base-first       : 정규화 없음, 앞 3초만 (기준)
  C1 base-wmean       : 정규화 없음, 3초 창 길이 가중 평균
  C2 natmean-first    : 정규화(사용자 발화 N개 평균, 수축 없음 k=0), 앞 3초만
  C3 natmean-wmean    : 정규화 + 3초 창 합치기 (뒤쪽 창 특징에서도 같은 평균을 뺀다)
  N = 5, 10, 20, 30, 50, 100 (발화 N개를 실제 분포 비율로 뽑은 표본, 표본 3번 평균) + 상한(전체 평균, 참고용)

판정 규칙 (결과를 보기 전에 정함)
  [창 합치기 유지]  C3(N30) 가 C2(N30) 보다 평균 +0.005 이상이고 6 fold 중 4개 이상에서 높으면 창 합치기를 최종 설정에 넣는다.
                     그렇지 않으면 정규화 위에서는 창 합치기 이득이 없다고 본다.
  [정규화 켜는 N*]  C3(N) 가 C1 보다 평균 +0.01 이상이고 5개 이상 fold 에서 높은 가장 작은 N 부터(그보다 큰 N 도 모두 만족해야 함)
                     서비스에서 정규화 모델을 쓴다. 그 미만에서는 base(C1) 를 쓴다.
  평균 차이가 ±0.01 이내이면 '변화 없음'으로 본다.

주의
  - 이 실험의 사용자 평균은 '발화 N개를 실제 분포 비율로 뽑은 표본'이다. 한 사용자가 같은 감정만 연속 입력하는 경우는 검증 안 됨.
  - 검증 파일 확률로 맞춘 온도 T 는 정규화 모델의 검증 행이 화자 전체 평균(자연 가중)을 뺀 상태라서 N 이 작은 경우에는 근사다.
  - 창 합치기 확률의 보정도 근사다 (검증 파일에는 뒤쪽 창이 없음).

쓰는 법 (cmd; probe_windows.py, probe_improve.py, probe_big.py, probe_loso.py, probe_ens.py 와 같은 폴더)
  py probe_final_cfg.py --folds F0001 --seeds 1 --draws 1       (스모크: 시간 측정)
  py probe_final_cfg.py                                          (전체)

만드는 파일: probe_final_cfg.txt
"""
import argparse
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P
import probe_ens as E
import probe_improve as I
import probe_windows as PW

LOSSES = ["ce", "wce", "focal", "la"]
GRID = (5, 10, 20, 30, 50, 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--draws", type=int, default=3)
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 보지 않음): " + f)

    t0 = time.time()
    X, rid, _ = B.load_data(a.root)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    spk, nat = I.read_meta(a.root, rid)
    Xw, Jw, Ww, Dw = PW.load_windows(a.root, rid)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    natv = np.array([nat[n] for n in names])
    speakers = sorted(set(spk))
    rows_of = {s: np.where(spk == s)[0] for s in speakers}

    wts, mu_nat = {}, {}
    for s in speakers:
        rr = rows_of[s]
        cc = np.bincount(y[rr], minlength=K).astype(float)
        w = natv[y[rr]] / np.maximum(cc[y[rr]], 1)
        wts[s] = w / w.sum()
        mu_nat[s] = (X[rr] * wts[s][:, None]).sum(0)
    spk_idx = np.array([speakers.index(s) for s in spk])
    Xnat = X - np.stack([mu_nat[s] for s in speakers])[spk_idx]
    print("데이터 %d개, 뒤쪽 창 %d개, 화자 %d명 | 로드 %.1f분" % (
        len(y), len(Jw), len(speakers), (time.time() - t0) / 60))

    def sample_mean(S, N, seedkey):
        rr = rows_of[S]
        rg = np.random.RandomState(seedkey)
        sel = rg.choice(len(rr), size=min(N, len(rr)), replace=False, p=wts[S])
        return X[rr[sel]].mean(0)

    def ensemble(Xa, trm, vam, tests):
        acc, n = None, 0
        for loss in LOSSES:
            for sd in range(a.seeds):
                zs, _, _ = I.fit_mlp2(Xa[trm], y[trm], Xa[vam], y[vam], tests, K, loss, seed=sd)
                ps = [P.softmax(z) for z in zs]
                acc = ps if acc is None else [u + v for u, v in zip(acc, ps)]
                n += 1
        return [u / n for u in acc]

    rec = {}                 # (type, group, agg) -> 폴드별 [draw 별 확률]
    ys, ncs = [], []
    Tcal = {"base": [], "natmean": []}
    t1 = time.time()
    for fi, S in enumerate(folds):
        k_ = fold_names.index(S)
        role = np.array([r[k_] for r in R])
        trm = np.array([s.startswith("tr") for s in role])
        vam, tem = role == "va", role == "te"
        tidx = np.where(tem)[0]
        local = {int(j): i for i, j in enumerate(tidx)}
        sel = np.array([i for i, j in enumerate(Jw) if int(j) in local], dtype=int)
        owner = np.array([local[int(Jw[i])] for i in sel], dtype=int)
        Xws, wd = Xw[sel], Dw[sel]
        yt = y[tem]
        ys.append(yt)

        # base
        p0, pw, pv = ensemble(X, trm, vam, [X[tem], Xws, X[vam]])
        agg, nc = PW.aggregate(p0, owner, pw, wd, len(tidx))
        ncs.append(nc)
        Tcal["base"].append(E.fit_temp(np.log(np.clip(pv, 1e-9, 1)), y[vam]))
        rec.setdefault(("base", "raw", "first"), []).append([agg["first"]])
        rec.setdefault(("base", "raw", "wmean"), []).append([agg["wmean"]])

        # natmean
        vm = {"full": mu_nat[S]}
        for N in GRID:
            for d in range(a.draws):
                vm["N%d_d%d" % (N, d)] = sample_mean(S, N, 9000 + fi * 1000 + N * 10 + d)
        vnames = list(vm)
        tests = []
        for v in vnames:
            tests += [X[tem] - vm[v], Xws - vm[v]]
        tests.append(Xnat[vam])
        out = ensemble(Xnat, trm, vam, tests)
        Tcal["natmean"].append(E.fit_temp(np.log(np.clip(out[-1], 1e-9, 1)), y[vam]))
        grp = {}
        for i, v in enumerate(vnames):
            g = v.split("_d")[0]
            ag, _ = PW.aggregate(out[2 * i], owner, out[2 * i + 1], wd, len(tidx))
            for m in ("first", "wmean"):
                grp.setdefault((g, m), []).append(ag[m])
        for (g, m), lst in grp.items():
            rec.setdefault(("natmean", g, m), []).append(lst)
        if fi == 0:
            el = (time.time() - t1) / 60
            print("  첫 fold %s: %.1f분 -> 전체 약 %.1f분 (추정)" % (S, el, el * len(folds)))

    yall = np.concatenate(ys)
    nc_all = np.concatenate(ncs)
    nF = len(folds)

    def fold_f1(key):
        return [float(np.mean([P.macro_f1(ys[fi], p.argmax(1), K) for p in rec[key][fi]])) for fi in range(nF)]

    def pooled(key):
        D = len(rec[key][0])
        return float(np.mean([P.macro_f1(yall, np.concatenate([rec[key][fi][d] for fi in range(nF)]).argmax(1), K)
                              for d in range(D)]))

    def pool0(key):
        return np.concatenate([rec[key][fi][0] for fi in range(nF)])

    C0, C1 = ("base", "raw", "first"), ("base", "raw", "wmean")
    F = {key: fold_f1(key) for key in rec}

    def wins(f, ref):
        return sum(1 for u, v in zip(f, ref) if u > v)

    lines = ["=== 최종 설정 검사: 화자 정규화(natmean, k=0) x 3초 창 합치기 (DEV %d fold, 시드 %d, 4손실 앙상블, 표본 %d번 평균, FINAL 안 봄) ===" % (
        nF, a.seeds, a.draws)]
    lines.append("시험 파일 %d개 | 창 1개 %d, 2개 %d, 3개 이상 %d" % (
        len(yall), int((nc_all == 1).sum()), int((nc_all == 2).sum()), int((nc_all >= 3).sum())))
    lines.append("\n[1] 시험 Macro F1: fold 별 / fold 평균 / 전체 합산 / C0 대비 차이 / C0 보다 높은 fold")
    lines.append("  %-24s %s | %-7s %-7s %-8s %s" % ("설정", " ".join("%-6s" % f for f in folds), "평균", "합산", "차이", "승"))

    def row(label, key):
        f = F[key]
        return "  %-24s %s | %-7.4f %-7.4f %+8.4f %d/%d" % (
            label, " ".join("%-6.3f" % v for v in f), np.mean(f), pooled(key), np.mean(f) - np.mean(F[C0]), wins(f, F[C0]), nF)

    lines.append(row("C0 base-first", C0))
    lines.append(row("C1 base-wmean", C1))
    for g in ["full"] + ["N%d" % N for N in GRID]:
        suffix = " (상한)" if g == "full" else ""
        lines.append(row("C2 natmean-%s-first%s" % (g, suffix), ("natmean", g, "first")))
        lines.append(row("C3 natmean-%s-wmean%s" % (g, suffix), ("natmean", g, "wmean")))

    lines.append("\n[2] 판정")
    k2, k3 = ("natmean", "N30", "first"), ("natmean", "N30", "wmean")
    d_win = np.mean(F[k3]) - np.mean(F[k2])
    w_win = wins(F[k3], F[k2])
    keep_win = d_win >= 0.005 and w_win >= min(4, nF)
    lines.append("  창 합치기 추가 효과 (정규화 N30 위에서, C3 - C2): %+.4f, 높은 fold %d/%d -> %s" % (
        d_win, w_win, nF, "창 합치기 유지" if keep_win else "정규화 위에서는 창 합치기 이득 없음 (변화 없음 범위)"))
    d_base_win = np.mean(F[C1]) - np.mean(F[C0])
    lines.append("  (참고) 정규화 없이 창 합치기 효과 (C1 - C0): %+.4f, 높은 fold %d/%d" % (d_base_win, wins(F[C1], F[C0]), nF))
    ref = ("natmean", "N30", "wmean") if keep_win else ("natmean", "N30", "first")
    refb = C1 if keep_win else C0
    lines.append("  정규화 켜는 N* 판정 (%s 대 %s 비교, 기준: +0.01 이상 & 5개 이상 fold):" % (
        "C3" if keep_win else "C2", "C1" if keep_win else "C0"))
    okN = {}
    for N in GRID:
        key = ("natmean", "N%d" % N, "wmean" if keep_win else "first")
        d = np.mean(F[key]) - np.mean(F[refb])
        w = wins(F[key], F[refb])
        okN[N] = d >= 0.01 and w >= min(5, nF)
        lines.append("    N=%-3d %+8.4f, 높은 fold %d/%d -> %s" % (N, d, w, nF, "통과" if okN[N] else "미달"))
    nstar = None
    for N in GRID:
        if all(okN[M] for M in GRID if M >= N):
            nstar = N
            break
    lines.append("  => 정규화 켜는 발화 수 N* = %s" % (str(nstar) if nstar is not None else "없음 (격자 안에서는 기준을 일관되게 통과하지 못함)"))
    best_pool = pooled(ref if nstar is not None else refb)
    lines.append("  => 최종 설정 후보: %s%s | 전체 합산 Macro F1 (N30 기준) %.4f / C0 %.4f" % (
        "정규화(N>=%s) + " % nstar if nstar is not None else "정규화 없음 + ",
        "3초 창 합치기" if keep_win else "앞 3초만", best_pool, pooled(C0)))

    lines.append("\n[3] 클래스별 F1 (전체 합산, 표본 첫 번째): C0 -> C1 -> C3(N30)")
    pc0, pc1, pc3 = (pool0(C0).argmax(1), pool0(C1).argmax(1), pool0(k3).argmax(1))
    f0 = [f for f, _ in P.per_class_f1(yall, pc0, K)]
    f1_ = [f for f, _ in P.per_class_f1(yall, pc1, K)]
    f3 = [f for f, _ in P.per_class_f1(yall, pc3, K)]
    lines.append("  %-9s %6s %6s %6s %8s" % ("클래스", "C0", "C1", "C3", "C3-C0"))
    for c, n in enumerate(names):
        lines.append("  %-9s %6.3f %6.3f %6.3f %+8.3f" % (n, f0[c], f1_[c], f3[c], f3[c] - f0[c]))

    lines.append("\n[4] 길이(창 개수)별 정확도 (표본 첫 번째)")
    lines.append("  %-14s %6s %7s %7s %7s" % ("창 개수", "n", "C0", "C1", "C3"))
    for lab, msk in (("1 (3~4초 미만)", nc_all == 1), ("2개 이상", nc_all >= 2)):
        if msk.sum() == 0:
            continue
        lines.append("  %-14s %6d %7.3f %7.3f %7.3f" % (
            lab, int(msk.sum()), float((pc0[msk] == yall[msk]).mean()), float((pc1[msk] == yall[msk]).mean()),
            float((pc3[msk] == yall[msk]).mean())))

    def calibrated(key, tp):
        return np.concatenate([P.softmax(np.log(np.clip(rec[key][fi][0], 1e-9, 1)) / Tcal[tp][fi]) for fi in range(nF)])

    lines.append("\n[5] 보정(온도 T)과 확신도 구간표 (표본 첫 번째, 근사)")
    for lab, key, tp in (("C1 base-wmean", C1, "base"), ("C3 natmean-N30-wmean", k3, "natmean")):
        pc = calibrated(key, tp)
        e, nll = E.ece_nll(pc, yall)
        lines.append("  %-22s ECE %.3f | NLL %.3f | T(fold) %s" % (
            lab, e, nll, " ".join("%.2f" % t for t in Tcal[tp])))
    pc = calibrated(k3, "natmean")
    conf, pred = pc.max(1), pc.argmax(1)
    lines.append("  C3 확신도 구간      비율     실제 정답률")
    for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .8), (.8, 1.01)):
        mm = (conf >= lo) & (conf < hi)
        if mm.any():
            lines.append("    %.1f ~ %.1f   %6.1f%%     %6.1f%%  (n=%d)" % (
                lo, min(hi, 1.0), 100 * mm.mean(), 100 * (pred[mm] == yall[mm]).mean(), int(mm.sum())))
    lines.append("\n해석 기준: Macro F1 평균 ±0.01 이내는 '변화 없음'. fold 별 승수도 함께 본다. 후보가 많아 DEV 점수로 고르면 약간 낙관적이다. FINAL 은 아직 안 봄.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_final_cfg.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_final_cfg.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
