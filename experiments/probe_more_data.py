"""
probe_more_data.py - 추가로 뽑은 학습 데이터(feats\\...\\_x2, 22,933개)가 실제로 점수를 올리는가 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

설계 (새 데이터의 효과만 깨끗하게 보기 위해)
  - 시험 파일과 검증 파일은 '지금까지 쓰던 파일(old)' 로 고정한다. 새 파일은 학습 역할(tr) 인 것만 학습에 더한다.
  - 사용자 평균 표본(N30, N100), 4손실 x 시드 2 앙상블, 3초 창 합치기(wmean) 는 probe_final_cfg.py 와 똑같다.
  - old: 지금 데이터만으로 학습 (앞 결과의 C3 와 같은 값이 나와야 한다: 재현 확인)
    new: 지금 데이터 + 새 파일로 학습. 화자별 평균(학습 화자의 정규화에 쓰는 자연 분포 가중 평균)도 새 파일을 포함해 다시 구한다.
         시험 화자의 '사용자 평균 표본' 은 old 와 같은 파일에서 같은 방식으로 뽑는다(비교 조건 동일).

판정 규칙 (결과를 보기 전에 정함; 비교는 정규화 N30 + 창 합치기, fold 평균 Macro F1)
  new - old >= +0.01 이고 6 fold 중 5개 이상에서 new 가 높음 : 새 데이터 채택 (최종 학습에 포함)
  그 밖 : 이득이 확인되지 않음 -> 기존 데이터 유지 (프로토콜을 단순하게 유지)
  (참고용으로 클래스별 변화도 본다. 추가가 없는 FEAR/HURRY 가 상대 비중이 줄어 떨어지는지 확인)

쓰는 법 (cmd; probe_final_cfg.py 와 같은 폴더)
  py probe_more_data.py --folds F0001 --draws 3 --seeds 2     (스모크 겸 재현 확인: old 의 F0001 이 0.461 이어야 함)
  py probe_more_data.py                                        (전체)
  --newfrac 0.5 : 새 파일의 절반만 쓴 경우(클래스 비율 유지)도 볼 수 있음

만드는 파일: probe_more_data.txt
"""
import argparse
import glob
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P
import probe_improve as I
import probe_windows as PW

LOSSES = ["ce", "wce", "focal", "la"]
NS = (30, 100)


def load_more(root):
    parts = sorted(glob.glob(os.path.join(root, "feats", B.XLSR + "_x2", "part_*.npz")))
    if not parts:
        raise SystemExit("새 특징이 없습니다: feats\\%s_x2 (extract_more.py 먼저)" % B.XLSR)
    Xs, Rs = [], []
    for p in parts:
        z = np.load(p)
        lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in range(B.L_LO, B.L_HI + 1)]
        Xs.append(z["feats"][:, want, :].astype(np.float32).mean(axis=1))
        Rs.append(z["row_id"])
    return np.concatenate(Xs), np.concatenate(Rs), len(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--newfrac", type=float, default=1.0)
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 보지 않음): " + f)

    t0 = time.time()
    Xo, rid_o, _ = B.load_data(a.root)
    Xn, rid_n, nparts = load_more(a.root)
    dup = set(int(r) for r in rid_n) & set(int(r) for r in rid_o)
    if dup:
        keep = np.array([int(r) not in dup for r in rid_n])
        Xn, rid_n = Xn[keep], rid_n[keep]
        print("경고: 새 특징 중 기존과 겹치는 %d개는 뺌" % len(dup))
    _, first = np.unique(rid_n, return_index=True)
    first = np.sort(first)
    Xn, rid_n = Xn[first], rid_n[first]
    X = np.concatenate([Xo, Xn])
    rid = np.concatenate([rid_o, rid_n])
    is_new = np.concatenate([np.zeros(len(rid_o), bool), np.ones(len(rid_n), bool)])
    del Xo, Xn
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    spk, nat = I.read_meta(a.root, rid)
    Xw, Jw, Ww, Dw = PW.load_windows(a.root, rid)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    natv = np.array([nat[n] for n in names])
    speakers = sorted(set(spk))
    print("기존 %d개 + 새 %d개 (part %d개) = %d개 | 뒤쪽 창 %d개 | 로드 %.1f분" % (
        len(rid_o), len(rid_n), nparts, len(rid), len(Jw), (time.time() - t0) / 60))

    def stats(pool):
        rows, wts, mu = {}, {}, {}
        for s in speakers:
            rr = np.where((spk == s) & pool)[0]
            cc = np.bincount(y[rr], minlength=K).astype(float)
            w = natv[y[rr]] / np.maximum(cc[y[rr]], 1)
            rows[s], wts[s] = rr, w / w.sum()
            mu[s] = (X[rr] * wts[s][:, None]).sum(0)
        M = np.stack([mu[s] for s in speakers])[np.array([speakers.index(s) for s in spk])]
        return rows, wts, mu, X - M

    rows_o, wts_o, mu_o, Xnat_o = stats(~is_new)       # old: 기존 파일만으로 만든 화자 평균
    keepnew = np.ones(len(y), bool)
    if a.newfrac < 1.0:
        rg = np.random.RandomState(4242)
        keepnew = ~is_new
        for c in range(K):
            idx = np.where(is_new & (y == c))[0]
            if len(idx):
                keepnew[rg.permutation(idx)[:int(np.ceil(a.newfrac * len(idx)))]] = True
    pool_new = (~is_new) | (is_new & keepnew)
    rows_n, wts_n, mu_n, Xnat_n = stats(pool_new)       # new: 새 파일 포함

    def sample_mean(S, N, seedkey):                      # old/new 모두 같은 기존 파일에서 (비교 조건 동일)
        rr = rows_o[S]
        rg = np.random.RandomState(seedkey)
        sel = rg.choice(len(rr), size=min(N, len(rr)), replace=False, p=wts_o[S])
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

    rec = {}                       # (cfg, N, agg) -> 폴드별 [draw 별 확률]
    ys, ncs, ntr = [], [], {"old": [], "new": []}
    t1 = time.time()
    for fi, S in enumerate(folds):
        k_ = fold_names.index(S)
        role = np.array([r[k_] for r in R])
        trm_all = np.array([s.startswith("tr") for s in role])
        vam = (role == "va") & ~is_new
        tem = (role == "te") & ~is_new
        tr_o = trm_all & ~is_new
        tr_n = trm_all & pool_new
        ntr["old"].append(int(tr_o.sum())); ntr["new"].append(int(tr_n.sum()))
        tidx = np.where(tem)[0]
        local = {int(j): i for i, j in enumerate(tidx)}
        sel = np.array([i for i, j in enumerate(Jw) if int(j) in local], dtype=int)
        owner = np.array([local[int(Jw[i])] for i in sel], dtype=int)
        Xws, wd = Xw[sel], Dw[sel]
        ys.append(y[tem])
        vm = {}
        for N in NS:
            for d in range(a.draws):
                vm[(N, d)] = sample_mean(S, N, 9000 + fi * 1000 + N * 10 + d)
        keys = list(vm)
        tests = []
        for kk in keys:
            tests += [X[tem] - vm[kk], Xws - vm[kk]]
        for cfg, Xa, tr in (("old", Xnat_o, tr_o), ("new", Xnat_n, tr_n)):
            out = ensemble(Xa, tr, vam, tests + [Xa[vam]])
            grp = {}
            for i, (N, d) in enumerate(keys):
                ag, nc = PW.aggregate(out[2 * i], owner, out[2 * i + 1], wd, len(tidx))
                for m in ("first", "wmean"):
                    grp.setdefault((N, m), []).append(ag[m])
                if cfg == "old" and i == 0:
                    ncs.append(nc)
            for (N, m), lst in grp.items():
                rec.setdefault((cfg, N, m), []).append(lst)
        if fi == 0:
            el = (time.time() - t1) / 60
            print("  첫 fold %s: %.1f분 -> 전체 약 %.1f분 (추정) | 학습 파일 old %d / new %d" % (
                S, el, el * len(folds), ntr["old"][0], ntr["new"][0]))

    yall = np.concatenate(ys)
    nF = len(folds)

    def fold_f1(key):
        return [float(np.mean([P.macro_f1(ys[fi], p.argmax(1), K) for p in rec[key][fi]])) for fi in range(nF)]

    def pooled(key):
        D = len(rec[key][0])
        return float(np.mean([P.macro_f1(yall, np.concatenate([rec[key][fi][d] for fi in range(nF)]).argmax(1), K)
                              for d in range(D)]))

    def pool0(key):
        return np.concatenate([rec[key][fi][0] for fi in range(nF)])

    F = {k: fold_f1(k) for k in rec}
    lines = ["=== 새 학습 데이터 효과 (DEV %d fold, 시험/검증은 기존 파일로 고정, 시드 %d, 표본 %d번, 새 파일 사용 비율 %.0f%%, FINAL 안 봄) ===" % (
        nF, a.seeds, a.draws, 100 * a.newfrac)]
    lines.append("학습 파일 수 (fold 평균): old %.0f개, new %.0f개 | 시험 파일 %d개" % (
        np.mean(ntr["old"]), np.mean(ntr["new"]), len(yall)))
    lines.append("\n[1] 시험 Macro F1: fold 별 / 평균 / 합산 / new-old 차이 / new 가 높은 fold")
    lines.append("  %-22s %s | %-7s %-7s %-8s %s" % ("설정", " ".join("%-6s" % f for f in folds), "평균", "합산", "차이", "승"))
    for N in NS:
        for m in ("first", "wmean"):
            fo, fn = F[("old", N, m)], F[("new", N, m)]
            lines.append("  %-22s %s | %-7.4f %-7.4f" % (
                "old N%d %s" % (N, m), " ".join("%-6.3f" % v for v in fo), np.mean(fo), pooled(("old", N, m))))
            lines.append("  %-22s %s | %-7.4f %-7.4f %+8.4f %d/%d" % (
                "new N%d %s" % (N, m), " ".join("%-6.3f" % v for v in fn), np.mean(fn), pooled(("new", N, m)),
                np.mean(fn) - np.mean(fo), sum(1 for u, v in zip(fn, fo) if u > v), nF))
    lines.append("  (재현 확인: old N30 wmean 의 앞 결과 = F0001 0.461 F0002 0.523 F0003 0.623 F0004 0.638 M0001 0.517 M0002 0.414, 평균 0.5294, 합산 0.5349)")

    fo, fn = F[("old", 30, "wmean")], F[("new", 30, "wmean")]
    d = np.mean(fn) - np.mean(fo)
    w = sum(1 for u, v in zip(fn, fo) if u > v)
    lines.append("\n[2] 판정 (정규화 N30 + 창 합치기, new - old: %+.4f, 높은 fold %d/%d; 기준 +0.01 이상 & 5개 이상)" % (d, w, nF))
    if d >= 0.01 and w >= min(5, nF):
        lines.append("  => 새 데이터 채택 (최종 학습에 포함)")
    else:
        lines.append("  => 이득이 확인되지 않음 -> 기존 데이터 유지 (평균 차이 ±0.01 이내는 '변화 없음')")

    lines.append("\n[3] 클래스별 F1 (전체 합산, N30 wmean, 표본 첫 번째): old -> new")
    po = pool0(("old", 30, "wmean")).argmax(1)
    pn = pool0(("new", 30, "wmean")).argmax(1)
    fo_c = [f for f, _ in P.per_class_f1(yall, po, K)]
    fn_c = [f for f, _ in P.per_class_f1(yall, pn, K)]
    add = np.bincount(y[is_new & pool_new], minlength=K)
    lines.append("  %-9s %6s %6s %8s %10s" % ("클래스", "old", "new", "차이", "추가된 수"))
    for c, n in enumerate(names):
        lines.append("  %-9s %6.3f %6.3f %+8.3f %10d" % (n, fo_c[c], fn_c[c], fn_c[c] - fo_c[c], int(add[c])))
    lines.append("\n해석 기준: Macro F1 ±0.01 이내는 '변화 없음'. 클래스별 값은 클래스당 시험 파일이 적어 ±0.03 정도는 흔들릴 수 있음.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_more_data.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_more_data.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
