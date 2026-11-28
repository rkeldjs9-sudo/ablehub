"""
probe_more12k.py - cap 12000 으로 더 뽑은 학습 데이터가 cap 6000 대비 점수를 올리는가 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

probe_more_data.py 와 같은 설계에 '비교 기준'만 바꾼 것이다.
  mid  : 기존 파일 + cap 6000 때 뽑은 파일 (feat_more_cap6000.csv 의 row_id).  = 지금 채택한 데이터
  full : mid + 그 뒤 cap 12000 으로 더 뽑은 파일 (feats\\...\\_x2 의 나머지 + feats\\...\\_x3)
  (--with-old 를 주면 기존 파일만 쓰는 old 도 같이 돌림: 재현 확인용, 시간이 더 걸림)
  - 시험/검증 파일은 기존(old) 파일로 고정. 사용자 평균 표본(N30, N100)은 기존 파일에서 같은 방식으로 뽑음(비교 조건 동일).
  - 4손실 x 시드 2 앙상블, 3초 창 합치기(wmean), 정규화 natmean 은 probe_final_cfg.py / probe_more_data.py 와 똑같다.

판정 규칙 (결과를 보기 전에 정함; 비교는 정규화 N30 + 창 합치기, fold 평균 Macro F1, full - mid)
  >= +0.005 이고 6 fold 중 4개 이상에서 full 이 높음 : full 채택 (최종 학습에 포함)
  그 밖                                                : mid 유지 (더 단순하고 클래스 불균형이 덜함)
  (+0.005 는 앞서 cap 6000 때 채택 기준 +0.01 보다 낮다: 이번에는 추가 비용이 학습 시간뿐이고, 기대 이득이 작다고 미리 추정했기 때문.
   다만 이 크기는 측정 한계(약 ±0.01) 안쪽이므로 '채택'은 '확실한 개선'이 아니라 '손해는 없어 보임' 정도로 읽는다.)
  클래스별 변화도 본다: 추가가 없는 FEAR/HURRY 의 상대 비중이 더 줄어 떨어지는지 확인.

쓰는 법 (cmd; probe_final_cfg.py 와 같은 폴더)
  py probe_more12k.py --folds F0001 --draws 3 --seeds 2     (스모크: 시간 확인, 1 fold 결과는 판정 못 함)
  py probe_more12k.py                                        (전체)

만드는 파일: probe_more12k.txt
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
import probe_windows as PW

LOSSES = ["ce", "wce", "focal", "la"]
NS = (30, 100)
SUFFIXES = ("_x2", "_x3")


def load_more(root):
    parts = []
    for suf in SUFFIXES:
        parts += sorted(glob.glob(os.path.join(root, "feats", B.XLSR + suf, "part_*.npz")))
    if not parts:
        raise SystemExit("새 특징이 없습니다: feats\\%s_x2 / _x3 (extract_more.py 먼저)" % B.XLSR)
    Xs, Rs = [], []
    for p in parts:
        z = np.load(p)
        lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in range(B.L_LO, B.L_HI + 1)]
        Xs.append(z["feats"][:, want, :].astype(np.float32).mean(axis=1))
        Rs.append(z["row_id"])
    return np.concatenate(Xs), np.concatenate(Rs), len(parts)


def read_ids(path):
    if not os.path.exists(path):
        raise SystemExit("목록 파일이 없습니다: " + path)
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {int(r["row_id"]) for r in csv.DictReader(fh)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--with-old", action="store_true", help="기존 파일만 쓰는 old 도 같이 계산 (재현 확인)")
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 보지 않음): " + f)

    t0 = time.time()
    ids6000 = read_ids(os.path.join(a.root, "feat_more_cap6000.csv"))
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
    is_mid = is_new & np.array([int(r) in ids6000 for r in rid])
    is_more = is_new & ~is_mid
    del Xo, Xn
    n_mid, n_more = int(is_mid.sum()), int(is_more.sum())
    print("새 특징 %d개: cap 6000 목록에 있는 것 %d개 (목록 %d개), 그 뒤 추가분 %d개" % (
        len(rid_n), n_mid, len(ids6000), n_more))
    if n_mid < 0.99 * len(ids6000):
        print("경고: cap 6000 목록 중 특징이 없는 파일이 %d개 있습니다 (_x2 가 일부 지워졌는지 확인)." % (len(ids6000) - n_mid))
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    spk, nat = I.read_meta(a.root, rid)
    Xw, Jw, Ww, Dw = PW.load_windows(a.root, rid)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    natv = np.array([nat[n] for n in names])
    speakers = sorted(set(spk))
    print("기존 %d개 + 새 %d개 (part %d개) = %d개 | 뒤쪽 창 %d개 | 로드 %.1f분" % (
        len(rid) - len(rid_n), len(rid_n), nparts, len(rid), len(Jw), (time.time() - t0) / 60))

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

    pools = {"mid": ~is_new | is_mid, "full": np.ones(len(y), bool)}
    if a.with_old:
        pools = {"old": ~is_new, **pools}
    arms = list(pools)
    rows_o, wts_o, _, _ = stats(~is_new)               # 사용자 평균 표본은 항상 기존 파일에서
    Xnat = {}
    for k in arms:
        _, _, _, Xnat[k] = stats(pools[k])

    def sample_mean(S, N, seedkey):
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

    rec = {}
    ys = []
    ntr = {k: [] for k in arms}
    t1 = time.time()
    for fi, S in enumerate(folds):
        k_ = fold_names.index(S)
        role = np.array([r[k_] for r in R])
        trm_all = np.array([s.startswith("tr") for s in role])
        vam = (role == "va") & ~is_new
        tem = (role == "te") & ~is_new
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
        for cfg in arms:
            tr = trm_all & pools[cfg]
            ntr[cfg].append(int(tr.sum()))
            Xa = Xnat[cfg]
            tests = []
            for kk in keys:
                tests += [X[tem] - vm[kk], Xws - vm[kk]]
            out = ensemble(Xa, tr, vam, tests + [Xa[vam]])
            grp = {}
            for i, (N, d) in enumerate(keys):
                ag, _ = PW.aggregate(out[2 * i], owner, out[2 * i + 1], wd, len(tidx))
                for m in ("first", "wmean"):
                    grp.setdefault((N, m), []).append(ag[m])
            for (N, m), lst in grp.items():
                rec.setdefault((cfg, N, m), []).append(lst)
            if fi == 0:
                print("  첫 fold %s, %s 완료 (학습 %d개) | 경과 %.1f분" % (S, cfg, ntr[cfg][0], (time.time() - t1) / 60))
        if fi == 0:
            el = (time.time() - t1) / 60
            print("  첫 fold %s: %.1f분 -> 전체 약 %.1f분 (추정)" % (S, el, el * len(folds)))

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
    lines = ["=== cap 12000 추가 데이터 효과 (DEV %d fold, 시험/검증은 기존 파일로 고정, 시드 %d, 표본 %d번, FINAL 안 봄) ===" % (
        nF, a.seeds, a.draws)]
    lines.append("학습 파일 수 (fold 평균): " + ", ".join("%s %.0f개" % (k, np.mean(ntr[k])) for k in arms) +
                 " | 시험 파일 %d개 | 새 특징 중 cap6000분 %d, 그 뒤 추가분 %d" % (len(yall), n_mid, n_more))
    lines.append("\n[1] 시험 Macro F1: fold 별 / 평균 / 합산 / full-mid 차이 / full 이 높은 fold")
    lines.append("  %-22s %s | %-7s %-7s %-8s %s" % ("설정", " ".join("%-6s" % f for f in folds), "평균", "합산", "차이", "승"))
    for N in NS:
        for m in ("first", "wmean"):
            for k in arms:
                f_ = F[(k, N, m)]
                tail = ""
                if k == "full":
                    fm = F[("mid", N, m)]
                    tail = " %+8.4f %d/%d" % (np.mean(f_) - np.mean(fm), sum(1 for u, v in zip(f_, fm) if u > v), nF)
                lines.append("  %-22s %s | %-7.4f %-7.4f%s" % (
                    "%s N%d %s" % (k, N, m), " ".join("%-6.3f" % v for v in f_), np.mean(f_), pooled((k, N, m)), tail))
    lines.append("  (참고: cap 6000 결과 mid N30 wmean = F0001 0.495 F0002 0.545 F0003 0.634 F0004 0.657 M0001 0.499 M0002 0.432,"
                 " 평균 0.5439, 합산 0.5508 / N100 wmean 평균 0.5509, 합산 0.5557. 이 값이 mid 에서 재현돼야 함)")

    fm, ff = F[("mid", 30, "wmean")], F[("full", 30, "wmean")]
    d = np.mean(ff) - np.mean(fm)
    w = sum(1 for u, v in zip(ff, fm) if u > v)
    lines.append("\n[2] 판정 (정규화 N30 + 창 합치기, full - mid: %+.4f, 높은 fold %d/%d; 기준 +0.005 이상 & 4개 이상)" % (d, w, nF))
    if d >= 0.005 and w >= min(4, nF):
        lines.append("  => full 채택 (최종 학습에 포함). 단 +0.01 안쪽이면 '손해는 없어 보임' 정도로만 해석")
    else:
        lines.append("  => 이득이 확인되지 않음 -> mid(cap 6000) 유지 (평균 차이 ±0.01 이내는 '변화 없음')")

    lines.append("\n[3] 클래스별 F1 (전체 합산, N30 wmean, 표본 첫 번째): mid -> full, 클래스별 추가분")
    pm = pool0(("mid", 30, "wmean")).argmax(1)
    pf = pool0(("full", 30, "wmean")).argmax(1)
    fm_c = [f for f, _ in P.per_class_f1(yall, pm, K)]
    ff_c = [f for f, _ in P.per_class_f1(yall, pf, K)]
    add = np.bincount(y[is_more], minlength=K)
    lines.append("  %-9s %6s %6s %8s %10s" % ("클래스", "mid", "full", "차이", "추가된 수"))
    for c, n in enumerate(names):
        lines.append("  %-9s %6.3f %6.3f %+8.3f %10d" % (n, fm_c[c], ff_c[c], ff_c[c] - fm_c[c], int(add[c])))
    lines.append("\n해석 기준: Macro F1 ±0.01 이내는 '변화 없음'. 클래스별 값은 클래스당 시험 파일이 적어 ±0.03 정도는 흔들릴 수 있음.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_more12k.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_more12k.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
