"""
probe_spknorm.py - 화자 정규화를 '서비스에서 쓸 수 있는 형태'로 다시 검증 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

앞 실험(probe_improve.py)에서 화자 평균 빼기는 이론 상한(+0.052, 6/6 fold)은 컸지만, 발화 N개로 만든 평균(N30: +0.010, N100: +0.024)은 약했고
NEUTRAL 이 -0.058 떨어졌다. 학습 화자의 평균은 '클래스를 고르게 맞춘 표본'으로, 시험 화자의 N개 평균은 '실제 분포(NEUTRAL 약 32%)'로 구해
평균의 구성이 달랐을 가능성이 있다 (가설). 이 스크립트가 그 가설을 포함해 다음을 고친다.
  1) 구성 맞추기 : 모든 화자 평균을 실제 분포 비율로 가중해서 구한다 (학습/시험 동일). 'natmean'
  2) 수축(shrinkage) : 사용자 평균 = (N*발화평균 + k*전체평균)/(N+k). 발화가 적을 때는 전체 평균에 가까워져 초기 성능 하락을 막는다. k = 0, 30.
     전체평균 = 시험 화자를 뺀 나머지 화자 평균들의 평균. N0 = 사용자 발화가 하나도 없을 때(전체 평균만 뺌).
  3) 추정 잡음에 강하게 학습 : 'noisy' = 학습 파일을 8묶음으로 나눠 묶음마다 무작위 N(10/30/100)개 발화 + 무작위 k(0/30)로 만든 평균을 빼서 학습
     (데이터 양은 그대로). 시험 때 쓰는 불완전한 평균과 학습 조건을 비슷하게 만든다.
  4) 표본 3번 뽑아 평균 : 발화 N개 표본은 매번 다르므로 3번 뽑은 F1 의 평균을 쓴다.
평가: DEV 6 fold, 시험B(시험 화자의 모든 시험 파일), 손실 wce x 시드 2 (확률 평균). base 는 같은 조건으로 다시 계산.

판정 기준 (미리 정함, 아래 'N30,k30' 을 기본 후보로 본다)
  채택(A)      : natmean 또는 noisy 의 N30,k30 이 base 보다 평균 +0.02 이상, 6 fold 중 5개 이상에서 높음
  조건부 채택(B): A 는 아니지만 N100,k30 이 평균 +0.02 이상, 5개 이상  -> 사용자 발화가 충분히 쌓인 뒤에만 적용
  버림         : 그 밖
  판정을 통과하면 4손실 x 시드 2 앙상블로 base 와 한 번 더 비교한다 (--no-ens 로 끔).

쓰는 법 (cmd; probe_improve.py, probe_big.py, probe_loso.py 와 같은 폴더)
  py probe_spknorm.py --folds F0001 --seeds 1 --no-ens     (스모크: 시간 측정)
  py probe_spknorm.py                                       (전체)

만드는 파일: probe_spknorm.txt
"""
import argparse
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P
import probe_improve as I

EPS = 1e-6
LOSSES = ["ce", "wce", "focal", "la"]
NS = (10, 30, 100)
KS = (0, 30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--no-ens", action="store_true")
    ap.add_argument("--gain", type=float, default=0.02, help="판정 기준: base 대비 평균 향상 (시험용으로만 바꿈)")
    ap.add_argument("--wins", type=int, default=5, help="판정 기준: 높은 fold 수 (시험용으로만 바꿈)")
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 보지 않음): " + f)

    t0 = time.time()
    X, rid, is_old = B.load_data(a.root)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    spk, nat = I.read_meta(a.root, rid)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    natv = np.array([nat[n] for n in names])
    speakers = sorted(set(spk))
    rows_of = {s: np.where(spk == s)[0] for s in speakers}

    # 화자별 자연 분포 가중치와 가중 평균
    wts, mu_nat = {}, {}
    for s in speakers:
        rr = rows_of[s]
        cc = np.bincount(y[rr], minlength=K).astype(float)
        w = natv[y[rr]] / np.maximum(cc[y[rr]], 1)
        wts[s] = w / w.sum()
        mu_nat[s] = (X[rr] * wts[s][:, None]).sum(0)
    spk_idx = np.array([speakers.index(s) for s in spk])
    Mnat = np.stack([mu_nat[s] for s in speakers])[spk_idx]
    Xnat = X - Mnat                                         # natmean 학습/검증용 (fold 와 무관)
    print("데이터 %d개, 차원 %d, 화자 %d명 | 로드 %.1f분" % (len(y), X.shape[1], len(speakers), (time.time() - t0) / 60))

    def sample_mean(S, N, seedkey):
        rr = rows_of[S]
        rg = np.random.RandomState(seedkey)
        sel = rg.choice(len(rr), size=min(N, len(rr)), replace=False, p=wts[S])
        return X[rr[sel]].mean(0)

    def user_mean(S, N, k, mu_g, seedkey):
        muN = sample_mean(S, N, seedkey)
        return (N * muN + k * mu_g) / (N + k) if (N + k) > 0 else mu_g

    def variants_for(S, fi):
        """시험 평가용 평균 벡터들: 이름 -> 평균. 표본 변형은 이름 끝에 draw 번호."""
        others = [s for s in speakers if s != S]
        mu_g = np.mean([mu_nat[s] for s in others], 0)
        out = {"full": mu_nat[S], "N0": mu_g}
        for N in NS:
            for k in KS:
                for d in range(a.draws):
                    out["N%dk%d_d%d" % (N, k, d)] = user_mean(S, N, k, mu_g, 5000 + fi * 100 + N * 3 + d)
        return out, mu_g

    def noisy_train(S, trm, vam, fi, mu_g):
        """학습 행은 8묶음으로 나눠 묶음마다 무작위 N/k 평균을 빼고, 검증 행은 화자 전체(자연 가중) 평균을 뺀다."""
        Xo = Xnat.copy()        # 검증 행은 이미 자연 가중 전체 평균을 뺀 상태
        rg = np.random.RandomState(777 + fi)
        for s in speakers:
            if s == S:
                continue
            ridx = rows_of[s][trm[rows_of[s]]]
            if len(ridx) == 0:
                continue
            grp = rg.randint(0, 8, size=len(ridx))
            mo = [s2 for s2 in speakers if s2 != S]
            mg = np.mean([mu_nat[s2] for s2 in mo], 0)
            for g in range(8):
                N = int(rg.choice(NS))
                k = int(rg.choice(KS))
                sel = ridx[grp == g]
                if len(sel):
                    Xo[sel] = X[sel] - user_mean(s, N, k, mg, int(rg.randint(0, 1 << 30)))
        return Xo

    TYPES = ["base", "natmean", "noisy"]

    def run_type(tp, fi, S, seeds, losses=("wce",)):
        k_ = fold_names.index(S)
        role = np.array([r[k_] for r in R])
        trm = np.array([s.startswith("tr") for s in role])
        vam, tem = role == "va", role == "te"
        if tp == "base":
            Xa, tests, vnames = X, [X[tem]], ["raw"]
        else:
            vm, mu_g = variants_for(S, fi)
            vnames = list(vm.keys())
            tests = [X[tem] - vm[v] for v in vnames]
            Xa = Xnat if tp == "natmean" else noisy_train(S, trm, vam, fi, mu_g)
        acc = {v: [] for v in vnames}
        for loss in losses:
            for sd_ in range(seeds):
                zs, _, _ = I.fit_mlp2(Xa[trm], y[trm], Xa[vam], y[vam], tests, K, loss, seed=sd_)
                for v, z in zip(vnames, zs):
                    acc[v].append(P.softmax(z))
        return {v: np.mean(acc[v], 0) for v in vnames}, y[tem]

    # 점수 저장: res[(type, 변형 그룹)] -> fold 별 F1 (표본 변형은 draw 평균)
    def group_of(v):
        return v.split("_d")[0]

    res = {}

    def record(res_, tp, out, yt):
        groups = {}
        for v, p in out.items():
            groups.setdefault(group_of(v), []).append(p)
        for g, ps in groups.items():
            r = res_.setdefault((tp, g), dict(f1=[], p=[], y=[]))
            r["f1"].append(float(np.mean([P.macro_f1(yt, p.argmax(1), K) for p in ps])))
            r["p"].append(ps)
            r["y"].append(yt)

    t1 = time.time()
    for fi, S in enumerate(folds):
        for tp in TYPES:
            out, yt = run_type(tp, fi, S, a.seeds)
            record(res, tp, out, yt)
        if fi == 0:
            el = (time.time() - t1) / 60
            print("  선별 첫 fold %s: %.1f분 -> 전체 약 %.1f분 (추정)" % (S, el, el * len(folds)))

    base = res[("base", "raw")]["f1"]
    lines = ["=== 화자 정규화 재검증 (DEV %d fold, 시드 %d, 표본 %d번 평균, 모델 1개 wce, FINAL 안 봄) ===" % (
        len(folds), a.seeds, a.draws)]
    lines.append("점수 = 시험B Macro F1 (fold 별), 평균, base 대비 차이, base 보다 높은 fold 수")
    lines.append("  %-18s %s | %-7s %-8s %s" % ("방식", " ".join("%-6s" % f for f in folds), "평균", "차이", "승"))

    def row(label, key):
        f1 = res[key]["f1"]
        w = sum(1 for p_, b_ in zip(f1, base) if p_ > b_)
        return "  %-18s %s | %-7.4f %+8.4f %d/%d" % (
            label, " ".join("%-6.3f" % v for v in f1), np.mean(f1), np.mean(f1) - np.mean(base), w, len(folds))

    lines.append(row("base", ("base", "raw")))
    order = ["full", "N0"] + ["N%dk%d" % (N, k) for N in NS for k in KS]
    for tp in ("natmean", "noisy"):
        for g in order:
            lab = "%s-%s%s" % (tp, g, " (상한)" if g == "full" else "")
            lines.append(row(lab, (tp, g)))

    def gate(key):
        f1 = res[key]["f1"]
        w = sum(1 for p_, b_ in zip(f1, base) if p_ > b_)
        d = np.mean(f1) - np.mean(base)
        return d, w, (d >= a.gain and w >= min(a.wins, len(folds)))

    prim = {(tp, g): gate((tp, g)) for tp in ("natmean", "noisy") for g in ("N30k30", "N100k30")}
    lines.append("\n판정 (기준: base 대비 평균 +0.02 이상 & fold 5개 이상)")
    for k, v in prim.items():
        lines.append("  %s-%s: %+.4f, 높은 fold %d -> %s" % (k[0], k[1], v[0], v[1], "통과" if v[2] else "미달"))
    a_ok = [k for k in prim if k[1] == "N30k30" and prim[k][2]]
    b_ok = [k for k in prim if k[1] == "N100k30" and prim[k][2]]
    if a_ok:
        pick = max(a_ok, key=lambda k: prim[k][0])
        verdict = "채택(A): %s-%s" % pick
    elif b_ok:
        pick = max(b_ok, key=lambda k: prim[k][0])
        verdict = "조건부 채택(B): %s-%s (사용자 발화가 충분히 쌓인 뒤에만)" % pick
    else:
        pick = None
        verdict = "버림 (기준 미달)"
    lines.append("  => " + verdict)

    # 클래스별: 가장 점수 높은 기본 후보와 base 비교
    bestk = max(prim, key=lambda k: prim[k][0])
    yall = np.concatenate(res[("base", "raw")]["y"])
    pb = np.concatenate([ps[0] for ps in res[("base", "raw")]["p"]]).argmax(1)
    fb = [f for f, _ in P.per_class_f1(yall, pb, K)]
    # 후보는 draw 별 평균 F1 이므로 클래스별은 draw 0 만으로 근사
    pc = np.concatenate([ps[0] for ps in res[bestk]["p"]]).argmax(1)
    fc = [f for f, _ in P.per_class_f1(yall, pc, K)]
    lines.append("\n클래스별 F1 (전체 합산, 표본 1번째 draw): base -> %s-%s" % bestk)
    for c, n in enumerate(names):
        lines.append("  %-9s %.3f -> %.3f (%+.3f)" % (n, fb[c], fc[c], fc[c] - fb[c]))

    # 앙상블 확인
    if pick is not None and not a.no_ens:
        tp, g = pick
        lines.append("\n앙상블 확인 (4손실 x 시드 %d): base vs %s-%s" % (a.seeds, tp, g))
        ens_res = {}
        t2 = time.time()
        for fi, S in enumerate(folds):
            for t_ in ("base", tp):
                out, yt = run_type(t_, fi, S, a.seeds, losses=LOSSES)
                if t_ == tp:
                    out = {v: p for v, p in out.items() if group_of(v) == g}
                record(ens_res, t_, out, yt)
            if fi == 0:
                el = (time.time() - t2) / 60
                print("  앙상블 첫 fold %.1f분 -> 약 %.1f분 (추정)" % (el, el * len(folds)))
        kb, kc = ("base", "raw"), (tp, g)
        yE = np.concatenate(ens_res[kb]["y"])
        for lab, key in (("base", kb), (tp + "-" + g, kc)):
            ps_list = list(zip(*[ens_res[key]["p"][i] for i in range(len(folds))]))
            overall = float(np.mean([P.macro_f1(yE, np.concatenate(pp).argmax(1), K) for pp in ps_list]))
            f1s = ens_res[key]["f1"]
            w = sum(1 for p_, b_ in zip(f1s, ens_res[kb]["f1"]) if p_ > b_)
            lines.append("  %-16s 전체 Macro F1 %.4f | fold 평균 %.4f±%.4f | base 보다 높은 fold %d/%d" % (
                lab, overall, np.mean(f1s), np.std(f1s), w, len(folds)))
        lines.append("  (참고: 앞 결과 base 앙상블 = 전체 0.4773 / fold 평균 0.4694±0.0730)")
    lines.append("\n해석 주의: 표본 평균은 사용자 발화 N개를 자연 분포 비율로 뽑은 것(라벨은 표본을 구성할 때만 사용, 분류에는 사용 안 함).")
    lines.append("실제 서비스에서는 사용자별 평균을 저장/갱신해야 하며, 발화 순서와 감정 편중(한 사용자가 한 감정만 연속 입력)에 따라 달라질 수 있다.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_spknorm.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_spknorm.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
