"""
probe_datacurve.py - 학습 데이터를 더 모으면 좋아지는가 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

현재 최종 후보 설정(화자 정규화 natmean N30 + 3초 창 합치기 wmean, 4손실 앙상블)에서
학습 파일을 클래스 비율 그대로 25%, 50%, 100% 로 줄여 점수가 어떻게 변하는지 본다. 시험/검증 파일은 그대로.

판정 규칙 (결과를 보기 전에 정함; 기준은 fold 평균 Macro F1 의 50% -> 100% 차이)
  < +0.01          : 데이터를 더 모아도 효과가 작다 -> 추가 추출 안 하고 설정 고정
  +0.01 ~ +0.02    : 애매 -> 이득이 작으므로 추가 추출을 권하지 않음 (클래스별 표로 SURPRISE/DOUBT 만 따로 확인)
  >= +0.02 (그리고 6 fold 중 5개 이상에서 오름) : 추가 추출이 가치 있다

해석 주의
  - 100% 는 지금 26,208개 전체다. 50% -> 100% 는 데이터가 '두 배'가 되는 효과이고, 실제로 추가할 수 있는 SURPRISE/DOUBT 파일은
    두 배보다 훨씬 적다 (정확한 개수는 추출 전이라 미확인). 그러므로 이 기울기는 추가 효과의 '상한에 가까운' 값으로 본다.
  - 행을 줄이는 것은 화자 수를 줄이는 것이 아니다 (화자 7명은 그대로, 화자당 발화 수만 줄어듦). 새 파일 추가는 같은 종류의 변화다.
  - 클래스 비율을 유지해서 줄이므로 FEAR/HURRY 같은 소수 클래스는 더 적어진다.

쓰는 법 (cmd; probe_final_cfg.py 와 같은 폴더)
  py probe_datacurve.py --folds F0001 --draws 1 --subs 1      (스모크: 시간 측정)
  py probe_datacurve.py                                        (전체)

만드는 파일: probe_datacurve.txt
"""
import argparse
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P
import probe_improve as I
import probe_windows as PW

LOSSES = ["ce", "wce", "focal", "la"]
FRACS = (0.25, 0.5, 1.0)
N_USER = 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--draws", type=int, default=3, help="사용자 평균 표본 반복 수")
    ap.add_argument("--subs", type=int, default=2, help="100%% 미만에서 학습 부분집합을 뽑는 횟수")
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
    print("데이터 %d개, 뒤쪽 창 %d개 | 로드 %.1f분" % (len(y), len(Jw), (time.time() - t0) / 60))

    def sample_mean(S, N, seedkey):
        rr = rows_of[S]
        rg = np.random.RandomState(seedkey)
        sel = rg.choice(len(rr), size=min(N, len(rr)), replace=False, p=wts[S])
        return X[rr[sel]].mean(0)

    def subset(trm, frac, seed):
        if frac >= 1.0:
            return trm.copy()
        rg = np.random.RandomState(31337 + seed)
        out = np.zeros_like(trm)
        for c in range(K):
            idx = np.where(trm & (y == c))[0]
            if len(idx) == 0:
                continue
            n = max(1, int(np.ceil(frac * len(idx))))
            out[rg.permutation(idx)[:n]] = True
        return out

    rec = {fr: [] for fr in FRACS}          # fr -> 폴드별 [조합별 확률]
    ys = []
    counts = {}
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
        ys.append(y[tem])
        mus = [sample_mean(S, N_USER, 9000 + fi * 1000 + d) for d in range(a.draws)]
        tests = []
        for m in mus:
            tests += [X[tem] - m, Xws - m]
        for fr in FRACS:
            combos = []
            for sub in (range(a.subs) if fr < 1.0 else [0]):
                tm = subset(trm, fr, sub * 100 + fi)
                if fi == 0 and sub == 0:
                    counts[fr] = np.bincount(y[tm], minlength=K)
                acc, n = None, 0
                for loss in LOSSES:
                    zs, _, _ = I.fit_mlp2(Xnat[tm], y[tm], Xnat[vam], y[vam], tests, K, loss, seed=0)
                    ps = [P.softmax(z) for z in zs]
                    acc = ps if acc is None else [u + v for u, v in zip(acc, ps)]
                    n += 1
                out = [u / n for u in acc]
                for d in range(a.draws):
                    ag, _ = PW.aggregate(out[2 * d], owner, out[2 * d + 1], wd, len(tidx))
                    combos.append(ag["wmean"])
            rec[fr].append(combos)
        if fi == 0:
            el = (time.time() - t1) / 60
            print("  첫 fold %s: %.1f분 -> 전체 약 %.1f분 (추정)" % (S, el, el * len(folds)))

    yall = np.concatenate(ys)
    nF = len(folds)

    def fold_f1(fr):
        return [float(np.mean([P.macro_f1(ys[fi], p.argmax(1), K) for p in rec[fr][fi]])) for fi in range(nF)]

    def pooled_list(fr):
        J = len(rec[fr][0])
        return [np.concatenate([rec[fr][fi][j] for fi in range(nF)]) for j in range(J)]

    F = {fr: fold_f1(fr) for fr in FRACS}
    lines = ["=== 데이터 양 곡선 (DEV %d fold, 정규화 N%d + 창 합치기, 4손실 앙상블 시드 1, 표본 %d번, 부분집합 %d번, FINAL 안 봄) ===" % (
        nF, N_USER, a.draws, a.subs)]
    lines.append("학습 파일 수 (첫 fold 기준): " + ", ".join(
        "%d%% = %d개" % (int(fr * 100), int(counts[fr].sum())) for fr in FRACS))
    lines.append("\n[1] 시험 Macro F1: fold 별 / 평균 / 합산 / 앞 단계 대비 차이 / 앞 단계보다 높은 fold")
    lines.append("  %-6s %s | %-7s %-7s %-8s %s" % ("학습량", " ".join("%-6s" % f for f in folds), "평균", "합산", "차이", "승"))
    prev = None
    for fr in FRACS:
        f = F[fr]
        pl = pooled_list(fr)
        pool = float(np.mean([P.macro_f1(yall, p.argmax(1), K) for p in pl]))
        if prev is None:
            tail = "%-8s %s" % ("-", "-")
        else:
            tail = "%+8.4f %d/%d" % (np.mean(f) - np.mean(F[prev]), sum(1 for u, v in zip(f, F[prev]) if u > v), nF)
        lines.append("  %-6s %s | %-7.4f %-7.4f %s" % (
            "%d%%" % int(fr * 100), " ".join("%-6.3f" % v for v in f), np.mean(f), pool, tail))
        prev = fr

    d = np.mean(F[1.0]) - np.mean(F[0.5])
    w = sum(1 for u, v in zip(F[1.0], F[0.5]) if u > v)
    lines.append("\n[2] 판정 (50%% -> 100%%: %+.4f, 높은 fold %d/%d)" % (d, w, nF))
    if d < 0.01:
        verdict = "데이터를 두 배로 늘려도 +0.01 미만 -> 추가 추출 안 하고 설정 고정"
    elif d >= 0.02 and w >= min(5, nF):
        verdict = "+0.02 이상 -> 추가 추출이 가치 있음 (단, 실제 추가 가능한 양은 두 배보다 훨씬 적음)"
    else:
        verdict = "+0.01~0.02 애매 -> 이득이 작으므로 추가 추출 권하지 않음 (SURPRISE/DOUBT 표 확인)"
    lines.append("  => " + verdict)
    d2 = np.mean(F[0.5]) - np.mean(F[0.25])
    lines.append("  (참고) 25%% -> 50%%: %+.4f. 이 값이 50%% -> 100%% 보다 크면 곡선이 꺾이는 중(수확 체감)" % d2)

    lines.append("\n[3] 클래스별 F1 (전체 합산, 조합 평균): 25% / 50% / 100% / 50%->100% 차이 / 100%에서 학습 파일 수")
    pcs = {}
    for fr in FRACS:
        pl = pooled_list(fr)
        arr = np.array([[f for f, _ in P.per_class_f1(yall, p.argmax(1), K)] for p in pl])
        pcs[fr] = arr.mean(0)
    lines.append("  %-9s %6s %6s %6s %8s %8s" % ("클래스", "25%", "50%", "100%", "50->100", "학습수"))
    for c, n in enumerate(names):
        lines.append("  %-9s %6.3f %6.3f %6.3f %+8.3f %8d" % (
            n, pcs[0.25][c], pcs[0.5][c], pcs[1.0][c], pcs[1.0][c] - pcs[0.5][c], int(counts[1.0][c])))
    lines.append("\n해석 기준: 시험 파일이 수천 개라 Macro F1 ±0.01 이내는 '변화 없음'. 클래스별 값은 클래스당 시험 파일이 적어 ±0.03 정도는 흔들릴 수 있음.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_datacurve.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_datacurve.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
