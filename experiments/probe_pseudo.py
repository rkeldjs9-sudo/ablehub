"""
probe_pseudo.py - '가짜 화자'(음높이를 옮긴 복사본)를 학습에 넣으면, 학습 화자가 적을 때의 점수가 오르는가. DEV 만, FINAL 안 봄.

각 DEV fold 의 시험 화자 S 에 대해 (probe_spkcurve.py 와 같은 설정: 손실 wce, 정규화 N30, 앞 3초 특징, 검증은 실제 화자만)
  A     : 실제 화자 3명만 학습 (무작위 부분집합 --draws 회)
  B1    : A + 그 3명의 '높게 옮긴' 복사본(_psP)을 새 화자 3명으로 취급해 추가
  B2    : A + 높게(_psP) + 낮게(_psM) 복사본 추가 (화자 9명처럼 보이게)
  R4    : 실제 화자 4명 (화자 1명을 더 모았을 때의 참고값)
  ALL   : 실제 화자 전체 (fold 마다 5~7명; 상한 참고값)
복사본은 특징이 있는 부분집합 행(최대 클래스당 700)에서만 만들었으므로 학습 행은 A 보다 조금만 늘어난다. 정규화는 복사본 화자 평균을 따로 뺀다.
시험은 항상 실제 음성 S 의 시험 행.

판정 규칙 (결과를 보기 전에 정함; fold 평균 Macro F1)
  B2 - A >= +0.02 이고 6 fold 중 5개 이상에서 B2 가 높음 : 가짜 화자가 효과 있음 -> 학습 파이프라인에 넣는 것을 검토 (FINAL 은 그 뒤 한 번만)
  +0.01 ~ +0.02 또는 fold 승수 부족                        : 약함 -> 보류
  < +0.01                                                  : 효과 없음 -> 접는다 (실제 화자를 더 모으는 것이 답)
참고: (B2 - A) / (ALL - A) 로 '실제 화자 추가 효과의 몇 %를 흉내 냈는가'를 같이 적는다. 시드 잡음 약 0.015.
주의: 이 실험은 '화자 수'만 흉내 낸다. 가짜 화자는 억양/말투가 같아서 진짜 새 화자와 다르다.

쓰는 법 (cmd; probe_spkcurve.py, probe_improve.py 등과 같은 폴더)
  py -X utf8 probe_pseudo.py --folds F0001 --draws 1        (스모크)
  py -X utf8 -u probe_pseudo.py > pseudo.log                (전체, 약 1시간 안팎 예상)
필요: feats\WAV2VEC2_XLSR_300M_psP, feats\WAV2VEC2_XLSR_300M_psM (extract_pseudo.py 로 만든 것)
만드는 파일: probe_pseudo.txt
"""
import argparse
import csv
import glob
import os
import time

import numpy as np

import probe_improve as I
import probe_loso as P
from probe_spkcurve import N_USER, WEAK, class_f1, pick_weighted, wmean


def run_pseudo(X, y, spk, rl, is_new, natv, names, folds, XP, iP, vP, draws, seeds, log=print):
    """XP [M,d] 복사본 특징, iP [M] 원래 행 번호, vP [M] 변형 이름('P'/'M')."""
    K = len(names)
    speakers = sorted(set(spk))
    weak_idx = [names.index(c) for c in WEAK if c in names]
    m_o = {s: wmean(X[(spk == s) & ~is_new], y[(spk == s) & ~is_new], natv, K) for s in speakers}
    Xn = X - np.stack([m_o[s] for s in spk])
    yP, sP = y[iP], spk[iP]
    key = np.array([a + "|" + b for a, b in zip(sP, vP)])
    m_p = {k: wmean(XP[key == k], yP[key == k], natv, K) for k in sorted(set(key))}
    XPn = XP - np.stack([m_p[k] for k in key])
    res, t0 = {}, time.time()
    for fi, S in enumerate(folds):
        r = rl[S]
        trm = np.array([x.startswith("tr") for x in r]); vam = (r == "va") & ~is_new; tem = (r == "te") & ~is_new & (spk == S)
        trP = np.array([x.startswith("tr") for x in r[iP]])
        cand = sorted(set(spk[trm]) - {S}); kmax = len(cand)
        rg = np.random.RandomState(7000 + fi)
        pu = pick_weighted(np.where((spk == S) & ~is_new)[0], y, natv, rg, N_USER)
        T = X[tem] - X[pu].mean(0); yt = y[tem]

        def score(sub, extra):
            sm = np.isin(spk, sub)
            Xt, yt_ = Xn[trm & sm], y[trm & sm]
            Xv, yv = Xn[vam & sm], y[vam & sm]
            if extra:
                em = trP & np.isin(sP, sub) & np.isin(vP, extra)
                Xt = np.concatenate([Xt, XPn[em]]); yt_ = np.concatenate([yt_, yP[em]])
            fs, ws = [], []
            for sd in range(seeds):
                zs, _, _ = I.fit_mlp2(Xt, yt_, Xv, yv, [T], K, "wce", seed=sd)
                pred = P.softmax(zs[0]).argmax(1)
                fs.append(P.macro_f1(yt, pred, K)); ws.append(float(np.mean(class_f1(yt, pred, K)[weak_idx])))
            return float(np.mean(fs)), float(np.mean(ws))

        out = {c: [] for c in ("A", "B1", "B2", "R4")}
        for _ in range(draws):
            sub3 = sorted(rg.choice(cand, size=min(3, kmax), replace=False))
            out["A"].append(score(sub3, []))
            out["B1"].append(score(sub3, ["P"]))
            out["B2"].append(score(sub3, ["P", "M"]))
            out["R4"].append(score(sorted(rg.choice(cand, size=min(4, kmax), replace=False)), []))
        res[S] = {c: tuple(np.mean(v, axis=0)) for c, v in out.items()}
        res[S]["ALL"] = score(cand, [])
        log("  fold %s | A %.3f B1 %.3f B2 %.3f R4 %.3f ALL %.3f | 경과 %.1f분" % (
            S, *(res[S][c][0] for c in ("A", "B1", "B2", "R4", "ALL")), (time.time() - t0) / 60))
    return res


def report(res, folds, draws, seeds):
    cs = ("A", "B1", "B2", "R4", "ALL")
    L = ["=== 가짜 화자 시험 (DEV %d fold, 손실 wce, 정규화 N%d, 부분집합 %d회, 시드 %d개, FINAL 안 봄) ===" % (len(folds), N_USER, draws, seeds),
         "A=실제 3명 | B1=A+높게 복사본 | B2=A+높게+낮게 | R4=실제 4명 | ALL=실제 전체", "\n[1] Macro F1: fold 별 / 평균",
         "  %-4s %s | 평균" % ("", " ".join("%-6s" % f for f in folds))]
    mean = {}
    for c in cs:
        v = [res[f][c][0] for f in folds]; mean[c] = float(np.mean(v))
        L.append("  %-4s %s | %.3f" % (c, " ".join("%-6.3f" % x for x in v), mean[c]))
    L.append("\n[2] 약한 감정(ANXIOUS, FEAR, SURPRISE, HURRY) 평균 F1")
    for c in cs:
        L.append("  %-4s %.3f" % (c, float(np.mean([res[f][c][1] for f in folds]))))
    d = np.array([res[f]["B2"][0] - res[f]["A"][0] for f in folds]); d1 = np.array([res[f]["B1"][0] - res[f]["A"][0] for f in folds])
    win = int((d > 0).sum()); gap = mean["ALL"] - mean["A"]
    L.append("\n[3] 판정")
    L.append("  B1 - A: %+.4f | B2 - A: %+.4f (높은 fold %d/%d) | R4 - A: %+.4f | ALL - A: %+.4f" % (d1.mean(), d.mean(), win, len(folds), mean["R4"] - mean["A"], gap))
    if gap > 0.005:
        L.append("  실제 화자 추가 효과 중 흉내 낸 비율 (B2-A)/(ALL-A): %.0f%%" % (100 * d.mean() / gap))
    if d.mean() >= 0.02 and win >= min(5, len(folds)):
        v = "가짜 화자가 효과 있음 -> 학습 파이프라인에 넣는 것을 검토"
    elif d.mean() >= 0.01:
        v = "약함 -> 보류"
    else:
        v = "효과 없음 -> 접는다 (실제 화자를 더 모으는 것이 답)"
    L.append("  => " + v)
    L.append("\n해석 기준: 시드 잡음 약 0.015. 같은 DEV 에서 본 결과이므로 약간 낙관적. 가짜 화자는 억양/말투가 같아 진짜 새 화자와 다르다.")
    return "\n".join(L)


def load_pseudo(root, idx_of):
    import probe_big as B
    Xs, ix, vs = [], [], []
    for tag, v in (("_psP", "P"), ("_psM", "M")):
        fs = sorted(glob.glob(os.path.join(root, "feats", B.XLSR + tag, "part_*.npz")))
        if not fs:
            raise SystemExit("가짜 화자 특징이 없습니다: feats\\%s%s (extract_pseudo.py 먼저)" % (B.XLSR, tag))
        for p in fs:
            z = np.load(p); lay = [int(q) for q in z["layers"]]
            want = [lay.index(l) for l in range(B.L_LO, B.L_HI + 1)]
            ok = np.array([str(q) != "FAILED" and int(r) in idx_of for q, r in zip(z["recipe"], z["row_id"])])
            if ok.any():
                Xs.append(z["feats"][:, want, :][ok].astype(np.float32).mean(axis=1))
                ix += [idx_of[int(r)] for r in z["row_id"][ok]]; vs += [v] * int(ok.sum())
    return np.concatenate(Xs), np.array(ix), np.array(vs)


def main():
    import probe_head as H
    import probe_spkcurve as SC
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd()); ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--draws", type=int, default=3); ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용: " + f)
    t0 = time.time()
    X, y, spk, rl, is_new, natv, names = SC.build_inputs(a.root, folds)
    with open(os.path.join(a.root, "feat_more_cap6000.csv"), newline="", encoding="utf-8-sig") as fh:
        ids6000 = {int(r["row_id"]) for r in csv.DictReader(fh)}
    _, rid = H.load_layers(a.root, ids6000)       # build_inputs 와 같은 호출이라 행 순서가 같다
    idx_of = {int(r): i for i, r in enumerate(rid)}
    XP, iP, vP = load_pseudo(a.root, idx_of)
    print("원래 %d | 복사본 %d (높게 %d, 낮게 %d) | 로드 %.1f분" % (len(y), len(iP), int((vP == "P").sum()), int((vP == "M").sum()), (time.time() - t0) / 60))
    res = run_pseudo(X, y, spk, rl, is_new, natv, names, folds, XP, iP, vP, a.draws, a.seeds)
    txt = report(res, folds, a.draws, a.seeds)
    print(txt)
    open(os.path.join(a.root, "probe_pseudo.txt"), "w", encoding="utf-8").write(txt)
    print("\n저장: probe_pseudo.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
