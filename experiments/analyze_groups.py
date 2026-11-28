"""
analyze_groups.py - 비슷한 감정을 합쳤을 때 점수와 확신도 (저장된 DEV 결과만 사용, 재학습 없음, FINAL 안 봄)

입력: confusion_dev.npz (analyze_confusion.py 가 만든 파일: 정답 y, 확률 p_first/p_wmean, fold, classes)
무엇을 계산하나 (10클래스 기준과 묶음 7개, 5개)
  [1] 묶음별 Macro F1, 정확도, 무작위 기준(1/클래스 수), fold 평균
  [2] 두 가지 묶는 방식: (a) 10클래스로 예측한 뒤 묶음으로 바꿈, (b) 묶음 안 확률을 더한 뒤 최대값 선택
  [3] 자연 분포 가중 Macro F1 (시험 집합이 클래스 상한이라서 필요한 보정)
  [4] 묶음별 정밀도/재현율/F1
  [5] 확신도: 온도 T 로 보정한 확률의 평균 확신도, 확신도 0.6 이상 비율과 그때의 정답률, 0.4 미만 비율 (10클래스 라벨별 포함)
주의: 묶음은 DEV 혼동 결과를 보고 정했으므로 DEV 점수는 낙관적이다. 클래스 수가 다르면 무작위 기준도 다르므로 점수끼리 나란히 비교하지 않는다.
쓰는 법 (cmd, ablehub-model 폴더):  py analyze_groups.py            (선택: --T 1.1 --use first)
만드는 파일: groups_dev.txt
"""
import argparse
import os

import numpy as np

GROUPS = {
    "10개(원래)": None,
    "7개": {"NEUTRAL": ["NEUTRAL"], "JOY": ["JOY"], "ANGRY+DRY": ["ANGRY", "DRY"], "SAD": ["SAD"],
            "DOUBT": ["DOUBT"], "ANXIOUS+FEAR+SURPRISE": ["ANXIOUS", "FEAR", "SURPRISE"], "HURRY": ["HURRY"]},
    "5개": {"NEUTRAL": ["NEUTRAL"], "JOY": ["JOY"], "분노(ANGRY+DRY)": ["ANGRY", "DRY"],
            "불안(ANXIOUS+FEAR+SURPRISE+HURRY)": ["ANXIOUS", "FEAR", "SURPRISE", "HURRY"], "저조(SAD+DOUBT)": ["SAD", "DOUBT"]},
}


def macro_f1(y, p, K):
    f = []
    for k in range(K):
        tp = np.sum((y == k) & (p == k)); fp = np.sum((y != k) & (p == k)); fn = np.sum((y == k) & (p != k))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)), f


def softmax_T(P, T):
    z = np.log(np.clip(P, 1e-9, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def prf(y, p, K, w=None):
    w = np.ones(len(y)) if w is None else w
    out = []
    for k in range(K):
        tp = w[(y == k) & (p == k)].sum(); fp = w[(y != k) & (p == k)].sum(); fn = w[(y == k) & (p != k)].sum()
        pr = tp / max(tp + fp, 1e-12); rc = tp / max(tp + fn, 1e-12)
        out.append((pr, rc, 0.0 if tp == 0 else 2 * pr * rc / (pr + rc)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--use", default="wmean", choices=["wmean", "first"])
    ap.add_argument("--T", type=float, default=1.10)
    a = ap.parse_args()
    z = np.load(os.path.join(a.root, "confusion_dev.npz"), allow_pickle=False)
    y = z["y"]; P = z["p_" + a.use]; fold = z["fold"]
    names = [str(c) for c in z["classes"]]
    K = len(names)
    nf = int(fold.max()) + 1
    # 시험 집합이 클래스 상한이라 자연 분포로 가중: 가중치 = 자연 비율 / 시험 집합 개수 (자연 비율은 근사로 아래 값 사용)
    nat = {"NEUTRAL": 38376, "ANGRY": 15580, "JOY": 13956, "SAD": 14822, "ANXIOUS": 13288, "DRY": 9915,
           "SURPRISE": 6122, "DOUBT": 4933, "HURRY": 1555, "FEAR": 653}
    natv = np.array([nat[n] for n in names], float); natv /= natv.sum()
    cnt = np.bincount(y, minlength=K).astype(float)
    w_nat = natv[y] / np.maximum(cnt[y], 1)

    L = ["=== 클래스 묶음 분석 (DEV %d fold, %s, 온도 T=%.2f, 시험 파일 %d개, FINAL 안 봄) ===" % (nf, a.use, a.T, len(y))]
    L.append("묶음은 DEV 혼동 결과를 보고 정했으므로 점수는 낙관적이고, 클래스 수가 다르면 무작위 기준도 다름(1/클래스 수)")
    # [5-a] 10클래스 라벨별 확신도
    Pc = softmax_T(P, a.T)
    conf = Pc.max(1); pred = Pc.argmax(1)
    L.append("\n[A] 10클래스, 라벨별 확신도 (정답 라벨 기준 행: 그 감정의 발화에서 모델이 낸 확신도)")
    L.append("  %-9s %6s %9s %10s %10s %10s" % ("라벨", "개수", "평균확신도", "0.6 이상%", "그때 정답률", "0.4 미만%"))
    for k, n_ in enumerate(names):
        m = y == k
        hi = m & (conf >= 0.6)
        lo = m & (conf < 0.4)
        L.append("  %-9s %6d %9.3f %9.1f%% %9.1f%% %9.1f%%" % (
            n_, m.sum(), conf[m].mean(), 100 * hi.sum() / m.sum(),
            100 * (pred[hi] == y[hi]).mean() if hi.sum() else float("nan"), 100 * lo.sum() / m.sum()))
    L.append("\n[B] 10클래스, 예측 라벨별 확신도 (모델이 그 감정이라고 답한 발화 기준: 단정했을 때 믿을 수 있는가)")
    L.append("  %-9s %6s %9s %10s %12s" % ("예측", "개수", "평균확신도", "0.6 이상%", "그때 정답률"))
    for k, n_ in enumerate(names):
        m = pred == k
        hi = m & (conf >= 0.6)
        L.append("  %-9s %6d %9.3f %9.1f%% %11.1f%%" % (n_, m.sum(), conf[m].mean() if m.sum() else float("nan"),
                                                      100 * hi.sum() / max(m.sum(), 1),
                                                      100 * (y[hi] == k).mean() if hi.sum() else float("nan")))
    # 묶음
    L.append("\n[C] 묶음별 점수")
    L.append("  %-12s %5s %8s %8s %9s %12s %10s" % ("구성", "개수", "무작위", "MacroF1", "정확도", "fold평균F1", "자연가중F1"))
    detail = []
    for gname, spec in GROUPS.items():
        if spec is None:
            gmap = np.arange(K); gn = names
        else:
            gn = list(spec)
            gmap = np.array([[i for i, g in enumerate(gn) if n_ in spec[g]][0] for n_ in names])
        G = len(gn)
        yg = gmap[y]
        # (a) 10클래스 예측 후 묶음, (b) 묶음 안 확률 합 후 선택
        Pg = np.zeros((len(y), G))
        for k in range(K):
            Pg[:, gmap[k]] += P[:, k]
        for tag, pg in (("(a)", gmap[P.argmax(1)]), ("(b)", Pg.argmax(1))):
            if spec is None and tag == "(b)":
                continue
            f, _ = macro_f1(yg, pg, G)
            ff = np.mean([macro_f1(yg[fold == i], pg[fold == i], G)[0] for i in range(nf)])
            wf = np.mean([r[2] for r in prf(yg, pg, G, np.where(True, w_nat, 1))])
            L.append("  %-12s %5d %8.3f %8.4f %9.3f %12.4f %10.4f" % (gname + tag, G, 1.0 / G, f, (pg == yg).mean(), ff, wf))
            if tag == "(b)" or spec is None:
                detail.append((gname, gn, yg, pg, Pg))
    L.append("  (a) = 10클래스로 예측한 뒤 묶음으로 변환, (b) = 묶음 안 확률을 더해 고름")
    # 묶음별 상세
    for gname, gn, yg, pg, Pg in detail:
        if gname.startswith("10"):
            continue
        G = len(gn)
        L.append("\n[D] %s (b) 묶음별 정밀도 / 재현율 / F1, 확신도 (온도 보정 후)" % gname)
        Pgc = softmax_T(Pg / Pg.sum(1, keepdims=True), a.T)
        cg = Pgc.max(1)
        res = prf(yg, pg, G)
        L.append("  %-34s %6s %6s %6s %6s %9s %9s %10s" % ("묶음", "개수", "정밀도", "재현율", "F1", "평균확신도", "0.6이상%", "그때정답률"))
        for k, n_ in enumerate(gn):
            m = yg == k
            hi = m & (cg >= 0.6)
            ok = (pg[hi] == yg[hi]).mean() if hi.sum() else float("nan")
            L.append("  %-34s %6d %6.3f %6.3f %6.3f %9.3f %8.1f%% %9.1f%%" % (
                n_, m.sum(), res[k][0], res[k][1], res[k][2], cg[m].mean(), 100 * hi.sum() / m.sum(), 100 * ok))
        hi_all = cg >= 0.6
        L.append("  전체: 확신도 0.6 이상 %.1f%%, 그때 정답률 %.1f%% | 0.4 미만 %.1f%%" % (
            100 * hi_all.mean(), 100 * (pg[hi_all] == yg[hi_all]).mean(), 100 * (cg < 0.4).mean()))
    L.append("\n해석 주의: 온도 T 는 배포용 검증에서 얻은 1.10 근사값이며 묶음 확률에는 다시 맞추지 않았다. 확신도 표는 DEV 기준이고 FINAL 에서는 보정 오차가 더 컸다.")
    L.append("묶음 정의는 소리 비슷함(가설) + DEV 혼동에 근거한다. 라벨 오류 가능성과 구분하지 못했다.")
    for ln in L:
        print(ln)
    with open(os.path.join(a.root, "groups_dev.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    main()
