"""
probe_concat.py - 두 모델(XLS-R 300M, WavLM Large)의 '이미 뽑은 특징'을 합치면 점수가 오르는가 (새 추출 없음, FINAL 안 봄)

배경: 두 모델의 DEV Macro F1 은 사실상 같다(0.4286 / 0.4269). 그러나 잘하는 감정이 서로 다르다.
      (WavLM: FEAR/SAD/DRY/ANGRY 우세, XLS-R: NEUTRAL/DOUBT/SURPRISE/ANXIOUS 우세) -> 합치면 보완될 수 있다는 '가설'.

비교(모두 probe_loso.py 의 같은 분류기와 같은 DEV 6 fold):
  A      XLS-R 단독 (층 11, meanstd)              기대: 0.4286 과 같아야 함 (같지 않으면 설정이 어긋난 것)
  B      WavLM Large 단독 (층 17, mean)           기대: 0.4269
  concat 두 특징을 이어 붙여 한 분류기로
  late   A 와 B 를 따로 학습해 확률을 평균

판정 규칙 (결과를 보기 전에 정함)
  - concat 또는 late 의 DEV 합산 Macro F1 이 A 보다 +0.020 이상이고, 6 fold 중 5개 이상에서 A 보다 높으면 '유망'
    -> 실제 학습 구조(MLP 앙상블, 사용자 정규화)로 다시 확인하고, 추론 시간(두 모델 = 약 3초/발화 추정)과 맞바꿀 가치가 있는지 결정
  - 그 미만이면 XLS-R 300M 단독 유지, 이 방향은 닫는다
주의
  - 두 구성(층 11, 층 17)은 같은 DEV 에서 '최고'로 골랐으므로 점수가 약간 낙관적이다.
  - 감정별 시험 파일이 약 100개라 클래스별 차이는 잡음일 수 있다.

쓰는 법 (cmd, ablehub-model 폴더에서; probe_loso.py 와 같은 폴더)
  py -X utf8 probe_concat.py
출력: 화면 + probe_concat.txt (UTF-8)
"""
import argparse
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
import probe_loso as P

_out = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    _out.append(line)


def load_aligned(root, model, sub):
    F, OD, RID = P.load_feats(root, model)
    order = {r: i for i, r in enumerate(RID)}
    missing = [r for r, _, _ in sub if r not in order]
    if missing:
        raise SystemExit("%s: 특징이 없는 행 %d개 (추출이 덜 끝났을 수 있음)" % (model, len(missing)))
    return F[np.array([order[r] for r, _, _ in sub])]


def pick(F, layer, pool):
    D = F.shape[2] // 2
    return (F[:, layer - 1, :D] if pool == "mean" else F[:, layer - 1, :]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--a-model", default="WAV2VEC2_XLSR_300M")
    ap.add_argument("--a-layer", type=int, default=11)
    ap.add_argument("--a-pool", default="meanstd")
    ap.add_argument("--b-model", default="WAVLM_LARGE")
    ap.add_argument("--b-layer", type=int, default=17)
    ap.add_argument("--b-pool", default="mean")
    a = ap.parse_args()

    sub = P.load_subset(a.root)
    emos = sorted({e for _, e, _ in sub})
    K = len(emos)
    eidx = {e: i for i, e in enumerate(emos)}
    fold_names, roles = P.load_roles(a.root, [r for r, _, _ in sub])
    y = np.array([eidx[e] for _, e, _ in sub])
    roles_idx = [roles[r] for r, _, _ in sub]

    FA = load_aligned(a.root, a.a_model, sub)
    FB = load_aligned(a.root, a.b_model, sub)
    XA = pick(FA, a.a_layer, a.a_pool)
    XB = pick(FB, a.b_layer, a.b_pool)
    XC = np.concatenate([XA, XB], axis=1)
    log("=== 두 모델 특징 합치기 (DEV 6 fold, FINAL 안 봄) ===")
    log("A  %s 층 %d %s (%d차원) | B  %s 층 %d %s (%d차원) | concat %d차원 | 파일 %d" % (
        a.a_model, a.a_layer, a.a_pool, XA.shape[1], a.b_model, a.b_layer, a.b_pool, XB.shape[1], XC.shape[1], len(y)))

    names = ["A", "B", "concat", "late"]
    ys = []
    preds = {n: [] for n in names}
    per_fold = {n: [] for n in names}
    for S in P.DEV:
        k = fold_names.index(S)
        tr = np.array([roles_idx[i][k].startswith("tr") for i in range(len(y))])
        va = np.array([roles_idx[i][k] == "va" for i in range(len(y))])
        te = np.array([roles_idx[i][k] == "te" for i in range(len(y))])
        if te.sum() == 0 or tr.sum() == 0:
            continue
        lg = {}
        for n, X in (("A", XA), ("B", XB), ("concat", XC)):
            lg[n], _ = P.fit_predict(X[tr], y[tr], X[va], y[va], X[te], K)
        lg["late"] = 0.5 * (P.softmax(lg["A"]) + P.softmax(lg["B"]))
        ys.append(y[te])
        for n in names:
            p = lg[n].argmax(1)
            preds[n].append(p)
            per_fold[n].append(P.macro_f1(y[te], p, K))
        log("  fold %s | " % S + " ".join("%s %.3f" % (n, per_fold[n][-1]) for n in names))
    yc = np.concatenate(ys)
    pooled = {n: P.macro_f1(yc, np.concatenate(preds[n]), K) for n in names}

    log("\n[1] DEV 합산 Macro F1 (fold 평균 ± 표준편차)")
    for n in names:
        log("  %-7s %.4f   (%.4f ± %.4f)" % (n, pooled[n], np.mean(per_fold[n]), np.std(per_fold[n])))
    log("  기대값: A 0.4286, B 0.4269 (다르면 설정이 어긋난 것)")
    if abs(pooled["A"] - 0.4286) > 0.002 or abs(pooled["B"] - 0.4269) > 0.002:
        log("  !! 경고: A/B 가 기대값과 다릅니다. 결과를 믿기 전에 원인을 확인하세요.")

    log("\n[2] A(XLS-R 단독) 대비 fold 승수")
    for n in ("concat", "late"):
        wins = sum(1 for x, y0 in zip(per_fold[n], per_fold["A"]) if x > y0)
        log("  %-7s %+.4f | %d / %d fold 에서 A 보다 높음" % (n, pooled[n] - pooled["A"], wins, len(per_fold["A"])))

    log("\n[3] 클래스별 F1 (DEV 합산)")
    log("  %-9s %6s %6s %7s %6s" % ("감정", "A", "B", "concat", "late"))
    pc = {n: P.per_class_f1(yc, np.concatenate(preds[n]), K) for n in names}
    for i, e in enumerate(emos):
        log("  %-9s %6.3f %6.3f %7.3f %6.3f  (%d)" % (e, pc["A"][i][0], pc["B"][i][0], pc["concat"][i][0], pc["late"][i][0], pc["A"][i][1]))
    weak = [i for i, e in enumerate(emos) if e in ("ANXIOUS", "FEAR", "SURPRISE", "HURRY")]
    log("  약한 감정 4개 평균: " + " ".join("%s %.3f" % (n, np.mean([pc[n][i][0] for i in weak])) for n in names))

    log("\n[4] 판정")
    best = max(("concat", "late"), key=lambda n: pooled[n])
    wins = sum(1 for x, y0 in zip(per_fold[best], per_fold["A"]) if x > y0)
    d = pooled[best] - pooled["A"]
    if d >= 0.02 and wins >= 5:
        log("  => 유망 (%s): A 보다 %+.4f, %d/6 fold. 실제 학습 구조로 확인하고 추론 시간과 맞바꿀 가치를 따진다." % (best, d, wins))
    else:
        log("  => 기준 미달 (최고 %s: %+.4f, %d/6 fold). XLS-R 300M 단독을 유지한다." % (best, d, wins))
    log("  해석 기준: 시드 잡음 약 0.015 이내는 변화 없음. 두 구성은 같은 DEV 에서 골랐으므로 점수는 약간 낙관적.")
    with open(os.path.join(a.root, "probe_concat.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out))
    log("\n저장: probe_concat.txt")


if __name__ == "__main__":
    main()
