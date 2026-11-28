"""
probe_loso.py - 추출한 사전학습 특징으로 간단한 분류기(softmax 회귀)를 학습해 모델/층/풀링 비교
(numpy 만 사용, 새 패키지 없음, 기존 파일 수정 없음)

프로토콜 (splits_v2.csv 의 fold 사용)
  fold 하나 = 시험 화자 한 명 + 시험 문장 분리. 학습 'tr*', 검증 'va', 시험 'te'.
  선택용(DEV)  : 시험 화자 F0001 F0002 F0003 F0004 M0001 M0002 의 fold 6개
  최종 시험(FINAL): M0003, M0004 의 fold 2개  -> 선택이 끝나기 전에는 건드리지 않는다 (--final 을 줄 때만)
  모델/층/풀링 선택 점수 = DEV fold 들의 test 역할 파일을 합친 Macro F1.
  비교용 기준선: 무작위 추측, 그리고 '오디오 길이만 쓰는 분류기' (길이 단서가 얼마나 센지 확인)

주의: feat_subset.csv 는 클래스당 최대 700개로 뽑은 부분집합이라, 이 점수는 균형 잡힌 쉬운 조건의
      '모델 간 상대 비교'용이다. 실제 분포의 성능이 아니다.

쓰는 법 (cmd)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py probe_loso.py --models HUBERT_BASE
  py probe_loso.py --models HUBERT_BASE WAVLM_BASE_PLUS WAV2VEC2_XLSR_300M
  py probe_loso.py --models HUBERT_BASE --layers 3 6 9 12     (층 일부만, 빠름)

만드는 파일: probe_<모델>.csv (모델마다 1개), probe_summary.txt
"""
import argparse
import csv
import glob
import os
import sys
import time

import numpy as np

DEV = ["F0001", "F0002", "F0003", "F0004", "M0001", "M0002"]
FINAL = ["M0003", "M0004"]
_out = []


def log(*a):
    line = " ".join(str(x) for x in a)
    print(line)
    _out.append(line)


# ---------------------------------------------------------------- 데이터
def load_subset(root):
    with open(os.path.join(root, "feat_subset.csv"), newline="", encoding="utf-8-sig") as fh:
        return [(int(r["row_id"]), r["emotion"], r["speaker_id"]) for r in csv.DictReader(fh)]


def load_roles(root, wanted):
    """splits_v2.csv 에서 부분집합 행의 fold 역할만 읽는다."""
    wanted = set(wanted)
    roles = {}
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        fcols = [i for i, c in enumerate(header) if c.startswith("fold_")]
        names = [header[i][5:] for i in fcols]
        for i, row in enumerate(rd):
            if i in wanted:
                roles[i] = [row[j] for j in fcols]
    return names, roles


def load_feats(root, model):
    parts = sorted(glob.glob(os.path.join(root, "feats", model, "part_*.npz")))
    if not parts:
        raise SystemExit("특징 파일이 없습니다: feats\\%s" % model)
    F, OD, RID = [], [], []
    for p in parts:
        z = np.load(p)
        F.append(z["feats"])
        OD.append(z["orig_dur"])
        RID.append(z["row_id"])
    return np.concatenate(F), np.concatenate(OD), np.concatenate(RID)


# ---------------------------------------------------------------- 분류기
def macro_f1(y, p, K):
    f1s = []
    for c in range(K):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        if tp + fn == 0:
            continue            # 정답에 없는 클래스는 평균에서 제외
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


def per_class_f1(y, p, K):
    out = []
    for c in range(K):
        tp = np.sum((y == c) & (p == c))
        fp = np.sum((y != c) & (p == c))
        fn = np.sum((y == c) & (p != c))
        out.append((0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn), int(tp + fn)))
    return out


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def fit_predict(Xtr, ytr, Xva, yva, Xte, K, iters=200, lr=0.01, l2=1e-2):
    mu = Xtr.mean(0)
    sd = Xtr.std(0) + 1e-6
    A = (Xtr - mu) / sd
    V = (Xva - mu) / sd
    cnt = np.bincount(ytr, minlength=K).astype(np.float64)
    cw = np.where(cnt > 0, len(ytr) / (K * np.maximum(cnt, 1)), 0.0)
    sw = cw[ytr]
    sw = sw / sw.sum()
    Y = np.zeros((len(ytr), K))
    Y[np.arange(len(ytr)), ytr] = 1.0
    W = np.zeros((A.shape[1], K))
    b = np.zeros(K)
    mW, vW, mb, vb = np.zeros_like(W), np.zeros_like(W), np.zeros_like(b), np.zeros_like(b)
    best, bestW, bestb, bad = -1.0, W.copy(), b.copy(), 0
    for t in range(1, iters + 1):
        G = (softmax(A @ W + b) - Y) * sw[:, None]
        gW = A.T @ G + l2 * W / len(ytr) * 10
        gb = G.sum(0)
        for (p, g, m, v) in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        if t % 5 == 0 and len(yva):
            pv = (V @ W + b).argmax(1)
            s = macro_f1(yva, pv, K)
            if s > best:
                best, bestW, bestb, bad = s, W.copy(), b.copy(), 0
            else:
                bad += 1
                if bad >= 8:
                    break
    if best < 0:
        bestW, bestb = W, b
    return ((Xte - mu) / sd) @ bestW + bestb, best


# ---------------------------------------------------------------- 평가
def run_config(X, y, roles_idx, fold_names, folds, K):
    """X: (N, D) 한 구성의 특징. folds: 평가할 fold 이름 목록. 풀링한 정답/예측과 fold별 점수 반환."""
    ys, ps, per_fold, val_scores = [], [], [], []
    for S in folds:
        k = fold_names.index(S)
        tr = np.array([roles_idx[i][k].startswith("tr") for i in range(len(y))])
        va = np.array([roles_idx[i][k] == "va" for i in range(len(y))])
        te = np.array([roles_idx[i][k] == "te" for i in range(len(y))])
        if te.sum() == 0 or tr.sum() == 0:
            continue
        logit, vbest = fit_predict(X[tr], y[tr], X[va], y[va], X[te], K)
        p = logit.argmax(1)
        ys.append(y[te])
        ps.append(p)
        per_fold.append(macro_f1(y[te], p, K))
        val_scores.append(vbest)
    ycat, pcat = np.concatenate(ys), np.concatenate(ps)
    return ycat, pcat, per_fold, val_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["HUBERT_BASE"])
    ap.add_argument("--layers", nargs="*", type=int, default=None, help="1부터 시작하는 층 번호")
    ap.add_argument("--final", action="store_true", help="선택된 구성의 FINAL fold 결과를 출력 (선택 끝난 뒤에만)")
    ap.add_argument("--root", default=os.getcwd())
    a = ap.parse_args()

    sub = load_subset(a.root)
    emos = sorted({e for _, e, _ in sub})
    K = len(emos)
    eidx = {e: i for i, e in enumerate(emos)}
    fold_names, roles = load_roles(a.root, [r for r, _, _ in sub])
    log("=== 사전학습 특징 probe (화자 순환 + 문장 분리) ===")
    log("파일 %d개 / 클래스 %d / fold %s" % (len(sub), K, fold_names))
    log("DEV(선택용):", DEV, "| FINAL(최종 시험):", FINAL, "(--final 없이는 FINAL 을 보지 않음)")

    results = {}
    for model in a.models:
        t0 = time.time()
        F, OD, RID = load_feats(a.root, model)
        order = {r: i for i, r in enumerate(RID)}
        sub_rows = [s for s in sub if s[0] in order]
        if len(sub_rows) != len(sub):
            log("경고: 특징이 %d / %d 개만 있음 (추출이 덜 끝났을 수 있음)" % (len(sub_rows), len(sub)))
        sel = np.array([order[r] for r, _, _ in sub_rows])
        F, OD = F[sel], OD[sel]
        y = np.array([eidx[e] for _, e, _ in sub_rows])
        roles_idx = [roles[r] for r, _, _ in sub_rows]
        L, D2 = F.shape[1], F.shape[2]
        D = D2 // 2
        layers = a.layers if a.layers else list(range(1, L + 1))
        log("\n=== %s | 특징 (층 %d, 차원 %d) | 파일 %d ===" % (model, L, D, len(y)))

        # 기준선: 무작위, 길이만
        if model == a.models[0]:
            edges = np.quantile(OD[OD > 0], np.linspace(0, 1, 13)[1:-1])
            B = np.eye(12)[np.digitize(OD, edges)]
            yc, pc, pf, _ = run_config(B, y, roles_idx, fold_names, DEV, K)
            log("기준선 | 무작위 추측(균형 %d클래스) ≈ %.3f | 길이만 쓴 분류기 DEV Macro F1 = %.3f (fold 평균 %.3f)" % (
                K, 1.0 / K, macro_f1(yc, pc, K), np.mean(pf)))
            log("        (길이만으로 무작위보다 크게 높으면 데이터에 길이 단서가 강하다는 뜻)")

        rows = []
        log("  층  풀링      DEV Macro F1 (합산)   fold 평균±표준편차   검증(val) 평균")
        for li in layers:
            for pool in ("mean", "meanstd"):
                X = F[:, li - 1, :D] if pool == "mean" else F[:, li - 1, :]
                X = X.astype(np.float32)
                yc, pc, pf, vs = run_config(X, y, roles_idx, fold_names, DEV, K)
                mf = macro_f1(yc, pc, K)
                rows.append((li, pool, mf, float(np.mean(pf)), float(np.std(pf)), float(np.mean(vs))))
                log("  %2d  %-8s  %.4f              %.4f ± %.4f       %.4f" % (
                    li, pool, mf, np.mean(pf), np.std(pf), np.mean(vs)))
        rows.sort(key=lambda r: -r[2])
        best = rows[0]
        results[model] = (best, rows)
        with open(os.path.join(a.root, "probe_%s.csv" % model), "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh)
            w.writerow(["layer", "pooling", "dev_macro_f1_pooled", "dev_fold_mean", "dev_fold_std", "val_mean"])
            w.writerows(rows)
        log("  -> %s 최고: 층 %d, %s, DEV Macro F1 %.4f (%.1f분)" % (
            model, best[0], best[1], best[2], (time.time() - t0) / 60))

        # 최고 구성의 클래스별 F1 (DEV)
        li, pool = best[0], best[1]
        X = (F[:, li - 1, :D] if pool == "mean" else F[:, li - 1, :]).astype(np.float32)
        yc, pc, _, _ = run_config(X, y, roles_idx, fold_names, DEV, K)
        log("  클래스별 F1 (DEV 합산, 괄호는 시험 파일 수):")
        for e, (f1, n) in zip(emos, per_class_f1(yc, pc, K)):
            log("    %-9s %.3f (%d)" % (e, f1, n))
        if a.final:
            yf, pf_, perf, _ = run_config(X, y, roles_idx, fold_names, FINAL, K)
            log("  [FINAL] 선택된 구성의 최종 시험(M0003, M0004) Macro F1 = %.4f | fold별 %s" % (
                macro_f1(yf, pf_, K), ["%.3f" % v for v in perf]))

    if len(results) > 1:
        log("\n=== 모델 비교 (각 모델의 DEV 최고 구성) ===")
        for m, (best, _) in sorted(results.items(), key=lambda kv: -kv[1][0][2]):
            log("  %-22s 층 %2d %-8s DEV Macro F1 %.4f" % (m, best[0], best[1], best[2]))
    with open(os.path.join(a.root, "probe_summary.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(_out))
    log("\n저장: probe_<모델>.csv, probe_summary.txt")


if __name__ == "__main__":
    main()
