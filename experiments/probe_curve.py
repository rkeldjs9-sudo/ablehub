"""
probe_curve.py - 학습량 곡선: 학습 데이터를 12.5/25/50/100% 만 써서 DEV 점수가 어떻게 변하는지 확인
(probe_loso.py 와 같은 폴더에 두고 실행. numpy 만 사용. 새 추출 없음. FINAL fold 는 보지 않음)

읽는 법
  점수가 100% 까지 계속 오르면 -> 데이터를 더 쓰면(전체 추출) 이득이 클 가능성이 높다.
  50% -> 100% 에서 거의 평평하면 -> 데이터 양이 병목이 아니다. 모델/특징/분류기를 바꿔야 한다.
  (같은 비율을 시드 3개로 반복해 평균과 표준편차를 낸다. 시험 데이터는 항상 동일.)

쓰는 법 (cmd)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py probe_curve.py                          (HUBERT_BASE, 층 6 / 9, meanstd)
  py probe_curve.py --layers 6 --seeds 3

만드는 파일: probe_curve.txt
"""
import argparse
import os

import numpy as np

import probe_loso as P


def run_frac(X, y, roles_idx, fold_names, K, frac, seed):
    rng = np.random.RandomState(seed)
    ys, ps = [], []
    for S in P.DEV:
        k = fold_names.index(S)
        tr = np.array([roles_idx[i][k].startswith("tr") for i in range(len(y))])
        va = np.array([roles_idx[i][k] == "va" for i in range(len(y))])
        te = np.array([roles_idx[i][k] == "te" for i in range(len(y))])
        idx = np.where(tr)[0]
        if frac < 1.0:
            idx = rng.choice(idx, size=max(K, int(len(idx) * frac)), replace=False)
        logit, _ = P.fit_predict(X[idx], y[idx], X[va], y[va], X[te], K)
        ys.append(y[te])
        ps.append(logit.argmax(1))
    return P.macro_f1(np.concatenate(ys), np.concatenate(ps), K)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HUBERT_BASE")
    ap.add_argument("--layers", nargs="+", type=int, default=[6, 9])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--root", default=os.getcwd())
    a = ap.parse_args()

    sub = P.load_subset(a.root)
    emos = sorted({e for _, e, _ in sub})
    K = len(emos)
    eidx = {e: i for i, e in enumerate(emos)}
    fold_names, roles = P.load_roles(a.root, [r for r, _, _ in sub])
    F, OD, RID = P.load_feats(a.root, a.model)
    order = {r: i for i, r in enumerate(RID)}
    sub_rows = [s for s in sub if s[0] in order]
    sel = np.array([order[r] for r, _, _ in sub_rows])
    F = F[sel]
    y = np.array([eidx[e] for _, e, _ in sub_rows])
    roles_idx = [roles[r] for r, _, _ in sub_rows]

    lines = ["=== 학습량 곡선 (%s, meanstd, DEV Macro F1, 시드 %d개) ===" % (a.model, a.seeds)]
    print(lines[0])
    for li in a.layers:
        X = F[:, li - 1, :].astype(np.float32)
        print("층 %d" % li)
        lines.append("층 %d" % li)
        for frac in (0.125, 0.25, 0.5, 1.0):
            n_seed = 1 if frac == 1.0 else a.seeds     # 100% 는 데이터가 같아서 1회
            sc = [run_frac(X, y, roles_idx, fold_names, K, frac, s) for s in range(n_seed)]
            line = "  학습 %5.1f%%  Macro F1 %.4f ± %.4f  (반복 %d)" % (
                100 * frac, np.mean(sc), np.std(sc), n_seed)
            print(line)
            lines.append(line)
    with open(os.path.join(a.root, "probe_curve.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_curve.txt")


if __name__ == "__main__":
    main()
