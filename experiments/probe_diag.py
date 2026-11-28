"""
probe_diag.py - 진단: (1) 어떤 감정끼리 헷갈리는가(혼동행렬)  (2) 클래스 하나의 학습 데이터를 줄이면 그 클래스 점수가 떨어지는가
(새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

(1) 혼동행렬: 기준 모델(XLSR 층9~15 평균, MLP, 클래스 가중치) 의 DEV 6 fold 시험 예측을 합쳐서
    정답 클래스별로 '어떤 감정으로 예측했는지' 비율(%)을 출력. 대각선=맞힌 비율(재현율).
(2) 데이터량 곡선: 대상 클래스 하나의 '학습 파일'만 25% / 50% / 100% 로 줄여서 학습하고, 그 클래스의 F1 이 변하는지 본다.
    (다른 클래스는 그대로. 클래스 가중치로 빈도 효과는 보정되므로, 다양성(서로 다른 파일 수)의 효과를 본다.)
    줄여도 F1 이 거의 안 변하면 -> 그 클래스는 데이터 양이 병목이 아니다 (더 모아도 이득이 작을 가능성).
    크게 떨어지면 -> 데이터를 더 모을 가치가 있다.
    주의: 클래스 하나의 시험 파일은 수백 개 수준이라 점수가 ±0.03 정도는 흔들린다. 그 이내 변화는 '변화 없음'으로 본다.

쓰는 법 (cmd; probe_big.py 와 같은 폴더)
  py probe_diag.py                       (혼동행렬 + FEAR ANXIOUS SURPRISE HURRY 곡선)
  py probe_diag.py --targets FEAR        (대상 클래스 지정)
  py probe_diag.py --no-curve            (혼동행렬만, 빠름)

만드는 파일: probe_diag.txt
"""
import argparse
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--targets", nargs="*", default=["FEAR", "ANXIOUS", "SURPRISE", "HURRY"])
    ap.add_argument("--fracs", nargs="*", type=float, default=[0.25, 0.5])
    ap.add_argument("--no-curve", action="store_true")
    a = ap.parse_args()

    t0 = time.time()
    X, rid, is_old = B.load_data(a.root)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    for t in a.targets:
        if t not in names:
            raise SystemExit("없는 클래스: %s (가능: %s)" % (t, names))
    print("데이터 %d개, 클래스 %d | 로드 %.1f분" % (len(y), K, (time.time() - t0) / 60))

    masks = {}
    for S in P.DEV:
        k = fold_names.index(S)
        role = np.array([r[k] for r in R])
        masks[S] = (np.array([s.startswith("tr") for s in role]), role == "va", role == "te")

    def run(S, target=None, frac=1.0, seed=0):
        trm, vam, tem = masks[S]
        idx = np.where(trm)[0]
        if target is not None and frac < 1.0:
            tc = names.index(target)
            rng = np.random.RandomState(1000 + seed)
            ci = idx[y[idx] == tc]
            keep = rng.choice(ci, size=max(5, int(len(ci) * frac)), replace=False)
            idx = np.concatenate([idx[y[idx] != tc], keep])
        (z,), _, _ = B.fit_mlp(X[idx], y[idx], X[vam], y[vam], [X[tem]], K, "wce", seed=seed)
        return y[tem], z.argmax(1)

    lines = ["=== 진단: 혼동행렬 + 클래스별 데이터량 곡선 (DEV 6 fold, FINAL 안 봄) ==="]
    # (1) 기준 모델 예측
    ys, ps = [], []
    for fi, S in enumerate(P.DEV):
        yt, pt = run(S)
        ys.append(yt); ps.append(pt)
        if fi == 0:
            el = (time.time() - t0) / 60
            print("  기준 첫 fold %.1f분 -> 혼동행렬 약 %.1f분, 곡선 약 %.0f분 (추정)" % (
                el, el * len(P.DEV), 0.5 * 6 * len(a.fracs) * len(a.targets) if not a.no_curve else 0))
    yc, pc = np.concatenate(ys), np.concatenate(ps)
    cm = np.zeros((K, K))
    for t, p in zip(yc, pc):
        cm[t, p] += 1
    n_true = cm.sum(1)
    pct = 100 * cm / np.maximum(n_true[:, None], 1)
    base_f1 = {names[c]: f for c, (f, _) in enumerate(P.per_class_f1(yc, pc, K))}
    lines.append("\n[1] 혼동행렬: 행=정답, 열=예측, 값=정답 중 그렇게 예측한 비율(%%) | Macro F1 %.4f" % P.macro_f1(yc, pc, K))
    lines.append("  %-9s" % "" + " ".join("%5s" % n[:5] for n in names) + "   시험수")
    for i, n in enumerate(names):
        lines.append("  %-9s" % n + " ".join("%5.0f" % v for v in pct[i]) + "   %d" % int(n_true[i]))
    lines.append("\n  클래스별 가장 많이 헷갈린 상대 (정답 -> 오답 상위 2개, 비율)")
    for i, n in enumerate(names):
        o = [(pct[i, j], names[j]) for j in range(K) if j != i]
        o.sort(reverse=True)
        lines.append("    %-9s 맞힘 %2.0f%% | 오답 1위 %s %.0f%%, 2위 %s %.0f%%" % (
            n, pct[i, i], o[0][1], o[0][0], o[1][1], o[1][0]))

    # (2) 데이터량 곡선
    if not a.no_curve:
        lines.append("\n[2] 대상 클래스의 학습 파일만 줄였을 때 그 클래스 F1 (DEV 6 fold 합산, 시험B)")
        lines.append("  %-9s %8s" % ("클래스", "학습파일(100%)") + "".join("   %3.0f%%" % (100 * f) for f in a.fracs) + "   100%")
        for tgt in a.targets:
            tc = names.index(tgt)
            n_tr = int(np.mean([(masks[S][0] & (y == tc)).sum() for S in P.DEV]))
            row = []
            for f in a.fracs:
                ys2, ps2 = [], []
                for S in P.DEV:
                    yt, pt = run(S, tgt, f)
                    ys2.append(yt); ps2.append(pt)
                yy, pp = np.concatenate(ys2), np.concatenate(ps2)
                row.append(P.per_class_f1(yy, pp, K)[tc][0])
            lines.append("  %-9s %12d" % (tgt, n_tr) + "".join("   %.3f" % v for v in row) + "   %.3f" % base_f1[tgt])
            print(lines[-1])
        lines.append("  (열: 그 클래스 학습 파일을 해당 비율만 사용 / 마지막 열은 전부 사용. fold 평균 학습 파일 수 기준)")
        lines.append("  해석: 오른쪽 끝(100%)과 왼쪽(25%)의 차이가 0.03 이내면 '변화 없음'")

    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_diag.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_diag.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
