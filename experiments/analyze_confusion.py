"""
analyze_confusion.py - 어떤 감정이 어떤 감정과 섞이는가 (혼동행렬 분석). DEV 6 fold만 사용, FINAL 은 안 봄, 설정을 고르지 않는다.

설정은 최종 후보 그대로: 기존 + cap 6000 학습, 정규화 N30(표본 1번), 4손실 앙상블, 앞 3초 first 와 창 합치기 wmean 둘 다 계산.
(앙상블 시드는 기본 1개: 점수는 최종 평가와 조금 다를 수 있으나 혼동 구조를 보려는 것이다.)

무엇을 보나
  [1] 합산 혼동행렬 (행 = 정답, 열 = 예측, 행 기준 %)
  [2] 클래스별 정밀도 / 재현율 / F1 와 가장 많이 헷갈리는 상대 3개
  [3] 시험 집합이 클래스 상한이라 자연 분포가 아니므로, 각 시험 파일에 자연 분포 가중치(정답 클래스 비율 / 시험 내 그 클래스 개수)를 줘서
      자연 분포였다면 정밀도/F1 이 어떻게 달라졌을지 재계산한다 (FINAL 에서 A 보다 B 가 낮았던 이유 가설 확인: NEUTRAL 이 많아 소수 클래스 정밀도가 떨어지는가)
  [4] 가장 많이 섞이는 쌍을 합쳤다고 가정했을 때의 Macro F1 변화 (그 쌍이 '소리로 구분이 어려운' 정도의 대략적인 척도)
저장: confusion_dev.npz (확률, 정답, fold), confusion_dev.txt

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서; probe_*.py 와 같은 폴더)
  py analyze_confusion.py --folds F0001            (스모크: 시간 측정)
  py analyze_confusion.py                           (전체; 약 1시간 안팎으로 추정, 미측정)
"""
import argparse
import csv
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P
import probe_improve as I
import probe_windows as PW

LOSSES = ["ce", "wce", "focal", "la"]
N_USER = 30


def read_ids(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {int(r["row_id"]) for r in csv.DictReader(fh)}


def load_windows_safe(root, rid):
    """PW.load_windows 와 같지만 본 데이터에 없는 행의 창은 건너뛴다 (cap 6000 밖 행)."""
    import glob
    pos = {int(r): j for j, r in enumerate(rid)}
    Xs, J, W, D = [], [], [], []
    for p in sorted(glob.glob(os.path.join(root, "feats", "WAV2VEC2_XLSR_300M_w", "part_*.npz"))):
        z = np.load(p)
        if len(z["row_id"]) == 0:
            continue
        lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in range(PW.L_LO, PW.L_HI + 1)]
        f = z["feats"][:, want, :].astype(np.float32).mean(axis=1)
        ok = np.array([int(r) in pos for r in z["row_id"]])
        Xs.append(f[ok])
        J += [pos[int(r)] for r in z["row_id"][ok]]
        W.append(z["win_idx"][ok]); D.append(z["win_dur"][ok])
    if not Xs:
        raise SystemExit("뒤쪽 창 특징이 없습니다: feats\\WAV2VEC2_XLSR_300M_w")
    return np.concatenate(Xs), np.array(J), np.concatenate(W), np.concatenate(D)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 쓰지 않음): " + f)

    from probe_more12k import load_more           # _x2 (+_x3) 불러오기: cap 6000 목록으로 거른다
    t0 = time.time()
    ids6000 = read_ids(os.path.join(a.root, "feat_more_cap6000.csv"))
    Xo, rid_o, _ = B.load_data(a.root)
    Xn, rid_n, _ = load_more(a.root)
    keep = np.array([int(r) in ids6000 for r in rid_n])
    Xn, rid_n = Xn[keep], rid_n[keep]
    dup = set(int(r) for r in rid_n) & set(int(r) for r in rid_o)
    if dup:
        k2 = np.array([int(r) not in dup for r in rid_n])
        Xn, rid_n = Xn[k2], rid_n[k2]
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
    Xw, Jw, Ww, Dw = load_windows_safe(a.root, rid)
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    natv = np.array([nat[n] for n in names])
    speakers = sorted(set(spk))
    print("행 %d개 (기존 %d + cap6000 신규 %d) | 로드 %.1f분" % (len(rid), int((~is_new).sum()), int(is_new.sum()), (time.time() - t0) / 60))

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

    _, _, _, Xnat = stats(np.ones(len(y), bool))
    rows_o, wts_o, _, _ = stats(~is_new)

    ys, ps_first, ps_w, fold_id = [], [], [], []
    t1 = time.time()
    for fi, S in enumerate(folds):
        k_ = fold_names.index(S)
        role = np.array([r[k_] for r in R])
        trm = np.array([s.startswith("tr") for s in role])
        vam = (role == "va") & ~is_new
        tem = (role == "te") & ~is_new
        tidx = np.where(tem)[0]
        local = {int(j): i for i, j in enumerate(tidx)}
        sel = np.array([i for i, j in enumerate(Jw) if int(j) in local], dtype=int)
        owner = np.array([local[int(Jw[i])] for i in sel], dtype=int)
        Xws, wd = Xw[sel], Dw[sel]
        rg = np.random.RandomState(9000 + fi * 1000 + N_USER * 10)
        rr = rows_o[S]
        vm = X[rr[rg.choice(len(rr), size=min(N_USER, len(rr)), replace=False, p=wts_o[S])]].mean(0)
        tests = [X[tem] - vm, Xws - vm]
        acc, n = None, 0
        for loss in LOSSES:
            for sd in range(a.seeds):
                zs, _, _ = I.fit_mlp2(Xnat[trm], y[trm], Xnat[vam], y[vam], tests, K, loss, seed=sd)
                pr = [P.softmax(z) for z in zs]
                acc = pr if acc is None else [u + v for u, v in zip(acc, pr)]
                n += 1
        out = [u / n for u in acc]
        ag, _ = PW.aggregate(out[0], owner, out[1], wd, len(tidx))
        ys.append(y[tem]); ps_first.append(ag["first"]); ps_w.append(ag["wmean"]); fold_id.append(np.full(tem.sum(), fi))
        if fi == 0:
            el = (time.time() - t1) / 60
            print("  첫 fold %s: %.1f분 -> 전체 약 %.1f분 (추정)" % (S, el, el * len(folds)))
    yall = np.concatenate(ys)
    Pf, Pw = np.concatenate(ps_first), np.concatenate(ps_w)
    np.savez(os.path.join(a.root, "confusion_dev.npz"), y=yall, p_first=Pf, p_wmean=Pw, fold=np.concatenate(fold_id),
             classes=np.array(names), folds=np.array(folds))

    def conf_mat(pred):
        M = np.zeros((K, K), int)
        for t, p in zip(yall, pred):
            M[t, p] += 1
        return M

    lines = ["=== 혼동 분석 (DEV %d fold, 정규화 N%d, 4손실 x 시드 %d, 시험 파일 %d개, FINAL 안 봄) ===" % (
        len(folds), N_USER, a.seeds, len(yall))]
    for tag, Pm in (("wmean (창 합치기)", Pw), ("first (앞 3초)", Pf)):
        pred = Pm.argmax(1)
        M = conf_mat(pred)
        lines.append("\n##### %s | Macro F1 %.4f, 정확도 %.3f #####" % (tag, P.macro_f1(yall, pred, K), float((pred == yall).mean())))
        if tag.startswith("first"):
            continue
        lines.append("\n[1] 혼동행렬 (행 = 정답, 열 = 예측, 행 기준 %). 앞 4글자만 표시")
        lines.append("  %-9s " % "" + " ".join("%5s" % n_[:4] for n_ in names) + "   개수")
        for i, n_ in enumerate(names):
            tot = max(M[i].sum(), 1)
            lines.append("  %-9s " % n_ + " ".join("%5.0f" % (100.0 * M[i, j] / tot) for j in range(K)) + "  %5d" % M[i].sum())
        lines.append("\n[2] 클래스별 정밀도 / 재현율 / F1, 가장 많이 헷갈리는 상대(오답 중 비율)")
        lines.append("  %-9s %6s %6s %6s  %s" % ("클래스", "정밀도", "재현율", "F1", "오답이 향하는 곳 (상위 3)"))
        for i, n_ in enumerate(names):
            tp = M[i, i]
            prec = tp / max(M[:, i].sum(), 1)
            rec = tp / max(M[i].sum(), 1)
            f1 = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
            wrong = M[i].copy(); wrong[i] = 0
            top = np.argsort(-wrong)[:3]
            tw = max(wrong.sum(), 1)
            lines.append("  %-9s %6.3f %6.3f %6.3f  %s" % (n_, prec, rec, f1, ", ".join(
                "%s %.0f%%" % (names[j], 100.0 * wrong[j] / tw) for j in top if wrong[j] > 0)))
        # [3] 자연 분포 가중
        cnt = np.bincount(yall, minlength=K).astype(float)
        wsamp = natv[yall] / np.maximum(cnt[yall], 1)
        Mw = np.zeros((K, K))
        for t, p, w in zip(yall, pred, wsamp):
            Mw[t, p] += w
        lines.append("\n[3] 자연 분포 가중 후 정밀도 / 재현율 / F1 (시험 집합이 클래스 상한이라서 하는 재계산)")
        lines.append("  %-9s %8s %8s %8s   %s" % ("클래스", "정밀도", "재현율", "F1", "가중 전 F1 -> 후"))
        f_before, f_after = [], []
        for i, n_ in enumerate(names):
            tp = Mw[i, i]
            prec = tp / max(Mw[:, i].sum(), 1e-12)
            rec = tp / max(Mw[i].sum(), 1e-12)
            f1w = 0.0 if tp == 0 else 2 * prec * rec / (prec + rec)
            tp0 = M[i, i]
            p0 = tp0 / max(M[:, i].sum(), 1); r0 = tp0 / max(M[i].sum(), 1)
            f10 = 0.0 if tp0 == 0 else 2 * p0 * r0 / (p0 + r0)
            f_before.append(f10); f_after.append(f1w)
            lines.append("  %-9s %8.3f %8.3f %8.3f   %.3f -> %.3f" % (n_, prec, rec, f1w, f10, f1w))
        lines.append("  Macro F1: 가중 전 %.4f -> 자연 분포 가중 후 %.4f" % (np.mean(f_before), np.mean(f_after)))
        # [4] 쌍 합치기
        lines.append("\n[4] 가장 많이 섞이는 쌍을 하나로 합쳤다고 가정했을 때의 Macro F1 (기준 %.4f)" % P.macro_f1(yall, pred, K))
        pairs = []
        for i in range(K):
            for j in range(i + 1, K):
                flow = M[i, j] + M[j, i]
                pairs.append((flow / max(M[i].sum() + M[j].sum(), 1), i, j))
        pairs.sort(reverse=True)
        for share, i, j in pairs[:6]:
            ym = np.where(yall == j, i, yall); pm = np.where(pred == j, i, pred)
            lines.append("  %s + %s: 두 클래스 파일 중 %.0f%% 가 서로 바뀜 | 합치면 Macro F1 %.4f (클래스 %d개 기준)" % (
                names[i], names[j], 100 * share, P.macro_f1(ym, pm, K), K - 1))
    lines.append("\n해석 주의: 시험 집합은 클래스 상한이라 자연 분포가 아님([3]이 그 보정). 클래스당 시험 파일이 적어 클래스별 값은 ±0.03 흔들릴 수 있음.")
    lines.append("      '소리가 비슷해서 섞인다'는 가설이고, 이 분석만으로 라벨 오류와 구분하지 못함.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "confusion_dev.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: confusion_dev.txt, confusion_dev.npz (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
