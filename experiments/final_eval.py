"""
final_eval.py - FINAL 평가 (M0003, M0004). 딱 한 번만 실행한다. 설정은 이미 고정되어 있고, 결과를 보고 바꾸지 않는다.

고정한 설정 (DEV 6 fold 결과로 정함; 이 스크립트에서는 아무것도 고르지 않는다)
  특징   : XLSR 층 9~15 평균(2048차원), 앞 3초 + 3초 뒤쪽 창(길이 가중 평균 wmean)
  모델   : MLP 256, 손실 4종(ce, wce, focal, la) x 시드 2 앙상블
  정규화 : 화자 정규화 natmean (사용자 평균 = 그 사용자의 발화 N개 평균, 자연 분포 비율로 뽑음; k=0)
           주 평가는 N=30. N=10, N=100 과 정규화 없는 모델(base, 발화 10개 미만일 때 쓰는 모델)은 참고로 같이 보고
  보정   : 검증 파일로 온도 T (DEV 와 같은 방식)
  학습   : 기존 특징 + cap 6000 신규 22,933개 (cap 12000 추가분, FINAL 시험 파일용으로 새로 뽑은 특징은 학습에 안 씀)
  각 FINAL fold 의 학습 화자는 나머지 7명, 시험 화자 문장은 학습에서 제외 (프로토콜 v2 의 fold_<화자> 역할 열 그대로)

평가 집합 (두 가지를 같이 보고, 어느 쪽이 주인지 미리 정함)
  A. DEV 비교용  : DEV 시험과 같은 방식으로 정해진 파일(= 예전에 이미 특징이 있던 FINAL 시험 파일, 클래스 상한 있음). 주 비교 대상.
                  DEV 6 fold 결과(N30 wmean: fold 평균 0.5439, 합산 0.5508, fold 범위 0.432~0.657)와 직접 비교한다.
  B. 자연 분포   : FINAL 화자의 시험(te) 파일 전부. 서비스에서 만날 실제 비율에 가까움. Macro F1 과 정확도를 같이 본다.

해석 규칙 (결과를 보기 전에 정함)
  - A 의 N30 wmean Macro F1 이 DEV fold 범위(0.432~0.657) 안이면 '일반화 확인', 밖(특히 0.43 미만)이면 그대로 보고한다.
  - 어느 쪽이든 모델/설정은 FINAL 결과를 보고 바꾸지 않는다. 화자 2명뿐이라 신뢰구간은 넓다(±0.02 이상).

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서; probe_big.py 등과 같은 폴더)
  py final_eval.py --check      (점검만: 파일 개수, 학습/시험 겹침 여부. 점수 계산 없음, 몇 분)
  py final_eval.py --run        (본 평가. 한 번만! 약 1시간 이상으로 추정)
  다시 돌리려면 --force 가 필요하다 (결과를 보고 고르는 일을 막기 위한 안전장치).
만드는 파일: final_result.txt, final_lock.txt
"""
import argparse
import csv
import glob
import os
import sys
import time
from collections import Counter

import numpy as np

import probe_big as B
import probe_loso as P
import probe_improve as I
import probe_windows as PW
import probe_ens as E

LOSSES = ["ce", "wce", "focal", "la"]
FINAL = ["M0003", "M0004"]
NS = (10, 30, 100)
MAIN_N = 30
XLSR = B.XLSR


def final_te_rows(root):
    """splits_v2.csv 에서 FINAL 화자별 시험(te) 행 번호."""
    out = {S: [] for S in FINAL}
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            for S in FINAL:
                if r.get("fold_" + S) == "te":
                    out[S].append(i)
    return out


def read_ids(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return {int(r["row_id"]) for r in csv.DictReader(fh)}


def load_parts(dirs, keep_ids=None, only_ids=None):
    """feats 폴더들의 앞 3초 특징 (층 9~15 평균). crop_dur<0 (추출 실패)인 행은 제외하고 개수를 센다."""
    Xs, Rs, bad = [], [], 0
    for d in dirs:
        for p in sorted(glob.glob(os.path.join(d, "part_*.npz"))):
            z = np.load(p)
            lay = [int(v) for v in z["layers"]]
            want = [lay.index(l) for l in range(B.L_LO, B.L_HI + 1)]
            r = z["row_id"]
            ok = np.ones(len(r), bool)
            if "crop_dur" in z.files:
                ok &= z["crop_dur"] >= 0
            bad += int((~ok).sum())
            if keep_ids is not None:
                ok &= np.array([int(v) in keep_ids for v in r])
            if only_ids is not None:
                ok &= np.array([int(v) in only_ids for v in r])
            if not ok.any():
                continue
            Xs.append(z["feats"][:, want, :][ok].astype(np.float32).mean(axis=1))
            Rs.append(r[ok])
    if not Xs:
        return np.zeros((0, 2048), np.float32), np.zeros(0, np.int64), bad
    return np.concatenate(Xs), np.concatenate(Rs), bad


def load_final_windows(root, pos, dim=2048):
    parts = sorted(glob.glob(os.path.join(root, "feats", XLSR + "_wf2", "part_*.npz")))
    Xs, J, D = [], [], []
    for p in parts:
        z = np.load(p)
        if len(z["row_id"]) == 0:
            continue
        lay = [int(v) for v in z["layers"]]
        want = [lay.index(l) for l in range(B.L_LO, B.L_HI + 1)]
        feats = z["feats"][:, want, :].astype(np.float32).mean(axis=1)
        keep = np.array([int(r) in pos for r in z["row_id"]])
        if not keep.any():
            continue
        Xs.append(feats[keep])
        J += [pos[int(r)] for r in z["row_id"][keep]]
        D.append(z["win_dur"][keep])
    if not Xs:
        return np.zeros((0, dim), np.float32), np.zeros(0, int), np.zeros(0, np.float32), len(parts)
    return np.concatenate(Xs), np.array(J), np.concatenate(D), len(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--check", action="store_true", help="점검만 (점수 계산 없음)")
    ap.add_argument("--run", action="store_true", help="본 평가 (한 번만)")
    ap.add_argument("--force", action="store_true", help="이미 한 번 돌렸어도 다시 돌림 (결과를 보고 고르는 일을 막기 위한 장치)")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--draws", type=int, default=3)
    a = ap.parse_args()
    if a.check == a.run:
        raise SystemExit("--check 또는 --run 중 하나를 고르세요.")
    lock = os.path.join(a.root, "final_lock.txt")
    resf = os.path.join(a.root, "final_result.txt")
    if a.run and (os.path.exists(lock) or os.path.exists(resf)) and not a.force:
        raise SystemExit("이미 FINAL 평가를 시작했거나 끝냈습니다 (%s / %s 있음).\n"
                         "결과를 보고 설정을 바꿔 다시 돌리면 FINAL 이 DEV 가 되어 버립니다. 정말 필요하면 --force 를 쓰세요.\n"
                         "(중간에 오류로 멈췄고 결과를 한 번도 못 봤다면 final_lock.txt 를 지우고 다시 실행해도 됩니다.)" % (lock, resf))

    t0 = time.time()
    p6 = os.path.join(a.root, "feat_more_cap6000.csv")
    if not os.path.exists(p6):
        raise SystemExit("feat_more_cap6000.csv 가 없습니다.")
    ids6000 = read_ids(p6)
    te_rows = final_te_rows(a.root)
    te_all = set(i for v in te_rows.values() for i in v)

    # ---- 앞 3초 특징: 기존(old) + cap 6000 신규(mid) + FINAL 시험용 추가분(extra)
    Xo, rid_o, _ = B.load_data(a.root)
    x2_dirs = [os.path.join(a.root, "feats", XLSR + "_x2")]
    Xm, rid_m, bad_m = load_parts(x2_dirs, keep_ids=ids6000)
    ex_dirs = [os.path.join(a.root, "feats", XLSR + s) for s in ("_x2", "_x3", "_xf")]
    Xe, rid_e, bad_e = load_parts(ex_dirs, only_ids=te_all)
    X = np.concatenate([Xo, Xm, Xe])
    rid = np.concatenate([rid_o, rid_m, rid_e])
    src = np.concatenate([np.zeros(len(rid_o), int), np.ones(len(rid_m), int), np.full(len(rid_e), 2)])
    _, first = np.unique(rid, return_index=True)
    first = np.sort(first)
    X, rid, src = X[first], rid[first], src[first]
    del Xo, Xm, Xe
    have = set(int(r) for r in rid)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    spk, nat = I.read_meta(a.root, rid)
    fold_names, roles = P.load_roles(a.root, have)
    R = [roles[int(r)] for r in rid]
    natv = np.array([nat[n] for n in names])
    speakers = sorted(set(spk))
    pos = {int(r): j for j, r in enumerate(rid)}
    Xw, Jw, Dw, nwp = load_final_windows(a.root, pos, X.shape[1])
    print("행 %d개 (기존 %d, cap6000 신규 %d, FINAL 시험용 추가 %d) | 뒤쪽 창 %d개 (part %d) | 로드 %.1f분" % (
        len(rid), int((src == 0).sum()), int((src == 1).sum()), int((src == 2).sum()), len(Jw), nwp, (time.time() - t0) / 60))

    # ---- 점검
    probs = []
    for S in FINAL:
        k_ = fold_names.index(S)
        role = np.array([r[k_] for r in R])
        trm = np.array([s.startswith("tr") for s in role]) & (src <= 1)
        vam = (role == "va") & (src == 0)
        tem = role == "te"
        n_split = len(te_rows[S])
        n_feat = int(tem.sum())
        miss = n_split - n_feat
        print("\n[%s] 분할표의 시험 파일 %d개 | 특징 있는 시험 파일 %d개 (기존 %d, cap6000 %d, 추가 %d) | 특징 없음/실패 %d개" % (
            S, n_split, n_feat, int((tem & (src == 0)).sum()), int((tem & (src == 1)).sum()), int((tem & (src == 2)).sum()), miss))
        print("      학습 %d개, 검증 %d개 | 학습 중 시험 화자 파일 %d개 (0 이어야 함) | 학습과 시험 겹침 %d개 (0 이어야 함)" % (
            int(trm.sum()), int(vam.sum()), int((spk[trm] == S).sum()), int((trm & tem).sum())))
        if (spk[trm] == S).any() or (trm & tem).any():
            raise SystemExit("학습 집합에 시험 화자의 파일이 섞여 있습니다. 중단합니다.")
        if (spk[tem] != S).any():
            raise SystemExit("시험 역할 파일 중 다른 화자가 있습니다. 중단합니다.")
        cc = Counter(names[c] for c in y[tem])
        print("      시험 파일 클래스별(자연 분포): %s" % dict(sorted(cc.items())))
        probs.append(miss)
    print("\n뒤쪽 창이 있는 시험 파일 %d개 (창 %d개). 길이 4초 이상 파일의 창이 전부 있어야 함 "
          "(final_windows_list.csv 의 목록과 비교)." % (len(set(Jw.tolist())), len(Jw)))
    lw = os.path.join(a.root, "final_windows_list.csv")
    if os.path.exists(lw):
        with open(lw, newline="", encoding="utf-8-sig") as fh:
            need = {int(r["row_id"]) for r in csv.DictReader(fh)}
        got = {int(rid[j]) for j in set(Jw.tolist())}
        print("      목록 %d개 중 창이 있는 파일 %d개, 없는 파일 %d개" % (len(need), len(need & got), len(need - got)))
        if need - got:
            print("      경고: 창이 없는 파일이 있습니다 (extract_final_rows.py 를 끝까지 돌렸는지, 실패 파일인지 확인).")
    if a.check:
        print("\n점검 끝. (점수는 계산하지 않았습니다.) 이상 없으면: py final_eval.py --run")
        return
    if any(m > 0 for m in probs):
        raise SystemExit("특징이 없는 FINAL 시험 파일이 있습니다. extract_final_rows.py 를 먼저 끝까지 돌리세요 "
                         "(실패 파일이 있으면 그 개수를 알려 주세요: 빼고 진행할지 함께 정합니다).")

    # ---- 본 평가
    with open(lock, "w", encoding="utf-8") as fh:
        fh.write("FINAL 평가 시작 %s\n명령: %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), " ".join(sys.argv)))
    print("\n=== FINAL 평가 시작 (한 번만 실행) ===")
    mid_or_old = src <= 1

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

    _, _, _, Xnat = stats(mid_or_old)                       # 학습용 정규화: 기존 + cap6000 행의 화자별 평균
    rows_o, wts_o, _, _ = stats(src == 0)                    # 사용자 평균 표본: 기존 행에서 (DEV 와 같은 방식)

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

    rec = {}                       # key -> 폴드별 [draw 별 확률 (시험 행 순서)]
    yt_l, src_l, nc_l, spk_l, T_n, T_b = [], [], [], [], [], []
    t1 = time.time()
    for fi, S in enumerate(FINAL):
        k_ = fold_names.index(S)
        role = np.array([r[k_] for r in R])
        trm = np.array([s.startswith("tr") for s in role]) & (src <= 1)
        vam = (role == "va") & (src == 0)
        tem = role == "te"
        tidx = np.where(tem)[0]
        local = {int(j): i for i, j in enumerate(tidx)}
        sel = np.array([i for i, j in enumerate(Jw) if int(j) in local], dtype=int)
        owner = np.array([local[int(Jw[i])] for i in sel], dtype=int)
        Xws, wd = Xw[sel], Dw[sel]
        yt_l.append(y[tem]); src_l.append(src[tem]); spk_l.append(spk[tem])

        # base (정규화 없음)
        p0, pw, pv = ensemble(X, trm, vam, [X[tem], Xws, X[vam]])
        agg, nc = PW.aggregate(p0, owner, pw, wd, len(tidx))
        nc_l.append(nc)
        T_b.append(E.fit_temp(np.log(np.clip(pv, 1e-9, 1)), y[vam]))
        for m in ("first", "wmean"):
            rec.setdefault(("base", 0, m), []).append([agg[m]])
        print("  %s base 앙상블 완료 | 경과 %.1f분" % (S, (time.time() - t1) / 60))

        # natmean (N = 10, 30, 100)
        vm = {}
        for N in NS:
            for d in range(a.draws):
                vm[(N, d)] = sample_mean(S, N, 20000 + fi * 1000 + N * 10 + d)
        keys = list(vm)
        tests = []
        for kk in keys:
            tests += [X[tem] - vm[kk], Xws - vm[kk]]
        tests.append(Xnat[vam])
        out = ensemble(Xnat, trm, vam, tests)
        T_n.append(E.fit_temp(np.log(np.clip(out[-1], 1e-9, 1)), y[vam]))
        grp = {}
        for i, (N, d) in enumerate(keys):
            ag, _ = PW.aggregate(out[2 * i], owner, out[2 * i + 1], wd, len(tidx))
            for m in ("first", "wmean"):
                grp.setdefault((N, m), []).append(ag[m])
        for (N, m), lst in grp.items():
            rec.setdefault(("nat", N, m), []).append(lst)
        print("  %s 정규화 앙상블 완료 | 경과 %.1f분" % (S, (time.time() - t1) / 60))

    ys = np.concatenate(yt_l)
    srcs = np.concatenate(src_l)
    ncs = np.concatenate(nc_l)
    nF = len(FINAL)
    lens = [len(v) for v in yt_l]
    offs = np.concatenate([[0], np.cumsum(lens)])

    def draws_of(key):
        return len(rec[key][0])

    def full(key, d):
        return np.concatenate([rec[key][fi][d] for fi in range(nF)])

    def f1_sub(key, mask, per_fold=False):
        """draw 평균 Macro F1. mask: 전체(두 fold 이어붙인) 행에 대한 불리언."""
        D = draws_of(key)
        if per_fold:
            res = []
            for fi in range(nF):
                m = mask[offs[fi]:offs[fi + 1]]
                res.append(float(np.mean([P.macro_f1(yt_l[fi][m], rec[key][fi][d][m].argmax(1), K) for d in range(D)])))
            return res
        return float(np.mean([P.macro_f1(ys[mask], full(key, d)[mask].argmax(1), K) for d in range(D)]))

    def acc_sub(key, mask):
        D = draws_of(key)
        return float(np.mean([(full(key, d)[mask].argmax(1) == ys[mask]).mean() for d in range(D)]))

    A = srcs == 0
    Bm = np.ones(len(ys), bool)
    lines = ["=== FINAL 평가 (화자 %s, 한 번만 실행, 시드 %d, 표본 %d번 평균, 4손실 앙상블) ===" % (" ".join(FINAL), a.seeds, a.draws)]
    lines.append("설정: XLSR 9~15 + MLP256 4손실 앙상블 + 화자 정규화(주 N=%d) + 3초 창 길이 가중 평균 + 온도 보정 | 학습: 기존 + cap6000 신규" % MAIN_N)
    lines.append("시험 파일: A(DEV 비교용) %d개, B(자연 분포 전체) %d개 | fold별 %s" % (int(A.sum()), len(ys), dict(zip(FINAL, lens))))
    lines.append("DEV 기준(참고): N30 wmean fold 평균 0.5439, 합산 0.5508, fold 범위 0.432~0.657 (DEV 6 fold, 같은 설정)")

    def block(title, mask):
        lines.append("\n[%s] n=%d" % (title, int(mask.sum())))
        lines.append("  %-22s %s | %-7s %-7s %-7s" % ("설정", " ".join("%-7s" % s for s in FINAL), "fold평균", "합산", "정확도"))
        for lab, key in (("base first", ("base", 0, "first")), ("base wmean", ("base", 0, "wmean")),
                         ("정규화 N10 first", ("nat", 10, "first")), ("정규화 N10 wmean", ("nat", 10, "wmean")),
                         ("정규화 N30 first", ("nat", 30, "first")), ("정규화 N30 wmean ★주", ("nat", 30, "wmean")),
                         ("정규화 N100 first", ("nat", 100, "first")), ("정규화 N100 wmean", ("nat", 100, "wmean"))):
            f = f1_sub(key, mask, per_fold=True)
            lines.append("  %-22s %s | %-7.4f %-7.4f %-7.3f" % (
                lab, " ".join("%-7.3f" % v for v in f), np.mean(f), f1_sub(key, mask), acc_sub(key, mask)))

    block("A. DEV 비교용 (주 비교)", A)
    block("B. 자연 분포 (FINAL 시험 파일 전부)", Bm)

    kmain = ("nat", MAIN_N, "wmean")
    lines.append("\n[C] 클래스별 F1 (주 설정 N%d wmean, draw 평균): A / B / B 시험 파일 수" % MAIN_N)
    lines.append("  %-9s %6s %6s %8s" % ("클래스", "A", "B", "B 개수"))
    pa, pb = [], []
    for d in range(draws_of(kmain)):
        pa.append([f for f, _ in P.per_class_f1(ys[A], full(kmain, d)[A].argmax(1), K)])
        pb.append([f for f, _ in P.per_class_f1(ys, full(kmain, d).argmax(1), K)])
    pa, pb = np.mean(pa, 0), np.mean(pb, 0)
    cb = np.bincount(ys, minlength=K)
    for c, n in enumerate(names):
        lines.append("  %-9s %6.3f %6.3f %8d" % (n, pa[c], pb[c], int(cb[c])))
    lines.append("  (참고) 항상 '%s' 라고 답하는 기준선의 B 정확도: %.3f" % (names[int(cb.argmax())], cb.max() / cb.sum()))

    lines.append("\n[D] 발화 길이(창 개수)별 정확도 (B, 주 설정, 표본 첫 번째)")
    p3 = full(kmain, 0).argmax(1)
    for lab, msk in (("창 1개 (4초 미만)", ncs == 1), ("창 2개 이상", ncs >= 2)):
        if msk.any():
            lines.append("  %-18s n=%-5d 정확도 %.3f" % (lab, int(msk.sum()), float((p3[msk] == ys[msk]).mean())))

    def calibrated(mask):
        out = []
        for fi in range(nF):
            pr = rec[kmain][fi][0]
            out.append(P.softmax(np.log(np.clip(pr, 1e-9, 1)) / T_n[fi]))
        return np.concatenate(out)[mask]

    lines.append("\n[E] 보정(온도 T)과 확신도 구간표 (주 설정, 표본 첫 번째) | T(fold) %s" % " ".join("%.2f" % t for t in T_n))
    for lab, mask in (("A", A), ("B", Bm)):
        pc = calibrated(mask)
        e, nll = E.ece_nll(pc, ys[mask])
        lines.append("  %s: ECE %.3f | NLL %.3f" % (lab, e, nll))
    pc = calibrated(Bm)
    conf, pred = pc.max(1), pc.argmax(1)
    lines.append("  B 확신도 구간      비율     실제 정답률")
    for lo, hi in ((0, .3), (.3, .4), (.4, .5), (.5, .6), (.6, .8), (.8, 1.01)):
        mm = (conf >= lo) & (conf < hi)
        if mm.any():
            lines.append("    %.1f ~ %.1f   %6.1f%%     %6.1f%%  (n=%d)" % (
                lo, min(hi, 1.0), 100 * mm.mean(), 100 * (pred[mm] == ys[mm]).mean(), int(mm.sum())))
    fa = f1_sub(kmain, A, per_fold=True)
    lines.append("\n[F] 판정 (미리 정한 규칙): A 의 N%d wmean fold 평균 %.4f, 합산 %.4f; DEV fold 범위 0.432~0.657 -> %s" % (
        MAIN_N, np.mean(fa), f1_sub(kmain, A),
        "범위 안: 일반화 확인 (화자 2명뿐이라 신뢰구간은 넓음)" if 0.432 <= np.mean(fa) <= 0.657 else
        ("범위 위: 그대로 보고 (설정은 바꾸지 않음)" if np.mean(fa) > 0.657 else "범위 아래: 그대로 보고 (설정은 바꾸지 않음)")))
    lines.append("해석 주의: 시험 화자 2명 -> 화자 효과가 크다. 점수 차 ±0.02 이내는 의미 있는 차이로 보지 않는다. FINAL 결과로 설정을 바꾸지 않는다.")
    for ln in lines:
        print(ln)
    with open(resf, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    with open(lock, "a", encoding="utf-8") as fh:
        fh.write("완료 %s (%.1f분)\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), (time.time() - t0) / 60))
    print("\n저장: final_result.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
