"""
probe_head.py - 층 구간 / 은닉 크기 / 학습 길이를 바꾸면 더 좋아지는가 (새 추출 없음, numpy 만 사용, FINAL fold 안 봄)

이미 시험한 것(probe_improve.py): 입력 잡음 0.3, mixup 0.4, 은닉 512 + 드롭아웃 0.5 -> 여기서는 다시 하지 않는다.
여기서 처음 보는 것 (모두 지금 최종 후보의 정규화 N30 설정에서, 3초 앞 창만 'first' 로 비교한다. 창 합치기 효과는 이것들과 독립이라고 가정)
  base      : 층 9~15 평균(2048차원), 은닉 256, 드롭아웃 0.3, 30 epoch      (지금 설정)
  base_s1   : base 와 같은데 시드만 다름                                      (시드 잡음 크기를 재는 대조군)
  L9-12     : 층 9~12 평균
  L12-15    : 층 12~15 평균
  cat       : (층 9~11 평균) 와 (층 13~15 평균) 를 이어 붙임 (4096차원)
  h512      : 은닉 512, 드롭아웃 0.3
  h1024     : 은닉 1024, 드롭아웃 0.5
  long      : 학습률 5e-4, 최대 50 epoch, patience 8
선별은 속도를 위해 손실 wce 하나, 시드 1개, 사용자 평균 표본 N30 2번으로 한다 (앙상블이 아님: 절대 점수는 앙상블보다 낮다).
학습 데이터는 지금 채택한 것(기존 + cap 6000 신규 22,933개), 시험/검증은 기존 파일로 고정.

판정 규칙 (결과를 보기 전에 정함; DEV 6 fold 평균 Macro F1, base 대비)
  차이 >= +0.010 이고 6 fold 중 5개 이상에서 base 보다 높음 : 후보 -> 4손실 x 시드 앙상블로 한 번 더 확인한 뒤 채택 여부 결정
  그 밖 : 지금 설정 유지 (설정 고정)
  (base_s1 - base 가 시드 잡음의 크기다. 후보의 차이가 이 크기 안쪽이면 의미 없음으로 본다.)
주의: 변형 약 7개를 DEV 점수로 고르므로 약간 낙관적이다. FINAL 은 안 봄.

쓰는 법 (cmd; probe_final_cfg.py 와 같은 폴더)
  py probe_head.py --folds F0001 --draws 1        (스모크: 시간 측정)
  py probe_head.py                                 (전체)
  --only base L9-12   : 일부 변형만

만드는 파일: probe_head.txt
"""
import argparse
import csv
import glob
import os
import time

import numpy as np

import probe_big as B
import probe_loso as P
import probe_improve as I

N_USER = 30
NLAY = 7                      # 층 9..15 -> 위치 0..6

VARIANTS = {
    "base":    dict(feat="all",    seed=0, kw={}),
    "base_s1": dict(feat="all",    seed=1, kw={}),
    "L9-12":   dict(feat="l9_12",  seed=0, kw={}),
    "L12-15":  dict(feat="l12_15", seed=0, kw={}),
    "cat":     dict(feat="cat",    seed=0, kw={}),
    "h512":    dict(feat="all",    seed=0, kw=dict(hidden=512)),
    "h1024":   dict(feat="all",    seed=0, kw=dict(hidden=1024, drop=0.5)),
    "long":    dict(feat="all",    seed=0, kw=dict(lr=5e-4, epochs=50, patience=8)),
}


def feat_of(LY, kind):
    f = lambda a, b: LY[:, a:b, :].astype(np.float32).mean(axis=1)
    if kind == "all":
        return f(0, NLAY)
    if kind == "l9_12":
        return f(0, 4)
    if kind == "l12_15":
        return f(3, NLAY)
    if kind == "cat":
        return np.concatenate([f(0, 3), f(4, NLAY)], axis=1)
    raise ValueError(kind)


def load_layers(root, ids6000):
    """행마다 층 9~15 의 (평균+표준편차) 특징을 층별로 (float16) 모아서 돌려준다. 기존 + _x + (_x2 중 cap 6000 목록)."""
    F, OD, RID = P.load_feats(root, B.XLSR)
    Ls = [F[:, B.L_LO - 1:B.L_HI, :].astype(np.float16)]
    Rs = [RID]
    del F
    for suf, filt in (("_x", False), ("_x2", True)):
        for p in sorted(glob.glob(os.path.join(root, "feats", B.XLSR + suf, "part_*.npz"))):
            z = np.load(p)
            lay = [int(v) for v in z["layers"]]
            want = [lay.index(l) for l in range(B.L_LO, B.L_HI + 1)]
            r = z["row_id"]
            keep = np.array([int(v) in ids6000 for v in r]) if filt else np.ones(len(r), bool)
            if not keep.any():
                continue
            Ls.append(z["feats"][:, want, :][keep].astype(np.float16))
            Rs.append(r[keep])
    LY = np.concatenate(Ls)
    rid = np.concatenate(Rs)
    _, first = np.unique(rid, return_index=True)
    first = np.sort(first)
    return LY[first], rid[first]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=None)
    ap.add_argument("--draws", type=int, default=2)
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    folds = a.folds or P.DEV
    for f in folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 보지 않음): " + f)
    names_v = a.only or list(VARIANTS)
    if "base" not in names_v:
        names_v = ["base"] + names_v
    for v in names_v:
        if v not in VARIANTS:
            raise SystemExit("모르는 변형: " + v)

    t0 = time.time()
    p6 = os.path.join(a.root, "feat_more_cap6000.csv")
    if not os.path.exists(p6):
        raise SystemExit("feat_more_cap6000.csv 가 없습니다.")
    with open(p6, newline="", encoding="utf-8-sig") as fh:
        ids6000 = {int(r["row_id"]) for r in csv.DictReader(fh)}
    LY, rid = load_layers(a.root, ids6000)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    spk, nat = I.read_meta(a.root, rid)
    # is_new = _x2 에서 온 cap 6000 신규 행 (probe_more_data.py 의 is_new 와 같은 뜻). 시험/검증은 항상 기존 행만.
    x2_ids = set()
    for p in sorted(glob.glob(os.path.join(a.root, "feats", B.XLSR + "_x2", "part_*.npz"))):
        x2_ids.update(int(v) for v in np.load(p)["row_id"])
    is_new = np.array([int(r) in x2_ids and int(r) in ids6000 for r in rid])
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    natv = np.array([nat[n] for n in names])
    speakers = sorted(set(spk))
    spk_idx = np.array([speakers.index(s) for s in spk])
    rows_of = {s: np.where((spk == s) & ~is_new)[0] for s in speakers}
    wts = {}
    for s in speakers:
        rr = rows_of[s]
        cc = np.bincount(y[rr], minlength=K).astype(float)
        w = natv[y[rr]] / np.maximum(cc[y[rr]], 1)
        wts[s] = w / w.sum()
    print("행 %d개 (기존 %d + cap6000 신규 %d) | 로드 %.1f분" % (len(rid), int((~is_new).sum()), int(is_new.sum()),
                                                          (time.time() - t0) / 60))

    # 사용자 평균 표본 (모든 변형이 같은 파일 번호를 쓴다)
    picks = {}
    for fi, S in enumerate(folds):
        for d in range(a.draws):
            rg = np.random.RandomState(9000 + fi * 1000 + N_USER * 10 + d)
            rr = rows_of[S]
            picks[(S, d)] = rr[rg.choice(len(rr), size=min(N_USER, len(rr)), replace=False, p=wts[S])]

    res = {v: [] for v in names_v}          # 변형 -> fold 별 F1
    pooled_p = {v: [] for v in names_v}
    ys = []
    for fi, S in enumerate(folds):
        k_ = fold_names.index(S)
        role = np.array([r[k_] for r in R])
        tem = (role == "te") & ~is_new
        ys.append(y[tem])
    kinds = []
    for v in names_v:
        if VARIANTS[v]["feat"] not in kinds:
            kinds.append(VARIANTS[v]["feat"])
    t1 = time.time()
    for kind in kinds:
        X = feat_of(LY, kind)
        mu_nat = np.stack([(X[rows_of[s]] * wts[s][:, None]).sum(0) for s in speakers])
        Xnat = X - mu_nat[spk_idx]
        for v in names_v:
            if VARIANTS[v]["feat"] != kind:
                continue
            cfg = VARIANTS[v]
            tv = time.time()
            for fi, S in enumerate(folds):
                k_ = fold_names.index(S)
                role = np.array([r[k_] for r in R])
                trm = np.array([s.startswith("tr") for s in role])
                vam = (role == "va") & ~is_new
                tem = (role == "te") & ~is_new
                tests = [X[tem] - X[picks[(S, d)]].mean(0) for d in range(a.draws)]
                zs, best, ep = I.fit_mlp2(Xnat[trm], y[trm], Xnat[vam], y[vam], tests, K, "wce",
                                          seed=cfg["seed"], **cfg["kw"])
                ps = [P.softmax(z) for z in zs]
                res[v].append(float(np.mean([P.macro_f1(y[tem], p.argmax(1), K) for p in ps])))
                pooled_p[v].append(ps)
                if fi == 0:
                    print("  %-8s 첫 fold %s: %.1f분 (epoch %d) -> 전체 약 %.1f분" % (
                        v, S, (time.time() - tv) / 60, ep, (time.time() - tv) / 60 * len(folds)))
            print("  %-8s 완료 | fold 평균 %.4f | 경과 %.1f분" % (v, np.mean(res[v]), (time.time() - t0) / 60))
        del X, Xnat

    yall = np.concatenate(ys)
    nF = len(folds)

    def pooled(v):
        D = a.draws
        return float(np.mean([P.macro_f1(yall, np.concatenate([pooled_p[v][fi][d] for fi in range(nF)]).argmax(1), K)
                              for d in range(D)]))

    lines = ["=== 층 구간 / 은닉 크기 / 학습 길이 (DEV %d fold, 정규화 N%d, 앞 3초 first, 손실 wce 시드 1, 표본 %d번, FINAL 안 봄) ===" % (
        nF, N_USER, a.draws)]
    lines.append("학습 행: 기존 + cap 6000 신규 | 시험 파일 %d개 (fold 합)" % len(yall))
    lines.append("\n[1] 시험 Macro F1: fold 별 / 평균 / 합산 / base 대비 차이 / base 보다 높은 fold")
    lines.append("  %-9s %s | %-7s %-7s %-8s %s" % ("변형", " ".join("%-6s" % f for f in folds), "평균", "합산", "차이", "승"))
    fb = res["base"]
    for v in names_v:
        f_ = res[v]
        tail = "" if v == "base" else " %+8.4f %d/%d" % (np.mean(f_) - np.mean(fb), sum(1 for u, w in zip(f_, fb) if u > w), nF)
        lines.append("  %-9s %s | %-7.4f %-7.4f%s" % (v, " ".join("%-6.3f" % x for x in f_), np.mean(f_), pooled(v), tail))
    if "base_s1" in res:
        lines.append("\n  시드 잡음 (base_s1 - base): %+.4f" % (np.mean(res["base_s1"]) - np.mean(fb)))
    lines.append("\n[2] 판정 (기준: base 대비 +0.010 이상 & 6 fold 중 5개 이상)")
    cand = []
    for v in names_v:
        if v in ("base", "base_s1"):
            continue
        d = np.mean(res[v]) - np.mean(fb)
        w = sum(1 for u, x in zip(res[v], fb) if u > x)
        ok = d >= 0.010 and w >= min(5, nF)
        lines.append("  %-9s %+.4f, %d/%d => %s" % (v, d, w, nF, "후보 (앙상블로 한 번 더 확인)" if ok else "기준 미달"))
        if ok:
            cand.append(v)
    lines.append("  => " + ("후보: " + ", ".join(cand) if cand else "후보 없음 -> 지금 설정 유지 (설정 고정)"))
    lines.append("\n해석 기준: 시험 파일 약 3,900개라 Macro F1 ±0.01 이내는 '변화 없음'. 단일 시드라 시드 잡음(위 base_s1)보다 작은 차이는 의미 없음.")
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "probe_head.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: probe_head.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
