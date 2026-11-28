"""
train_deploy.py - 배포용 모델 학습 (화자 8명 전체, FINAL 평가가 끝난 뒤에만). 평가 점수를 새로 고르지 않는다.

고정 설정 (DEV 6 fold로 정하고 FINAL 2 화자로 확인한 것 그대로)
  특징 : XLSR 층 9~15 평균 (2048차원), 앞 3초 (+ 필요하면 뒤쪽 3초 창)
  모델 : MLP 256, 손실 4종(ce, wce, focal, la) x 시드 2 앙상블.  두 묶음을 따로 학습한다
         nat  : 화자 정규화 모델 (입력 = 특징 - 그 사용자의 평균). 사용자 발화가 충분히 쌓였을 때 사용
         base : 정규화 없는 모델. 사용자 발화가 부족할 때(콜드 스타트) 사용
  보정 : 검증 파일로 온도 T (DEV/FINAL 평가와 같은 방식)
  학습 : 기존 특징 + cap 6000 신규 (프로토콜 평가와 같은 데이터), 화자 8명 전부의 파일.
         검증 = 'fold_M0003' 열의 va 문장 키(전체 문장의 약 10%)에 해당하는 모든 화자의 파일, 학습에서 제외.
         (검증 문장은 학습 문장과 겹치지 않는다. 다만 화자는 학습에도 있으므로 T 는 새 화자에서보다 조금 자신만만할 수 있다.
          FINAL 평가의 T 는 1.10/1.20 이었다.)

만드는 파일: deploy_model.npz (+ deploy_report.txt). 서버는 emotion_infer.py 로 이 파일을 읽는다.

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서; probe_*.py, final_eval.py 와 같은 폴더)
  py train_deploy.py --check          (파일 개수/검증 분리 점검만, 학습 없음)
  py train_deploy.py                  (본 학습, 약 1시간 이상으로 추정, 미측정)
"""
import argparse
import csv
import json
import os
import re
import time

import numpy as np

import probe_big as B
import probe_loso as P
import probe_improve as I
import probe_ens as E
from final_eval import load_parts, read_ids

LOSSES = ["ce", "wce", "focal", "la"]
XLSR = B.XLSR


def fit_mlp_params(Xtr, ytr, Xva, yva, K, loss, hidden=256, epochs=30, lr=1e-3, wd=1e-3, drop=0.3,
                   bs=256, patience=5, seed=0, gamma=2.0, tau=1.0):
    """probe_improve.fit_mlp2 와 같은 학습(잡음/mixup 없음) + 가중치를 돌려준다. (같은 시드면 같은 결과: 시험으로 확인)"""
    rng = np.random.RandomState(seed)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    A, V = (Xtr - mu) / sd, (Xva - mu) / sd
    n, d = A.shape
    cnt = np.bincount(ytr, minlength=K).astype(np.float64)
    prior = (cnt + 1.0) / (cnt.sum() + K)
    cw = np.where(cnt > 0, n / (K * np.maximum(cnt, 1)), 0.0).astype(np.float32)
    logprior = np.log(prior).astype(np.float32)
    W1 = (rng.randn(d, hidden) * np.sqrt(2.0 / d)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = (rng.randn(hidden, K) * np.sqrt(2.0 / hidden)).astype(np.float32)
    b2 = np.zeros(K, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    step = 0
    best, bestp, bad = -1.0, [p.copy() for p in params], 0

    def forward(X, train):
        h = np.maximum(X @ params[0] + params[1], 0)
        mask = None
        if train and drop > 0:
            mask = (rng.rand(*h.shape) > drop).astype(np.float32) / (1 - drop)
            h = h * mask
        return h, mask, h @ params[2] + params[3]

    for ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            xb, yb = A[idx], ytr[idx]
            nb = len(idx)
            h, mask, z = forward(xb, True)
            if loss == "la":
                z = z + tau * logprior
            p = P.softmax(z)
            ar = np.arange(nb)
            pt = np.clip(p[ar, yb], 1e-7, 1.0)
            g = p.copy()
            g[ar, yb] -= 1.0
            if loss == "focal":
                c = (1 - pt) ** gamma - gamma * (1 - pt) ** (gamma - 1) * pt * np.log(pt)
                g *= c[:, None]
            if loss == "wce":
                g *= cw[yb][:, None]
            g = (g / nb).astype(np.float32)
            gW2 = h.T @ g + wd * params[2]
            gb2 = g.sum(0)
            gh = g @ params[2].T
            if mask is not None:
                gh = gh * mask
            gh[h <= 0] = 0
            gW1 = xb.T @ gh + wd * params[0]
            gb1 = gh.sum(0)
            step += 1
            for i, gr in enumerate((gW1, gb1, gW2, gb2)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                params[i] -= lr * (m[i] / (1 - 0.9 ** step)) / (np.sqrt(v[i] / (1 - 0.999 ** step)) + 1e-8)
        if len(yva):
            sc = P.macro_f1(yva, forward(V, False)[2].argmax(1), K)
            if sc > best:
                best, bestp, bad = sc, [q.copy() for q in params], 0
            else:
                bad += 1
                if bad >= patience:
                    break
    if best >= 0:
        params[:] = bestp
    return [p.copy() for p in params], mu.astype(np.float32), sd.astype(np.float32), best, ep + 1


def idx_of(path):
    mm = re.search(r"_(\d+)\.[A-Za-z0-9]+$", os.path.basename(path.replace("\\", "/")))
    return int(mm.group(1)) if mm else None


def val_keys_from_splits(root, col="fold_M0003"):
    """splits_v2.csv: (파일 번호, 감정) 문장 키 중 fold_M0003 열에서 va 인 것."""
    keys, key_of = set(), {}
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            k = (idx_of(r["audio_path"]), r["emotion"])
            key_of[i] = k
            if r.get(col) == "va":
                keys.add(k)
    return keys, key_of


def forward_np(X, mu, sd, W1, b1, W2, b2):
    h = np.maximum(((X - mu) / sd) @ W1 + b1, 0)
    return P.softmax(h @ W2 + b2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="deploy_model.npz")
    a = ap.parse_args()

    t0 = time.time()
    ids6000 = read_ids(os.path.join(a.root, "feat_more_cap6000.csv"))
    Xo, rid_o, _ = B.load_data(a.root)
    Xm, rid_m, bad_m = load_parts([os.path.join(a.root, "feats", XLSR + "_x2")], keep_ids=ids6000)
    X = np.concatenate([Xo, Xm])
    rid = np.concatenate([rid_o, rid_m])
    del Xo, Xm
    _, first = np.unique(rid, return_index=True)
    first = np.sort(first)
    X, rid = X[first], rid[first]
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    spk, nat = I.read_meta(a.root, rid)
    natv = np.array([nat[n] for n in names])
    speakers = sorted(set(spk))
    vkeys, key_of = val_keys_from_splits(a.root)
    is_val = np.array([key_of[int(r)] in vkeys for r in rid])
    print("행 %d개, 화자 %d명, 클래스 %d개 | 검증 문장 키 %d개 -> 검증 행 %d개, 학습 행 %d개 | 로드 %.1f분" % (
        len(rid), len(speakers), K, len(vkeys), int(is_val.sum()), int((~is_val).sum()), (time.time() - t0) / 60))
    print("  화자별 학습 행:", {s: int(((spk == s) & ~is_val).sum()) for s in speakers})
    print("  클래스별 학습 행:", {names[c]: int(((y == c) & ~is_val).sum()) for c in range(K)})
    print("  클래스별 검증 행:", {names[c]: int(((y == c) & is_val).sum()) for c in range(K)})
    if a.check:
        print("\n점검 끝 (학습 안 함). 이상 없으면: py train_deploy.py")
        return

    # 화자별 자연 분포 가중 평균 (학습용 정규화): 평가와 같은 방식
    mu_spk = {}
    for s in speakers:
        rr = np.where(spk == s)[0]
        cc = np.bincount(y[rr], minlength=K).astype(float)
        w = natv[y[rr]] / np.maximum(cc[y[rr]], 1)
        mu_spk[s] = (X[rr] * (w / w.sum())[:, None]).sum(0)
    Xnat = X - np.stack([mu_spk[s] for s in speakers])[np.array([speakers.index(s) for s in spk])]
    tr, va = ~is_val, is_val

    out = {}
    report = []
    for tag, Xa in (("nat", Xnat), ("base", X)):
        members, probs_val = [], []
        for loss in LOSSES:
            for sd_ in range(a.seeds):
                tm = time.time()
                prm, mu, sd, best, ep = fit_mlp_params(Xa[tr], y[tr], Xa[va], y[va], K, loss, seed=sd_)
                members.append(prm)
                probs_val.append(forward_np(Xa[va], mu, sd, *prm))
                print("  %-4s %-5s 시드 %d | 검증 Macro F1 %.4f (epoch %d) | %.1f분 | 경과 %.1f분" % (
                    tag, loss, sd_, best, ep, (time.time() - tm) / 60, (time.time() - t0) / 60))
        pv = np.mean(probs_val, 0)
        T = E.fit_temp(np.log(np.clip(pv, 1e-9, 1)), y[va])
        f1 = P.macro_f1(y[va], pv.argmax(1), K)
        e, nll = E.ece_nll(P.softmax(np.log(np.clip(pv, 1e-9, 1)) / T), y[va])
        line = "%s 앙상블: 검증 Macro F1 %.4f, 온도 T %.2f, 보정 후 ECE %.3f NLL %.3f (검증 %d개)" % (tag, f1, T, e, nll, int(va.sum()))
        print(line)
        report.append(line)
        out[tag + "_W1"] = np.stack([m_[0] for m_ in members])
        out[tag + "_b1"] = np.stack([m_[1] for m_ in members])
        out[tag + "_W2"] = np.stack([m_[2] for m_ in members])
        out[tag + "_b2"] = np.stack([m_[3] for m_ in members])
        out[tag + "_mu"] = mu
        out[tag + "_sd"] = sd
        out[tag + "_T"] = np.float32(T)
    cfg = dict(
        layers=[9, 10, 11, 12, 13, 14, 15], crop_sec=3.0, min_sec=1.0, win_sec=3.0, min_rest=1.0, max_win=3,
        min_user_utts=10, n_members=len(LOSSES) * a.seeds, losses=LOSSES, seeds=a.seeds,
        tiers=dict(assertive=0.6, hedged=0.4),
        trained=time.strftime("%Y-%m-%d %H:%M:%S"), train_rows=int(tr.sum()), val_rows=int(va.sum()),
        note="학습 데이터: 기존 + cap6000 신규, 화자 8명 전부. 검증은 fold_M0003 va 문장 키.")
    np.savez(os.path.join(a.root, a.out), classes=np.array(names), class_prior=natv.astype(np.float32),
             config=np.array(json.dumps(cfg, ensure_ascii=False)), **out)
    with open(os.path.join(a.root, "deploy_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n" + json.dumps(cfg, ensure_ascii=False, indent=2))
    print("\n저장: %s, deploy_report.txt (%.1f분)" % (a.out, (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
