"""
train_deploy_aug.py - 변형(마이크 환경 합성) 행을 학습에 함께 넣은 배포 후보 모델 (현재 deploy_model.npz 는 건드리지 않음)
train_deploy.py 와 같은 설정/분할/손실/앙상블/온도 보정이고, 달라지는 점만:
  - 학습 행에 feats\\<모델>_aug (필요하면 _aug2 도) 의 변형 행을 추가. 변형 행이 속한 원래 행이 검증 문장이면 변형 행도 검증에 넣는다.
  - nat 입력: 변형 행은 '변형 행끼리의 화자 평균'을 뺀다 (서비스에서 사용자 평균도 마이크 녹음에서 나오므로).
  - 온도 T 는 원래+변형 검증 행으로 맞춘다 (마이크 입력의 확신도를 반영). 원래 검증만의 F1 도 같이 출력.
출력: deploy_model_aug.npz, deploy_report_aug.txt
쓰는 법: py train_deploy_aug.py --check   /   py train_deploy_aug.py   /   py train_deploy_aug.py --copies 2
"""
import argparse, glob, json, os, time
import numpy as np
import probe_big as B
import probe_loso as P
import probe_improve as I
import probe_ens as E
from final_eval import load_parts, read_ids
import train_deploy as D


def load_aug(root, tags, idx_of):
    feats, idx, cp = [], [], []
    for ci, tag in enumerate(tags):
        for p in sorted(glob.glob(os.path.join(root, "feats", B.XLSR + tag, "part_*.npz"))):
            z = np.load(p)
            lay = [int(v) for v in z["layers"]]
            want = [lay.index(l) for l in range(B.L_LO, B.L_HI + 1)]
            ok = np.array([str(v) != "FAILED" and int(r) in idx_of for v, r in zip(z["recipe"], z["row_id"])])
            if not ok.any():
                continue
            feats.append(z["feats"][:, want, :][ok].astype(np.float32).mean(axis=1))
            idx += [idx_of[int(r)] for r in z["row_id"][ok]]
            cp += [ci] * int(ok.sum())
    if not feats:
        raise SystemExit("변형 특징이 없습니다: " + ", ".join(tags))
    return np.concatenate(feats), np.array(idx), np.array(cp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--copies", type=int, default=1)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="deploy_model_aug.npz")
    a = ap.parse_args()
    t0 = time.time()
    ids6000 = read_ids(os.path.join(a.root, "feat_more_cap6000.csv"))
    Xo, rid_o, _ = B.load_data(a.root)
    Xm, rid_m, _ = load_parts([os.path.join(a.root, "feats", D.XLSR + "_x2")], keep_ids=ids6000)
    X = np.concatenate([Xo, Xm]); rid = np.concatenate([rid_o, rid_m]); del Xo, Xm
    _, first = np.unique(rid, return_index=True); first = np.sort(first)
    X, rid = X[first], rid[first]
    y, names = B.load_labels(a.root, rid); K = len(names)
    spk, nat = I.read_meta(a.root, rid)
    natv = np.array([nat[n] for n in names]); speakers = sorted(set(spk))
    vkeys, key_of = D.val_keys_from_splits(a.root)
    is_val = np.array([key_of[int(r)] in vkeys for r in rid])
    idx_of = {int(r): i for i, r in enumerate(rid)}
    tags = ["_aug", "_aug2"][:a.copies]
    Xa, aidx, cp = load_aug(a.root, tags, idx_of)
    ya, spka, va_a = y[aidx], spk[aidx], is_val[aidx]
    print("원래 %d행(학습 %d, 검증 %d) | 변형 %d행(학습 %d, 검증 %d), 복사본 %d개 | 로드 %.1f분" % (
        len(rid), int((~is_val).sum()), int(is_val.sum()), len(aidx), int((~va_a).sum()), int(va_a.sum()), a.copies, (time.time() - t0) / 60))
    if a.check:
        print("점검 끝 (학습 안 함)"); return

    def spk_mean(Xs, ys, ss):
        out = {}
        for s in speakers:
            rr = np.where(ss == s)[0]
            cc = np.bincount(ys[rr], minlength=K).astype(float)
            w = natv[ys[rr]] / np.maximum(cc[ys[rr]], 1)
            out[s] = (Xs[rr] * (w / w.sum())[:, None]).sum(0)
        return out
    mo, ma = spk_mean(X, y, spk), spk_mean(Xa, ya, spka)
    Xnat = X - np.stack([mo[s] for s in spk])
    XaNat = Xa - np.stack([ma[s] for s in spka])
    tr_o, va_o = ~is_val, is_val
    tr_a, va_ar = ~va_a, va_a
    out, report = {}, []
    for tag, (Xo_, Xa_) in (("nat", (Xnat, XaNat)), ("base", (X, Xa))):
        Xt = np.concatenate([Xo_[tr_o], Xa_[tr_a]]); yt = np.concatenate([y[tr_o], ya[tr_a]])
        Xv = np.concatenate([Xo_[va_o], Xa_[va_ar]]); yv = np.concatenate([y[va_o], ya[va_ar]])
        nvo = int(va_o.sum())
        members, pvs = [], []
        for loss in D.LOSSES:
            for sd_ in range(a.seeds):
                tm = time.time()
                prm, mu, sd, best, ep = D.fit_mlp_params(Xt, yt, Xv, yv, K, loss, seed=sd_)
                members.append(prm); pvs.append(D.forward_np(Xv, mu, sd, *prm))
                print("  %-4s %-5s 시드 %d | 검증 Macro F1 %.4f (epoch %d) | %.1f분 | 경과 %.1f분" % (
                    tag, loss, sd_, best, ep, (time.time() - tm) / 60, (time.time() - t0) / 60))
        pv = np.mean(pvs, 0)
        T = E.fit_temp(np.log(np.clip(pv, 1e-9, 1)), yv)
        e, nll = E.ece_nll(P.softmax(np.log(np.clip(pv, 1e-9, 1)) / T), yv)
        f_all = P.macro_f1(yv, pv.argmax(1), K); f_o = P.macro_f1(yv[:nvo], pv[:nvo].argmax(1), K); f_a = P.macro_f1(yv[nvo:], pv[nvo:].argmax(1), K)
        line = "%s 앙상블: 검증 Macro F1 전체 %.4f / 원래 %.4f / 변형 %.4f, 온도 T %.2f, ECE %.3f NLL %.3f (검증 %d개)" % (tag, f_all, f_o, f_a, T, e, nll, len(yv))
        print(line); report.append(line)
        for k, i in (("W1", 0), ("b1", 1), ("W2", 2), ("b2", 3)):
            out[tag + "_" + k] = np.stack([m_[i] for m_ in members])
        out[tag + "_mu"], out[tag + "_sd"], out[tag + "_T"] = mu, sd, np.float32(T)
    cfg = dict(layers=[9, 10, 11, 12, 13, 14, 15], crop_sec=3.0, min_sec=1.0, win_sec=3.0, min_rest=1.0, max_win=3,
               min_user_utts=30, n_members=len(D.LOSSES) * a.seeds, losses=D.LOSSES, seeds=a.seeds,
               tiers=dict(assertive=0.6, hedged=0.4), trained=time.strftime("%Y-%m-%d %H:%M:%S"),
               train_rows=int(tr_o.sum() + tr_a.sum()), val_rows=int(va_o.sum() + va_ar.sum()), aug_copies=a.copies,
               note="원래 + 마이크 변형 행 학습 후보. 실제 마이크 시험으로 확인 전에는 배포 모델로 쓰지 않음.")
    np.savez(os.path.join(a.root, a.out), classes=np.array(names), class_prior=natv.astype(np.float32),
             config=np.array(json.dumps(cfg, ensure_ascii=False)), **out)
    with open(os.path.join(a.root, "deploy_report_aug.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(report) + "\n" + json.dumps(cfg, ensure_ascii=False, indent=2))
    print("\n저장: %s (%.1f분)" % (a.out, (time.time() - t0) / 60))


if __name__ == "__main__":
    main()
