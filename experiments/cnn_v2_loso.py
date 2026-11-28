"""
cnn_v2_loso.py - 기존 SE-CNN 을 새 평가 방식(v2: 화자 순환 + 문장 분리)으로 다시 학습해 XLSR 방식과 같은 시험 파일로 비교

기존 CNN 에서 '그대로' 가져온 것 (train_v2_experiment.py / audio_dataset.py / config.py / models_v2.py 기준)
  모델 SEEmotionCNN(dropout 0.3), 16 kHz 모노, 앞 3초 자르기 + 0 으로 채우기, 로그멜(128 멜, n_fft 1024, hop 512, 0~8000 Hz),
  샘플별 표준화, 학습 때만 증강(시간 이동 +-1600샘플 50%, 가우시안 잡음 0.005 30%),
  Adam 1e-3, 배치 32, 최대 40 epoch, 검증 Macro F1 기준 best 저장 + 조기 종료(7), 클래스 가중 CrossEntropy
바뀐 것
  데이터 분할: splits_v2.csv 의 fold (학습 tr*, 검증 va, 시험 te). XLSR 쪽 probe_big/probe_ens 와 같은 파일 26,208개 사용.
  클래스 가중치: 기존 공식(가장 많은 클래스 수 / 그 클래스 수, NEUTRAL=1)을 이 fold 의 학습 분포에 다시 적용
  (기존 class_weights.json 은 옛 학습 분포용이라 쓰지 않음)
  전처리 속도: 오디오를 한 번만 읽어 3초(16 kHz, int16)로 저장해 두고(cnn_cache\\) 매 epoch 재사용. 증강/멜 계산은 그대로 매번 수행.
  (int16 저장은 약 3e-5 단위의 양자화라 영향 없음. 기존 코드와 달리 앞 3.1초만 읽어 리샘플하므로 3초 끝부분의 필터 가장자리가 극히 조금 다를 수 있음)
FINAL 화자(M0003, M0004)는 거부한다.

쓰는 법 (cmd; probe_big.py, probe_loso.py, models_v2.py 와 같은 폴더)
  py cnn_v2_loso.py --cache-only                        (오디오 3초 캐시만 만들기; 이어하기 가능)
  py cnn_v2_loso.py --folds F0001 --max-epochs 2        (스모크: 에폭 시간 측정)
  py cnn_v2_loso.py --folds F0001 M0001 --with-xlsr     (본 실행: CNN + 같은 fold 의 XLSR 단일/앙상블 비교)

만드는 파일: cnn_cache\\*, cnn_v2_<fold>.npz (fold 마다 확률/정답), cnn_v2_<fold>.pt, cnn_v2_report.txt
fold 단위로 이어하기: 이미 끝난 fold 의 npz 가 있으면 건너뛴다.
"""
import argparse
import copy
import csv
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import probe_big as B
import probe_loso as P

SR = 16000
MAXS = 48000            # 3.0 s
N_MELS, N_FFT, HOP, FMIN, FMAX = 128, 1024, 512, 0, 8000


def read_paths(root, wanted):
    out = {}
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            if i in wanted:
                out[i] = r["audio_path"]
    return out


def build_cache(root, rid, threads):
    import soundfile as sf
    import torch
    import torchaudio.transforms as T

    torch.set_num_threads(1)
    d = os.path.join(root, "cnn_cache")
    os.makedirs(d, exist_ok=True)
    fp, rp, dp = (os.path.join(d, n) for n in ("wav16k_3s_int16.npy", "rid.npy", "done.npy"))
    n = len(rid)
    if os.path.exists(rp):
        if not np.array_equal(np.load(rp), rid):
            raise SystemExit("cnn_cache 의 행 목록이 지금 데이터와 다릅니다. cnn_cache 폴더를 지우고 다시 만드세요.")
        cache = np.lib.format.open_memmap(fp, mode="r+")
        done = np.load(dp)
    else:
        cache = np.lib.format.open_memmap(fp, mode="w+", dtype=np.int16, shape=(n, MAXS))
        np.save(rp, rid)
        done = np.zeros(n, bool)
        np.save(dp, done)
    todo = np.where(~done)[0]
    if len(todo) == 0:
        print("캐시 이미 완성: %d개" % n)
        return cache
    paths = read_paths(root, set(int(r) for r in rid))
    resamplers, lock = {}, threading.Lock()

    def load_one(j):
        path = paths[int(rid[j])]
        info = sf.info(path)
        s0 = info.samplerate
        x, _ = sf.read(path, frames=min(info.frames, int(3.1 * s0)), dtype="float32", always_2d=True)
        wav = torch.from_numpy(x.mean(axis=1))[None]
        if s0 != SR:
            with lock:
                if s0 not in resamplers:
                    resamplers[s0] = T.Resample(orig_freq=s0, new_freq=SR)
            wav = resamplers[s0](wav)
        wav = wav[0, :MAXS].numpy()
        out = np.zeros(MAXS, np.int16)
        out[: len(wav)] = np.clip(wav * 32767.0, -32768, 32767).astype(np.int16)
        return j, out

    print("오디오 캐시 만들기: %d개 (남은 %d개), 스레드 %d" % (n, len(todo), threads))
    t0 = time.time()
    bad = 0
    with ThreadPoolExecutor(threads) as ex:
        for k0 in range(0, len(todo), 2000):
            chunk = todo[k0:k0 + 2000]
            for j, out in ex.map(lambda q: _safe(load_one, q), chunk):
                if out is None:
                    bad += 1
                    cache[j] = 0
                else:
                    cache[j] = out
                done[j] = True
            cache.flush()
            np.save(dp, done)
            el = time.time() - t0
            fin = min(k0 + 2000, len(todo))
            print("  %d/%d | 경과 %.1f분 | 남은 시간 약 %.1f분 | 실패 %d" % (
                fin, len(todo), el / 60, el / fin * (len(todo) - fin) / 60, bad))
    return cache


def _safe(fn, j):
    try:
        return fn(j)
    except Exception as e:  # noqa
        print("  실패:", j, type(e).__name__, str(e)[:100])
        return j, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--folds", nargs="*", default=["F0001", "M0001"])
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=5, help="캐시 만들 때 스레드 수")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--with-xlsr", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    for f in a.folds:
        if f not in P.DEV:
            raise SystemExit("DEV fold 만 허용됩니다 (FINAL 은 보지 않음): " + f)

    t0 = time.time()
    X, rid, is_old = B.load_data(a.root)
    y, names = B.load_labels(a.root, rid)
    K = len(names)
    cache = build_cache(a.root, rid, a.threads)
    if a.cache_only:
        print("캐시 완료 (%.1f분)" % ((time.time() - t0) / 60))
        return

    import torch
    import torch.nn as nn
    import torch.optim as optim
    import torchaudio.transforms as T
    from models_v2 import SEEmotionCNN, count_parameters

    torch.set_num_threads(max(1, os.cpu_count() or 4))
    mel_tf = T.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, f_min=FMIN, f_max=FMAX)
    to_db = T.AmplitudeToDB()
    fold_names, roles = P.load_roles(a.root, set(int(r) for r in rid))
    R = [roles[int(r)] for r in rid]
    print("데이터 %d개, 클래스 %d | 준비 %.1f분" % (len(y), K, (time.time() - t0) / 60))

    def make_batch(idx, augment, rng):
        order = np.argsort(idx)
        w = torch.from_numpy(cache[idx[order]].astype(np.float32) / 32767.0)
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        w = w[inv]                                      # 원래 순서로 복원
        if augment:
            for i in range(w.shape[0]):
                if rng.random_sample() < 0.5:
                    w[i] = torch.roll(w[i], int(rng.randint(-1600, 1600)))
                if rng.random_sample() < 0.3:
                    w[i] = w[i] + torch.from_numpy(rng.randn(MAXS).astype(np.float32)) * 0.005
        with torch.no_grad():
            m = to_db(mel_tf(w))                        # (B, 128, 94)
            mean = m.mean(dim=(1, 2), keepdim=True)
            std = m.std(dim=(1, 2), keepdim=True)
            m = (m - mean) / (std + 1e-9)
        return m.unsqueeze(1)

    def predict(model, idxs):
        model.eval()
        outs = []
        with torch.no_grad():
            for s in range(0, len(idxs), 64):
                outs.append(torch.softmax(model(make_batch(idxs[s:s + 64], False, None)), dim=1).numpy())
        return np.concatenate(outs) if outs else np.zeros((0, K), np.float32)

    lines = ["=== SE-CNN 를 v2 평가로 재학습 (DEV fold %s, FINAL 안 봄) ===" % " ".join(a.folds)]
    summary = []
    for S in a.folds:
        outp = os.path.join(a.root, "cnn_v2_%s.npz" % S)
        k = fold_names.index(S)
        role = np.array([r[k] for r in R])
        tri = np.where(np.array([s.startswith("tr") for s in role]))[0]
        vai, tei = np.where(role == "va")[0], np.where(role == "te")[0]
        if os.path.exists(outp):
            z = np.load(outp)
            pc = z["probs"]
            print("[%s] 이미 끝남 -> 결과 불러옴" % S)
            best_val, ep_used, ep_time = float(z["best_val"]), int(z["epochs"]), float(z["epoch_time"])
        else:
            torch.manual_seed(a.seed)
            rng = np.random.RandomState(a.seed)
            cnt = np.bincount(y[tri], minlength=K).astype(np.float64)
            cw = torch.tensor(np.where(cnt > 0, cnt.max() / np.maximum(cnt, 1), 0.0), dtype=torch.float32)
            model = SEEmotionCNN(num_classes=K, dropout=0.3)
            crit = nn.CrossEntropyLoss(weight=cw)
            opt = optim.Adam(model.parameters(), lr=a.lr)
            print("\n[%s] 학습 %d / 검증 %d / 시험 %d | 파라미터 %s | 클래스 가중치 %s" % (
                S, len(tri), len(vai), len(tei), format(count_parameters(model), ","),
                " ".join("%s %.1f" % (n[:4], w) for n, w in zip(names, cw.tolist()))))
            best, best_state, bad, ep_times = -1.0, None, 0, []
            for ep in range(1, a.max_epochs + 1):
                te0 = time.time()
                model.train()
                perm = rng.permutation(tri)
                tl = 0.0
                for s in range(0, len(perm), a.bs):
                    idx = perm[s:s + a.bs]
                    xb = make_batch(idx, True, rng)
                    yb = torch.from_numpy(y[idx]).long()
                    opt.zero_grad()
                    loss = crit(model(xb), yb)
                    loss.backward()
                    opt.step()
                    tl += loss.item() * len(idx)
                    if ep == 1 and s // a.bs == 19:
                        sp = (time.time() - te0) / 20
                        print("  (20배치 측정: 배치당 %.2f초 -> 1 epoch 약 %.1f분 (추정))" % (
                            sp, sp * len(perm) / a.bs / 60))
                pv = predict(model, vai)
                vf1 = P.macro_f1(y[vai], pv.argmax(1), K)
                ep_times.append(time.time() - te0)
                msg = "  [epoch %02d] train_loss %.4f | val_macro_f1 %.4f | %.1f분" % (
                    ep, tl / len(perm), vf1, ep_times[-1] / 60)
                if vf1 > best:
                    best, best_state, bad = vf1, copy.deepcopy(model.state_dict()), 0
                    msg += " | best 갱신"
                else:
                    bad += 1
                    msg += " | 개선 없음 %d/%d" % (bad, a.patience)
                print(msg)
                if ep == 2:
                    print("  >>> epoch 평균 %.1f분 -> 최대 %d epoch 기준 약 %.1f시간 (조기 종료로 짧아질 수 있음)" % (
                        np.mean(ep_times) / 60, a.max_epochs, np.mean(ep_times) * a.max_epochs / 3600))
                if bad >= a.patience:
                    print("  조기 종료")
                    break
            model.load_state_dict(best_state)
            torch.save(best_state, os.path.join(a.root, "cnn_v2_%s.pt" % S))
            pc = predict(model, tei)
            best_val, ep_used, ep_time = best, ep, float(np.mean(ep_times))
            np.savez(outp, probs=pc, y=y[tei], rid=rid[tei], best_val=best, epochs=ep, epoch_time=ep_time)
        yt = y[tei]
        teA = is_old[tei]
        f1B = P.macro_f1(yt, pc.argmax(1), K)
        f1A = P.macro_f1(yt[teA], pc[teA].argmax(1), K)
        row = dict(S=S, n=len(tei), cnn_B=f1B, cnn_A=f1A, acc=float((pc.argmax(1) == yt).mean()),
                   val=best_val, ep=ep_used, pcf=[f for f, _ in P.per_class_f1(yt, pc.argmax(1), K)])
        if a.with_xlsr:
            trm = np.array([s.startswith("tr") for s in role])
            vam, tem = role == "va", role == "te"
            ps = []
            for loss in ["wce", "ce", "focal", "la"]:
                (z,), _, _ = B.fit_mlp(X[trm], y[trm], X[vam], y[vam], [X[tem]], K, loss, seed=0)
                ps.append(P.softmax(z))
            row["x_single"] = P.macro_f1(yt, ps[0].argmax(1), K)
            row["x_ens"] = P.macro_f1(yt, np.mean(ps, 0).argmax(1), K)
            row["x_pcf"] = [f for f, _ in P.per_class_f1(yt, np.mean(ps, 0).argmax(1), K)]
        summary.append(row)
        print("[%s] CNN 시험B Macro F1 %.4f (시험A %.4f, 정확도 %.3f)%s" % (
            S, f1B, f1A, row["acc"],
            " | XLSR 단일 %.4f / 앙상블 %.4f" % (row["x_single"], row["x_ens"]) if a.with_xlsr else ""))

    lines.append("\n[1] fold 별 시험 Macro F1 (시험B = 이 화자의 모든 시험 파일; 두 방식이 같은 파일로 평가됨)")
    hdr = "  %-7s %6s | %-9s %-9s %-7s %-7s %-6s" % ("fold", "n", "CNN(B)", "CNN(A)", "정확도", "검증F1", "epoch")
    if a.with_xlsr:
        hdr += " | %-10s %-10s" % ("XLSR단일", "XLSR앙상블")
    lines.append(hdr)
    for r in summary:
        s = "  %-7s %6d | %-9.4f %-9.4f %-7.3f %-7.4f %-6d" % (r["S"], r["n"], r["cnn_B"], r["cnn_A"], r["acc"], r["val"], r["ep"])
        if a.with_xlsr:
            s += " | %-10.4f %-10.4f" % (r["x_single"], r["x_ens"])
        lines.append(s)
    if len(summary) > 1:
        s = "  %-7s %6s | %-9.4f %-9.4f" % ("평균", "", np.mean([r["cnn_B"] for r in summary]), np.mean([r["cnn_A"] for r in summary]))
        if a.with_xlsr:
            s += " " * 28 + "| %-10.4f %-10.4f" % (np.mean([r["x_single"] for r in summary]), np.mean([r["x_ens"] for r in summary]))
        lines.append(s)
    lines.append("\n[2] 클래스별 F1 (선택한 fold 합산 아님: fold 평균)")
    lines.append("  %-9s %8s" % ("", "CNN") + ("  %8s" % "XLSR앙상블" if a.with_xlsr else ""))
    for c, n in enumerate(names):
        s = "  %-9s %8.3f" % (n, np.mean([r["pcf"][c] for r in summary]))
        if a.with_xlsr:
            s += "  %8.3f" % np.mean([r["x_pcf"][c] for r in summary])
        lines.append(s)
    lines.append("\n주의: 기존 CNN 점수(시험 0.4018 / 검증 0.3324)는 '새 화자, 같은 문장' 조건이라 위 숫자와 직접 비교하면 안 된다.")
    lines.append("      이 표의 CNN 은 같은 모델/전처리/증강/학습 설정을 v2 분할(화자 + 문장 분리)과 같은 학습 파일로 다시 학습한 값이다.")
    lines.append("      fold 가 적고(%d개) 시드 1개라 차이가 0.02 이내면 '비슷함'으로 본다." % len(summary))
    for ln in lines:
        print(ln)
    with open(os.path.join(a.root, "cnn_v2_report.txt"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("\n저장: cnn_v2_report.txt (%.1f분)" % ((time.time() - t0) / 60))


if __name__ == "__main__":
    main()
