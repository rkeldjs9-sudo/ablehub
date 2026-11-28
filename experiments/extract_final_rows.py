"""
extract_final_rows.py - FINAL 화자(M0003, M0004)의 시험 파일 특징 추출 (학습 없음, 점수 계산 없음, 이어하기 가능)

왜 필요한가
  최종 평가(final_eval.py)는 두 FINAL 화자의 '시험 역할(te)' 파일 전부(자연 분포, 약 5,963개)로 한다.
  그런데 지금까지 앞 3초 특징이 있는 FINAL 시험 파일은 일부(약 1,299개 + 일부)뿐이고, 3초 뒤쪽 창 특징은 DEV 화자만 있다.

무엇을 하나
  1단계: 앞 3초 특징이 아직 없는 FINAL 시험 파일의 특징을 뽑는다 -> feats\\WAV2VEC2_XLSR_300M_xf  (extract_more.py 와 같은 형식)
  2단계: 길이 4초 이상인 FINAL 시험 파일 '전부'(이미 앞 3초가 있는 것 포함)의 3~6, 6~9, 9~12초 창 특징을 뽑는다
         -> feats\\WAV2VEC2_XLSR_300M_wf2  (extract_windows.py 와 같은 형식, 창 규칙도 같음)
  기존 폴더는 수정하지 않는다. 예전 extract_windows.py --final 을 돌렸더라도 그 결과(_wf)는 쓰지 않는다.
  이 스크립트는 점수를 계산하지 않는다 (FINAL 점수는 final_eval.py 에서 딱 한 번).

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서)
  py extract_final_rows.py --dry          (개수/시간 추정만, 계산 없음, 파일 안 만듦)
  py extract_final_rows.py --limit 20     (스모크: 1단계 20개 + 2단계 20개 -> _xf_smoke / _wf2_smoke, 점수 없음)
  py extract_final_rows.py                (본 실행, 중간에 꺼져도 같은 명령으로 이어하기)

안전장치
  - 이미 있는 part 는 안의 row_id 가 목록과 같을 때만 건너뛴다 (다르면 중단: extract_more.py 에서 겪은 part 번호 충돌 방지).
  - 파일 읽기/계산이 실패한 파일은 crop_dur=-1 로 기록하고 요약에 개수를 보여준다 (final_eval.py 가 이런 행을 빼고 개수를 보고한다).
"""
import argparse
import csv
import glob
import os
import time
from collections import Counter

import numpy as np

MODEL = "WAV2VEC2_XLSR_300M"
FINAL = ["M0003", "M0004"]
CROP_SEC = 3.0
MIN_SEC = 1.0
WIN = 3.0
MIN_REST = 1.0
MAX_WIN = 3
SEC_EST = 1.1          # 앞 3초 특징 추출 실측: 파일당 1.10초 (extract_more.py 로그). 창도 같은 속도로 가정(미측정)


def windows_of(dur):
    out, s, k = [], WIN, 1
    while k <= MAX_WIN and dur - s >= MIN_REST:
        out.append((k, s, min(WIN, dur - s)))
        s += WIN
        k += 1
    return out


def read_final_rows(root):
    """splits_v2.csv 에서 FINAL 화자의 시험 역할(te) 행: (row_id, audio_path, emotion, speaker)."""
    out = []
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            for S in FINAL:
                if r.get("fold_" + S) == "te":
                    out.append((i, r["audio_path"], r["emotion"], r["speaker_id"]))
                    break
    return out


def read_existing(root):
    """앞 3초 특징이 이미 있는 row_id: feat_subset.csv + feats/<모델>_x* (smoke 제외; 이 스크립트의 _xf 포함)."""
    p = os.path.join(root, "feat_subset.csv")
    if not os.path.exists(p):
        raise SystemExit("feat_subset.csv 가 없습니다.")
    with open(p, newline="", encoding="utf-8-sig") as fh:
        ids = {int(r["row_id"]) for r in csv.DictReader(fh)}
    n = 0
    for d in sorted(glob.glob(os.path.join(root, "feats", MODEL + "_x*"))):
        if "smoke" in os.path.basename(d):
            continue
        for f in sorted(glob.glob(os.path.join(d, "part_*.npz"))):
            ids.update(int(v) for v in np.load(f)["row_id"])
            n += 1
    return ids, n


def write_list(path, items, header):
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--part1", type=int, default=250, help="1단계 part 하나당 파일 수")
    ap.add_argument("--part2", type=int, default=100, help="2단계 part 하나당 파일 수")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--layers", nargs="+", type=int, default=[9, 10, 11, 12, 13, 14, 15])
    a = ap.parse_args()

    import soundfile as sf

    te = read_final_rows(a.root)
    existing, nparts = read_existing(a.root)
    by_spk = Counter(s for _, _, _, s in te)
    by_emo = Counter(e for _, _, e, _ in te)
    print("*** FINAL 화자 %s 의 시험 파일: 개수/길이만 다루고 점수는 계산하지 않음 ***" % " ".join(FINAL))
    print("FINAL 시험(te) 파일 %d개: 화자별 %s" % (len(te), dict(sorted(by_spk.items()))))
    print("  클래스별(자연 분포): %s" % dict(sorted(by_emo.items())))
    have = [x for x in te if x[0] in existing]
    print("앞 3초 특징이 이미 있는 FINAL 시험 파일 %d개 (특징 있는 전체 %d개, npz %d개 part 확인)" % (len(have), len(existing), nparts))

    # ---- 1단계 목록
    l1 = os.path.join(a.root, "final_first_list.csv")
    if os.path.exists(l1):
        with open(l1, newline="", encoding="utf-8-sig") as fh:
            items1 = [(int(r["row_id"]), r["audio_path"], r["emotion"], r["speaker_id"]) for r in csv.DictReader(fh)]
        print("1단계 기존 목록 사용:", l1)
    else:
        items1 = [x for x in te if x[0] not in existing]
        if not a.dry:
            write_list(l1, items1, ["row_id", "audio_path", "emotion", "speaker_id"])
            print("1단계 목록 저장:", l1)
    print("1단계: 앞 3초 특징을 새로 뽑을 FINAL 시험 파일 %d개 (클래스별 %s)" % (
        len(items1), dict(sorted(Counter(e for _, _, e, _ in items1).items()))))

    # ---- 2단계 목록 (길이 확인)
    l2 = os.path.join(a.root, "final_windows_list.csv")
    if os.path.exists(l2):
        with open(l2, newline="", encoding="utf-8-sig") as fh:
            items2 = [(int(r["row_id"]), r["audio_path"], r["emotion"], r["speaker_id"], float(r["dur"]))
                      for r in csv.DictReader(fh)]
        print("2단계 기존 목록 사용:", l2)
    else:
        print("FINAL 시험 파일 %d개 길이 확인 중..." % len(te))
        items2, bad_len = [], 0
        for rid, path, emo, spk in te:
            try:
                inf = sf.info(path)
                dur = inf.frames / float(inf.samplerate)
            except Exception as e:  # noqa
                bad_len += 1
                print("  길이 확인 실패:", path, type(e).__name__)
                continue
            if windows_of(dur):
                items2.append((rid, path, emo, spk, dur))
        if bad_len:
            print("경고: 길이를 못 읽은 파일 %d개" % bad_len)
        if not a.dry:
            write_list(l2, items2, ["row_id", "audio_path", "emotion", "speaker_id", "dur"])
            print("2단계 목록 저장:", l2)
    nwin = sum(len(windows_of(d)) for *_, d in items2)
    print("2단계: 길이 4초 이상 FINAL 시험 파일 %d개, 추가 창 %d개 (창 개수별: %s)" % (
        len(items2), nwin, dict(sorted(Counter(len(windows_of(d)) for *_, d in items2).items()))))
    tot = len(items1) * SEC_EST + nwin * SEC_EST
    print("시간 추정(미측정; 앞 3초 실측 파일당 %.1f초를 창에도 적용): 1단계 %d개 + 2단계 %d창 = %.1f시간" % (
        SEC_EST, len(items1), nwin, tot / 3600))
    if a.dry:
        return

    import torch
    import torch.nn.functional as F
    import torchaudio
    import torchaudio.transforms as T
    import librosa

    torch.set_num_threads(a.threads or max(1, (os.cpu_count() or 4) - 1))
    bundle = getattr(torchaudio.pipelines, MODEL)
    model = bundle.get_model().eval()
    sr = bundle.sample_rate
    norm = bool(getattr(bundle, "_normalize_waveform", False))
    layers = sorted(set(a.layers))
    nl = max(layers)
    print("%s | 스레드 %d | 저장 층 %s | 계산 층수 %d | 입력 %d Hz | 파형 정규화 %s" % (
        MODEL, torch.get_num_threads(), layers, nl, sr, norm))

    def feats_of(wav):
        outs, _ = model.extract_features(wav, num_layers=nl)
        sel = [outs[l - 1] for l in layers]
        m = torch.stack([x.mean(dim=1)[0] for x in sel])
        s = torch.stack([x.std(dim=1, unbiased=False)[0] for x in sel])
        return torch.cat([m, s], dim=1)

    resamplers = {}

    def load_full(path):
        audio, s0 = librosa.load(path, sr=None, mono=False)
        wav = torch.from_numpy(audio).float()
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        orig = wav.shape[1] / float(s0)
        if s0 != sr:
            if s0 not in resamplers:
                resamplers[s0] = T.Resample(orig_freq=s0, new_freq=sr)
            wav = resamplers[s0](wav)
        return wav, orig

    def first_window(wav):          # extract_more.py 와 같은 규칙: 앞 3초, 1초 미만이면 0 패딩, 길이 정규화
        wav = wav[:, : int(CROP_SEC * sr)]
        crop = wav.shape[1] / float(sr)
        if wav.shape[1] < int(MIN_SEC * sr):
            wav = F.pad(wav, (0, int(MIN_SEC * sr) - wav.shape[1]))
        if norm:
            wav = F.layer_norm(wav, wav.shape)
        return wav, crop

    sm = "_smoke" if a.limit else ""
    # ================= 1단계
    if a.limit:
        items1 = items1[: a.limit]
    out1 = os.path.join(a.root, "feats", MODEL + "_xf" + sm)
    os.makedirs(out1, exist_ok=True)
    n1 = (len(items1) + a.part1 - 1) // a.part1
    t0 = time.time()
    done_before, bad1 = 0, 0
    for k in range(n1):
        pf = os.path.join(out1, "part_%04d.npz" % k)
        chunk = items1[k * a.part1:(k + 1) * a.part1]
        if os.path.exists(pf):
            old = [int(v) for v in np.load(pf)["row_id"]]
            if old != [c[0] for c in chunk]:
                raise SystemExit("1단계 part %04d 가 이미 있는데 안의 파일 목록이 이 목록과 다릅니다: %s" % (k, pf))
            done_before += len(chunk)
            continue
        fs, od, cd, rid = [], [], [], []
        for row_id, path, emo, spk in chunk:
            try:
                wav, orig = load_full(path)
                seg, crop = first_window(wav)
                with torch.inference_mode():
                    f = feats_of(seg).numpy().astype(np.float16)
            except Exception as e:  # noqa
                bad1 += 1
                print("  실패(0으로 기록):", path, type(e).__name__, str(e)[:120])
                f, orig, crop = None, -1.0, -1.0
            fs.append(f)
            od.append(orig)
            cd.append(crop)
            rid.append(row_id)
        ref = next((x for x in fs if x is not None), None)
        if ref is None:
            raise SystemExit("이 part 의 모든 파일이 실패했습니다. 경로/라이브러리를 확인하세요.")
        fs = [x if x is not None else np.zeros_like(ref) for x in fs]
        tmp = pf + ".tmp.npz"
        np.savez(tmp, feats=np.stack(fs), layers=np.array(layers), orig_dur=np.array(od, dtype=np.float32),
                 crop_dur=np.array(cd, dtype=np.float32), row_id=np.array(rid, dtype=np.int64))
        os.replace(tmp, pf)
        done = min((k + 1) * a.part1, len(items1))
        el = time.time() - t0
        rate = (done - done_before) / max(el, 1e-9)
        print("  [1단계] part %d/%d 저장 | %d/%d 파일 | 경과 %.1f분 | 파일당 %.2f초 | 남은 시간 약 %.1f분 | 실패 %d" % (
            k + 1, n1, done, len(items1), el / 60, 1.0 / max(rate, 1e-9),
            (len(items1) - done) / max(rate, 1e-9) / 60, bad1))
    print("1단계 끝. 출력 폴더:", out1)

    # ================= 2단계
    if a.limit:
        items2 = items2[: a.limit]
    out2 = os.path.join(a.root, "feats", MODEL + "_wf2" + sm)
    os.makedirs(out2, exist_ok=True)
    n2 = (len(items2) + a.part2 - 1) // a.part2
    t0 = time.time()
    bad2, done_w = 0, 0
    total_w = sum(len(windows_of(d)) for *_, d in items2)
    for k in range(n2):
        pf = os.path.join(out2, "part_%04d.npz" % k)
        chunk = items2[k * a.part2:(k + 1) * a.part2]
        if os.path.exists(pf):
            z = np.load(pf)
            have_ids = sorted(set(int(v) for v in z["row_id"]))
            want_ids = sorted(c[0] for c in chunk)
            if not set(have_ids) <= set(want_ids):
                raise SystemExit("2단계 part %04d 가 이미 있는데 안의 파일 목록이 이 목록과 다릅니다: %s" % (k, pf))
            done_w += len(z["row_id"])
            continue
        fs, rid, widx, wdur, od = [], [], [], [], []
        for row_id, path, emo, spk, dur in chunk:
            try:
                wav, orig = load_full(path)
                for (wi, start, wl) in windows_of(orig):
                    seg = wav[:, int(start * sr): int((start + wl) * sr)]
                    if norm:
                        seg = F.layer_norm(seg, seg.shape)
                    with torch.inference_mode():
                        f = feats_of(seg)
                    fs.append(f.numpy().astype(np.float16))
                    rid.append(row_id)
                    widx.append(wi)
                    wdur.append(seg.shape[1] / float(sr))
                    od.append(orig)
            except Exception as e:  # noqa
                bad2 += 1
                print("  실패(이 파일의 창은 기록 안 함):", path, type(e).__name__, str(e)[:120])
        fs_arr = np.stack(fs) if fs else np.zeros((0, len(layers), 2048), np.float16)
        tmp = pf + ".tmp.npz"
        np.savez(tmp, feats=fs_arr, layers=np.array(layers), row_id=np.array(rid, dtype=np.int64),
                 win_idx=np.array(widx, dtype=np.int32), win_dur=np.array(wdur, dtype=np.float32),
                 orig_dur=np.array(od, dtype=np.float32))
        os.replace(tmp, pf)
        done_w += len(fs)
        el = time.time() - t0
        print("  [2단계] part %d/%d 저장 | 창 %d개 | 누적 창 %d/%d | 경과 %.1f분 | 실패 파일 %d" % (
            k + 1, n2, len(fs), done_w, total_w, el / 60, bad2))
    print("2단계 끝. 출력 폴더:", out2)
    print("\n요약: 1단계 실패 %d개, 2단계 실패 파일 %d개 (0 이 정상). 다음: py final_eval.py --check" % (bad1, bad2))


if __name__ == "__main__":
    main()
