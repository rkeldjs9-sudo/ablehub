"""
extract_windows.py - DEV 시험 파일의 '3초 뒤쪽 창' 특징 추출 (학습 없음, 이어하기 가능, FINAL 화자 안 건드림)

무엇을 하나
  지금 모델은 발화의 앞 3초만 본다. 3초보다 긴 발화는 뒷부분을 버린다.
  이 스크립트는 '시험 역할(te)' 인 DEV 화자(F0001~F0004, M0001, M0002) 파일 중
  길이가 4초 이상인 것에 대해 3~6초, 6~9초, 9~12초 창(남은 길이가 1초 이상일 때만, 마지막 창은 3초보다 짧을 수 있음, 패딩 없음)의
  XLSR 특징(층 9~15, mean+std)을 뽑는다. 앞 3초 창 특징은 이미 있으므로 다시 뽑지 않는다.
  학습/검증 파일은 건드리지 않는다 (모델은 그대로 앞 3초로만 학습).

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서)
  py extract_windows.py --dry                (창 개수/시간 추정만, 계산 없음)
  py extract_windows.py --limit 20           (스모크: 20개 파일만 -> feats\\..._w_smoke)
  py extract_windows.py                      (본 실행, 중간에 꺼져도 같은 명령으로 이어하기)
  py extract_windows.py --final --dry        (FINAL 화자 M0003, M0004 의 시험 파일 수만 센다. 계산/저장 없음)
  py extract_windows.py --final              (FINAL 시험 파일의 뒤쪽 창 추출 -> windows_list_final.csv, feats\\..._wf)

출력: windows_list.csv (대상 목록), feats\\WAV2VEC2_XLSR_300M_w\\part_XXXX.npz
npz 안: feats (창수, 저장 층 수, 2*차원) float16, layers, row_id, win_idx(1부터), win_dur(초), orig_dur
"""
import argparse
import csv
import os
import time

import numpy as np

import probe_loso as P

WIN = 3.0
MIN_REST = 1.0          # 남은 길이가 이보다 짧으면 창을 만들지 않는다
MAX_WIN = 3             # 앞 창 외에 최대 3개 (3~6, 6~9, 9~12초)
SEC_PER_WIN_EST = 0.54  # XLSR 층 15까지 계산, 3초 기준 실측치(추정에 사용)


def windows_of(dur):
    out, s, k = [], WIN, 1
    while k <= MAX_WIN and dur - s >= MIN_REST:
        out.append((k, s, min(WIN, dur - s)))
        s += WIN
        k += 1
    return out


def build_list(root, speakers):
    """추출된(feat_subset + feat_extra) 파일 중 DEV 화자 시험 역할 파일의 (row_id, path, emotion, speaker)."""
    ids = {}
    for fn in ("feat_subset.csv", "feat_extra_cap3000.csv"):
        p = os.path.join(root, fn)
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8-sig") as fh:
                for r in csv.DictReader(fh):
                    ids[int(r["row_id"])] = (r["audio_path"], r["emotion"], r["speaker_id"])
    if not ids:
        raise SystemExit("feat_subset.csv / feat_extra_cap3000.csv 가 없습니다.")
    names, roles = P.load_roles(root, set(ids))
    out = []
    for rid in sorted(ids):
        for S in speakers:
            if roles[rid][names.index(S)] == "te":
                out.append((rid,) + ids[rid])
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--part", type=int, default=100, help="part 하나당 파일 수")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--final", action="store_true", help="DEV 대신 FINAL 화자(M0003, M0004)의 시험 파일")
    ap.add_argument("--layers", nargs="+", type=int, default=[9, 10, 11, 12, 13, 14, 15])
    a = ap.parse_args()

    import soundfile as sf

    speakers = P.FINAL if a.final else P.DEV
    tag = "_final" if a.final else ""
    lp = os.path.join(a.root, "windows_list%s.csv" % tag)
    if a.final:
        print("*** FINAL 화자 %s 의 시험 파일 (여기서는 개수/길이만 다루고 점수는 계산하지 않음) ***" % " ".join(speakers))
    if os.path.exists(lp):
        with open(lp, newline="", encoding="utf-8-sig") as fh:
            items = [(int(r["row_id"]), r["audio_path"], r["emotion"], r["speaker_id"], float(r["dur"]))
                     for r in csv.DictReader(fh)]
        print("기존 목록 사용:", lp)
    else:
        base = build_list(a.root, speakers)
        if a.final:
            from collections import Counter as _C
            bs = _C(spk for _, _, _, spk in base)
            bc = _C(e for _, _, e, _ in base)
            print("추출된 특징이 이미 있는 FINAL 시험 파일(앞 3초 특징 있음): 화자별 %s" % dict(sorted(bs.items())))
            print("  클래스별: %s" % dict(sorted(bc.items())))
            nat = _C()
            with open(os.path.join(a.root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
                rd = csv.reader(fh)
                header = next(rd)
                ci = {c[5:]: i for i, c in enumerate(header) if c.startswith("fold_")}
                ei = header.index("emotion")
                for row in rd:
                    for S in speakers:
                        if row[ci[S]] == "te":
                            nat[(S, row[ei])] += 1
            print("  참고: 전체 데이터에서 FINAL 시험 역할 파일 수(자연 분포; 특징 추출 안 된 것 포함): %s" % (
                {S: sum(v for (s_, _), v in nat.items() if s_ == S) for S in speakers}))
            print("  자연 분포 클래스별(두 화자 합): %s" % dict(sorted(
                _C({e: sum(v for (s_, e2), v in nat.items() if e2 == e) for e in {e for _, e in nat}}).items())))
        print("%s 시험 파일 %d개 길이 확인 중..." % ("FINAL" if a.final else "DEV", len(base)))
        items = []
        for rid, path, emo, spk in base:
            try:
                inf = sf.info(path)
                dur = inf.frames / float(inf.samplerate)
            except Exception as e:  # noqa
                print("  길이 확인 실패:", path, type(e).__name__)
                continue
            if windows_of(dur):
                items.append((rid, path, emo, spk, dur))
        if not a.dry:
            with open(lp, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(["row_id", "audio_path", "emotion", "speaker_id", "dur"])
                w.writerows(items)
            print("목록 저장:", lp)
        print("%s 시험 파일 %d개 중 4초 이상(창 추가 대상) %d개" % ("FINAL" if a.final else "DEV", len(base), len(items)))
    nwin = sum(len(windows_of(d)) for *_, d in items)
    from collections import Counter
    cnt = Counter(e for _, _, e, _, _ in items)
    print("대상 파일 %d개, 추가 창 %d개" % (len(items), nwin))
    print("클래스별 대상 파일:", dict(sorted(cnt.items())))
    print("시간 추정(미측정): %d창 x %.2f초 = %.1f분" % (nwin, SEC_PER_WIN_EST, nwin * SEC_PER_WIN_EST / 60))
    if a.dry:
        return

    import torch
    import torch.nn.functional as F
    import torchaudio
    import torchaudio.transforms as T
    import librosa

    model_name = "WAV2VEC2_XLSR_300M"
    torch.set_num_threads(a.threads or max(1, (os.cpu_count() or 4) - 1))
    bundle = getattr(torchaudio.pipelines, model_name)
    model = bundle.get_model().eval()
    sr = bundle.sample_rate
    norm = bool(getattr(bundle, "_normalize_waveform", False))
    layers = sorted(set(a.layers))
    nl = max(layers)
    print("%s | 스레드 %d | 저장 층 %s | 입력 %d Hz | 파형 정규화 %s" % (
        model_name, torch.get_num_threads(), layers, sr, norm))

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

    if a.limit:
        items = items[: a.limit]
        print("스모크 테스트: 앞 %d개 파일만" % len(items))
    out_dir = os.path.join(a.root, "feats", model_name + ("_wf" if a.final else "_w") + ("_smoke" if a.limit else ""))
    os.makedirs(out_dir, exist_ok=True)
    n_parts = (len(items) + a.part - 1) // a.part
    t_start = time.time()
    done_before = 0
    done_w = 0
    total_w = sum(len(windows_of(d)) for *_, d in items)
    bad = 0
    for k in range(n_parts):
        pf = os.path.join(out_dir, "part_%04d.npz" % k)
        chunk = items[k * a.part:(k + 1) * a.part]
        if os.path.exists(pf):
            done_before += sum(len(windows_of(d)) for *_, d in chunk)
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
                bad += 1
                print("  실패(이 파일의 창은 기록 안 함):", path, type(e).__name__, str(e)[:120])
        if not fs:
            fs_arr = np.zeros((0, len(layers), 2048), np.float16)
        else:
            fs_arr = np.stack(fs)
        tmp = pf + ".tmp.npz"
        np.savez(tmp, feats=fs_arr, layers=np.array(layers), row_id=np.array(rid, dtype=np.int64),
                 win_idx=np.array(widx, dtype=np.int32), win_dur=np.array(wdur, dtype=np.float32),
                 orig_dur=np.array(od, dtype=np.float32))
        os.replace(tmp, pf)
        done_w += len(fs)
        el = time.time() - t_start
        rate = done_w / max(el, 1e-9)
        left = total_w - done_before_w(done_before, done_w)
        print("  part %d/%d 저장 | 창 %d개 | 경과 %.1f분 | 창당 %.2f초 | 남은 시간 약 %.1f분 | 실패 %d" % (
            k + 1, n_parts, len(fs), el / 60, 1.0 / max(rate, 1e-9), left / max(rate, 1e-9) / 60, bad))
    print("끝. 출력 폴더:", out_dir)


def done_before_w(before, now):
    return before + now


if __name__ == "__main__":
    main()
