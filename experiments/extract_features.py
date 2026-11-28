"""
extract_features.py - 사전학습 모델 특징 추출 (학습 없음, 이어하기 가능)

새 패키지 설치 없음 (torch / torchaudio / librosa / numpy 만 사용).
모델 가중치는 pilot_speed.py 때 이미 내려받은 캐시를 쓴다.

하는 일
  1) splits_v2.csv 에서 클래스별 최대 CAP 개(기본 700)를 시드 고정으로 뽑아 feat_subset.csv 로 저장
     (모든 모델이 같은 파일 목록을 쓰도록 처음 한 번만 만들고 이후 재사용)
  2) 각 파일: 앞 3초, 짧은 파일은 0 으로 채우지 않음(패딩 단서 제거), 16 kHz
  3) 모든 transformer 층의 특징을 시간 축으로 평균+표준편차 풀링 -> (층, 2*차원) float16
  4) PART 개(기본 250)마다 feats/<모델>/part_0000.npz 로 저장. 중단 후 다시 실행하면 이어서 진행
     npz 안: feats (n, 층, 2*차원), orig_dur (원래 길이 초), crop_dur (사용한 길이 초), row_id

쓰는 법 (cmd)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py extract_features.py --model HUBERT_BASE --limit 20     (스모크 테스트, 20개)
  py extract_features.py --model HUBERT_BASE                 (본 실행)
  py extract_features.py --dry                               (목록만 만들고 종료)

수정하는 파일: 없음. 새로 만드는 것: feat_subset.csv, feats\\ 폴더
주의: 본 실행은 CPU를 오래 쓴다. 기본 스레드는 코어 수 - 1.
"""
import argparse
import csv
import os
import random
import sys
import time
from collections import Counter, defaultdict

CROP_SEC = 3.0
MIN_SEC = 1.0
SUBSET_FILE = "feat_subset.csv"


def make_subset(root, cap, seed=0):
    out = os.path.join(root, SUBSET_FILE)
    if os.path.exists(out):
        return out
    src = os.path.join(root, "splits_v2.csv")
    if not os.path.exists(src):
        raise SystemExit("splits_v2.csv 가 없습니다: " + src)
    by = defaultdict(list)
    with open(src, newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            by[r["emotion"]].append((i, r["audio_path"], r["emotion"], r["speaker_id"]))
    rng = random.Random(seed)
    rows = []
    for e in sorted(by):
        lst = by[e]
        rows += rng.sample(lst, min(cap, len(lst)))
    rng.shuffle(rows)       # 스모크 테스트(--limit)에서도 클래스가 섞이도록 순서를 섞어 둔다
    with open(out, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(["row_id", "audio_path", "emotion", "speaker_id"])
        w.writerows(rows)
    return out


def read_subset(path):
    with open(path, newline="", encoding="utf-8-sig") as fh:
        return [(int(r["row_id"]), r["audio_path"], r["emotion"], r["speaker_id"])
                for r in csv.DictReader(fh)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="HUBERT_BASE")
    ap.add_argument("--cap", type=int, default=700)
    ap.add_argument("--part", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0, help="앞에서 N개만 (스모크 테스트)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    sub_path = make_subset(a.root, a.cap)
    items = read_subset(sub_path)
    print("추출 대상 목록:", sub_path, "|", len(items), "개")
    print("클래스별:", dict(sorted(Counter(e for _, _, e, _ in items).items())))
    if a.dry:
        return
    if a.limit:
        items = items[: a.limit]
        print("스모크 테스트: 앞 %d개만" % len(items))

    import numpy as np
    import torch
    import torch.nn.functional as F
    import torchaudio
    import torchaudio.transforms as T
    import librosa

    torch.set_num_threads(a.threads or max(1, (os.cpu_count() or 4) - 1))
    bundle = getattr(torchaudio.pipelines, a.model)
    model = bundle.get_model().eval()
    sr = bundle.sample_rate
    norm = bool(getattr(bundle, "_normalize_waveform", False))
    print("%s | 스레드 %d | 입력 %d Hz | 파형 정규화 %s" % (a.model, torch.get_num_threads(), sr, norm))

    out_dir = os.path.join(a.root, "feats", a.model + ("_smoke" if a.limit else ""))
    os.makedirs(out_dir, exist_ok=True)
    resamplers = {}
    n_parts = (len(items) + a.part - 1) // a.part
    t_start = time.time()
    done_before = 0
    bad = 0
    for k in range(n_parts):
        pf = os.path.join(out_dir, "part_%04d.npz" % k)
        chunk = items[k * a.part:(k + 1) * a.part]
        if os.path.exists(pf):
            done_before += len(chunk)
            continue
        feats, od, cd, rid = [], [], [], []
        for row_id, path, emo, spk in chunk:
            try:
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
                wav = wav[:, : int(CROP_SEC * sr)]
                crop = wav.shape[1] / float(sr)
                if wav.shape[1] < int(MIN_SEC * sr):
                    wav = F.pad(wav, (0, int(MIN_SEC * sr) - wav.shape[1]))
                if norm:
                    wav = F.layer_norm(wav, wav.shape)
                with torch.inference_mode():
                    layers, _ = model.extract_features(wav)
                    m = torch.stack([x.mean(dim=1)[0] for x in layers])
                    s = torch.stack([x.std(dim=1, unbiased=False)[0] for x in layers])
                    f = torch.cat([m, s], dim=1).numpy().astype(np.float16)
            except Exception as e:  # noqa
                bad += 1
                print("  실패(0으로 기록):", path, type(e).__name__, str(e)[:120])
                f = None
                orig, crop = -1.0, -1.0
            feats.append(f)
            od.append(orig)
            cd.append(crop)
            rid.append(row_id)
        ref = next((x for x in feats if x is not None), None)
        if ref is None:
            raise SystemExit("이 part 의 모든 파일이 실패했습니다. 경로/라이브러리를 확인하세요.")
        feats = [x if x is not None else np.zeros_like(ref) for x in feats]
        np.savez(pf, feats=np.stack(feats), orig_dur=np.array(od, dtype=np.float32),
                 crop_dur=np.array(cd, dtype=np.float32), row_id=np.array(rid, dtype=np.int64))
        done = min((k + 1) * a.part, len(items))
        el = time.time() - t_start
        rate = (done - done_before) / max(el, 1e-9)
        eta = (len(items) - done) / max(rate, 1e-9)
        print("  part %d/%d 저장 | %d/%d 파일 | 경과 %.1f분 | 남은 시간 약 %.1f분 | 실패 %d" % (
            k + 1, n_parts, done, len(items), el / 60, eta / 60, bad))
    print("끝. 출력 폴더:", out_dir)


if __name__ == "__main__":
    main()
