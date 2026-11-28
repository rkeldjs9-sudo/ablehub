"""
extract_aug.py - 마이크 녹음 환경을 흉내 낸 '변형 음성'의 XLS-R 특징 추출 (학습 없음, 이어하기 가능, 기존 파일/폴더는 수정하지 않음)

왜: 학습·시험 음성은 전문 배우의 스튜디오 녹음이다. 서비스에서는 노트북/휴대폰 마이크 녹음(잡음, 잔향, 작은 소리, 말 앞의 무음)이 들어와
    같은 모델이 다르게 반응할 수 있다. 실제 마이크 녹음이 없으므로, 기존 음성에 소리를 합성해 입힌 뒤 특징을 뽑아 DEV 에서 강건성을 본다.
주의: 합성 변형은 실제 마이크 환경과 같다는 보장이 없다. 이 결과만으로 '마이크에서 좋아졌다'고 쓰지 않는다 (실제 녹음 시험 세트가 따로 필요).

무엇을 뽑나
  대상 : 이미 특징이 있는 '기존' 행(feat_subset.csv + feats\\<모델>_x 의 row_id; _x2 이상은 제외) 중 클래스별 최대 --per-class 개 (적은 클래스는 전부).
         시험/검증 역할의 행도 포함되므로 같은 fold 규칙으로 '변형 시험'을 만들 수 있다.
  변형 : 행마다 시드 고정(1000+row_id)으로 아래를 무작위로 조합한다.
         잡음(90%): 백색/핑크/저주파 웅웅거림 중 하나, 신호 대 잡음비 8~30 dB
         그중 하나(각 1/3): 없음 / 대역 제한(3.4~7 kHz 저역 통과) / 잔향(합성 잔향 시간 0.2~0.7초)
         말 앞 무음(70%): 0.1~0.9초의 낮은 잡음  (녹음 버튼을 누른 뒤 말하기까지의 간격, 앞 3초 안에 들어간다)
         음량: 최대치 기준 -25~0 dB
  특징 : extract_more.py 와 같은 규칙 (앞 3초, 16 kHz, 파형 정규화, 층 9~15 평균·표준편차, float16). 출력 feats\\<모델>_aug\\part_XXXX.npz
         (row_id, aug_seed, recipe(문자열), feats, layers 등).

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서)
  py extract_aug.py --dry                        (개수/시간 추정만)
  py extract_aug.py --selftest                   (변형 함수만 시험: 신호 대 잡음비/무음/길이 확인, 모델 안 씀)
  py extract_aug.py --limit 20                   (스모크: 20개 -> feats\\..._aug_smoke, 파일당 시간 확인)
  py extract_aug.py                              (본 실행, 중간에 꺼져도 같은 명령으로 이어하기)
"""
import argparse
import csv
import glob
import os
import random
import time
from collections import Counter, defaultdict

import numpy as np

SR = 16000
CROP_SEC = 3.0
MIN_SEC = 1.0


# ------------------------------------------------------------------ 변형 함수 (numpy / scipy)
def _pink(n, rng):
    w = rng.randn(n)
    f = np.fft.rfft(w)
    k = np.arange(len(f), dtype=np.float64)
    k[0] = 1.0
    f = f / np.sqrt(k)
    return np.fft.irfft(f, n)


def _noise(n, rng, kind):
    if kind == "white":
        x = rng.randn(n)
    elif kind == "pink":
        x = _pink(n, rng)
    else:                                   # 저주파 웅웅거림(50~120 Hz 부근의 합) + 약한 백색
        t = np.arange(n) / SR
        x = sum(np.sin(2 * np.pi * rng.uniform(50, 120) * t + rng.uniform(0, 6.28)) for _ in range(3)) + 0.2 * rng.randn(n)
    return x / (np.sqrt(np.mean(x ** 2)) + 1e-12)


def _rir(rng):
    rt60 = rng.uniform(0.2, 0.7)
    n = int(SR * rt60)
    t = np.arange(n) / SR
    h = rng.randn(n) * np.exp(-6.9 * t / rt60)
    h[0] = 1.0                              # 직접음
    return h / (np.sqrt(np.sum(h ** 2)) + 1e-12)


def augment(x, rng):
    """x: float32 1차원 16 kHz 파형. 반환: (변형된 파형 float32 [-1, 1], 변형 설명 문자열)."""
    from scipy import signal
    x = np.asarray(x, dtype=np.float64)
    parts = []
    mode = rng.choice(["none", "band", "reverb"])
    if mode == "band":
        fc = rng.uniform(3400, 7000)
        sos = signal.butter(6, fc / (SR / 2), btype="low", output="sos")
        x = signal.sosfilt(sos, x)
        parts.append("band%d" % fc)
    elif mode == "reverb":
        x = signal.fftconvolve(x, _rir(rng))[:len(x)]
        parts.append("reverb")
    p_sig = float(np.mean(x ** 2)) + 1e-12
    if rng.rand() < 0.9:
        kind = rng.choice(["white", "pink", "hum"])
        snr = rng.uniform(8, 30)
        x = x + _noise(len(x), rng, kind) * np.sqrt(p_sig / (10 ** (snr / 10)))
        parts.append("%s%d" % (kind, snr))
    if rng.rand() < 0.7:                     # 말 앞 무음
        lead = rng.uniform(0.1, 0.9)
        floor = np.sqrt(p_sig) * 10 ** (rng.uniform(-45, -30) / 20)
        x = np.concatenate([_noise(int(lead * SR), rng, "white") * floor, x])
        parts.append("lead%.1f" % lead)
    x = x / (np.max(np.abs(x)) + 1e-9) * 10 ** (rng.uniform(-25, 0) / 20)
    parts.append("gain")
    return np.clip(x, -1.0, 1.0).astype(np.float32), "+".join(parts)


def selftest():
    rng = np.random.RandomState(0)
    t = np.arange(int(3.5 * SR)) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32)
    seen = Counter()
    bad = 0
    for i in range(300):
        r = np.random.RandomState(1000 + i)
        y, desc = augment(x, r)
        r2 = np.random.RandomState(1000 + i)
        y2, desc2 = augment(x, r2)
        if not (np.array_equal(y, y2) and desc == desc2):
            bad += 1                         # 같은 시드면 같은 결과여야 한다
        if (not np.all(np.isfinite(y))) or np.abs(y).max() > 1.0 or len(y) < len(x) * 0.99:
            bad += 1
        for tag in ("band", "reverb", "white", "pink", "hum", "lead"):
            if tag in desc:
                seen[tag] += 1
    print("변형 300개 시험: 문제 %d개 | 포함 비율 %s" % (bad, {k: "%.0f%%" % (v / 3) for k, v in sorted(seen.items())}))
    # 신호 대 잡음비 확인 (백색 잡음만, 20 dB)
    from scipy import signal as _s  # noqa
    n = _noise(len(x), np.random.RandomState(5), "white")
    snr = 10 * np.log10(np.mean(x.astype(np.float64) ** 2) / np.mean((n * np.sqrt(np.mean(x.astype(np.float64) ** 2) / 100)) ** 2))
    print("신호 대 잡음비 계산 확인(목표 20 dB): %.1f dB" % snr)
    return bad == 0


# ------------------------------------------------------------------ 대상 선택
def read_rows(root):
    rows = {}
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            rows[i] = (i, r["audio_path"], r["emotion"], r["speaker_id"])
    return rows


def old_ids(root, model):
    """기존 행: feat_subset.csv + feats\\<모델>_x (정확히 이 이름) 의 row_id. _x2/_x3 와 smoke 는 제외."""
    p = os.path.join(root, "feat_subset.csv")
    if not os.path.exists(p):
        raise SystemExit("feat_subset.csv 가 없습니다.")
    with open(p, newline="", encoding="utf-8-sig") as fh:
        ids = {int(r["row_id"]) for r in csv.DictReader(fh)}
    for f in sorted(glob.glob(os.path.join(root, "feats", model + "_x", "part_*.npz"))):
        ids.update(int(v) for v in np.load(f)["row_id"])
    return ids


def plan(rows, old, per_class, seed=3):
    rng = random.Random(seed)
    by = defaultdict(list)
    for i in sorted(old):
        if i in rows:
            by[rows[i][2]].append(rows[i])
    out = []
    for e in sorted(by):
        c = by[e]
        out += c if len(c) <= per_class else rng.sample(c, per_class)
    rng.shuffle(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="WAV2VEC2_XLSR_300M")
    ap.add_argument("--layers", nargs="+", type=int, default=[9, 10, 11, 12, 13, 14, 15])
    ap.add_argument("--per-class", type=int, default=800)
    ap.add_argument("--part", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--seed-base", type=int, default=1000, help="변형 시드 = seed-base + row_id (두 번째 복사본은 5000)")
    ap.add_argument("--tag", default="_aug", help="출력 폴더 접미사 (두 번째 복사본은 _aug2)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)

    rows = read_rows(a.root)
    old = old_ids(a.root, a.model)
    list_path = os.path.join(a.root, "feat_aug_list.csv")
    if os.path.exists(list_path):
        with open(list_path, newline="", encoding="utf-8-sig") as fh:
            items = [(int(r["row_id"]), r["audio_path"], r["emotion"], r["speaker_id"]) for r in csv.DictReader(fh)]
        print("기존 목록 사용:", list_path)
    else:
        items = plan(rows, old, a.per_class)
        if not a.dry:
            with open(list_path, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(["row_id", "audio_path", "emotion", "speaker_id"])
                w.writerows(items)
            print("목록 저장:", list_path)
    cnt = Counter(e for _, _, e, _ in items)
    spk = Counter(s for _, _, _, s in items)
    print("기존 행 %d개 중 변형 대상 %d개 | 클래스별 %s" % (len(old), len(items), dict(sorted(cnt.items()))))
    print("화자별 %s" % dict(sorted(spk.items())))
    print("시간 추정(미측정): %d개 x 약 0.9초 = %.1f시간" % (len(items), len(items) * 0.9 / 3600))
    if a.dry:
        return

    import torch
    import torch.nn.functional as F
    import torchaudio
    import torchaudio.transforms as T
    import librosa

    torch.set_num_threads(a.threads or max(1, (os.cpu_count() or 4) - 1))
    bundle = getattr(torchaudio.pipelines, a.model)
    model = bundle.get_model().eval()
    sr = bundle.sample_rate
    if sr != SR:
        raise SystemExit("모델 샘플레이트가 16 kHz 가 아닙니다.")
    norm = bool(getattr(bundle, "_normalize_waveform", False))
    layers = sorted(set(a.layers))
    nl = max(layers)
    print("%s | 스레드 %d | 저장 층 %s | 파형 정규화 %s" % (a.model, torch.get_num_threads(), layers, norm))
    resamplers = {}

    def load_aug(path, row_id):
        audio, s0 = librosa.load(path, sr=None, mono=False)
        wav = torch.from_numpy(audio).float()
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if s0 != sr:
            if s0 not in resamplers:
                resamplers[s0] = T.Resample(orig_freq=s0, new_freq=sr)
            wav = resamplers[s0](wav)
        y, desc = augment(wav[0].numpy(), np.random.RandomState(a.seed_base + row_id))
        wav = torch.from_numpy(y).unsqueeze(0)[:, : int(CROP_SEC * sr)]
        if wav.shape[1] < int(MIN_SEC * sr):
            wav = F.pad(wav, (0, int(MIN_SEC * sr) - wav.shape[1]))
        if norm:
            wav = F.layer_norm(wav, wav.shape)
        return wav, desc

    def feats_of(wav):
        outs, _ = model.extract_features(wav, num_layers=nl)
        sel = [outs[l - 1] for l in layers]
        m = torch.stack([x.mean(dim=1)[0] for x in sel])
        s = torch.stack([x.std(dim=1, unbiased=False)[0] for x in sel])
        return torch.cat([m, s], dim=1)

    if a.limit:
        items = items[: a.limit]
        print("스모크 테스트: 앞 %d개만" % len(items))
    out_dir = os.path.join(a.root, "feats", a.model + a.tag + ("_smoke" if a.limit else ""))
    os.makedirs(out_dir, exist_ok=True)
    n_parts = (len(items) + a.part - 1) // a.part
    t_start = time.time()
    done_before, bad = 0, 0
    for k in range(n_parts):
        pf = os.path.join(out_dir, "part_%04d.npz" % k)
        chunk = items[k * a.part:(k + 1) * a.part]
        if os.path.exists(pf):
            if [int(v) for v in np.load(pf)["row_id"]] != [int(c[0]) for c in chunk]:
                raise SystemExit("part %04d 가 이미 있는데 안의 목록이 다릅니다: %s" % (k, pf))
            done_before += len(chunk)
            continue
        fs, rid, rec = [], [], []
        for row_id, path, emo, spk_ in chunk:
            try:
                wav, desc = load_aug(path, row_id)
                with torch.inference_mode():
                    f = feats_of(wav).numpy().astype(np.float16)
            except Exception as e:  # noqa
                bad += 1
                print("  실패(0으로 기록):", path, type(e).__name__, str(e)[:120])
                f, desc = None, "FAILED"
            fs.append(f)
            rid.append(row_id)
            rec.append(desc)
        ref = next((x for x in fs if x is not None), None)
        if ref is None:
            raise SystemExit("이 part 의 모든 파일이 실패했습니다. 경로/라이브러리를 확인하세요.")
        fs = [x if x is not None else np.zeros_like(ref) for x in fs]
        tmp = pf + ".tmp.npz"
        np.savez(tmp, feats=np.stack(fs), layers=np.array(layers), row_id=np.array(rid, dtype=np.int64),
                 aug_seed=np.array([a.seed_base + r for r in rid], dtype=np.int64), recipe=np.array(rec))
        os.replace(tmp, pf)
        done = min((k + 1) * a.part, len(items))
        el = time.time() - t_start
        rate = (done - done_before) / max(el, 1e-9)
        print("  part %d/%d 저장 | %d/%d 파일 | 경과 %.1f분 | 파일당 %.2f초 | 남은 시간 약 %.1f시간 | 실패 %d" % (
            k + 1, n_parts, done, len(items), el / 60, 1.0 / max(rate, 1e-9), (len(items) - done) / max(rate, 1e-9) / 3600, bad))
    print("끝. 출력 폴더:", out_dir)


if __name__ == "__main__":
    main()
