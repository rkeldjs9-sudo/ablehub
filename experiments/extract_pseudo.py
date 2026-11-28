"""
extract_pseudo.py - '가짜 화자' 음성(음높이/음색을 옮긴 복사본)의 XLS-R 특징 추출 (학습 없음, 이어하기 가능, 기존 파일/폴더는 수정하지 않음)

왜: 화자 수 곡선에서 학습 화자가 많을수록 점수가 올랐다 (3명 0.470 -> 7명 0.523). 실제 화자를 더 모으기 전에,
    기존 음성의 음높이를 반음 단위로 옮겨 '다른 사람처럼 들리는' 복사본을 만들면 화자 다양성을 흉내 낼 수 있는지 DEV 에서 본다.
주의: 음높이 이동은 진짜 다른 사람(말투, 성대/성도 차이, 억양 습관)과 같지 않다. 효과가 있어도 '화자를 더 모은 것과 같다'고 쓰지 않는다.

무엇을 뽑나
  대상 : feat_subset.csv + feats\\<모델>_x 의 기존 행 중 클래스별 최대 --per-class 개 (extract_aug.py 와 같은 선택 규칙)
  변형 : librosa.effects.pitch_shift 로 --shift 반음 (행마다 +-0.3 반음의 시드 고정 흔들림). 길이는 그대로.
  특징 : extract_aug.py 와 같은 규칙 (앞 3초, 16 kHz, 파형 정규화, 층 9~15 평균/표준편차, float16). 출력 feats\\<모델><tag>\\part_XXXX.npz

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서)
  py extract_pseudo.py --dry
  py extract_pseudo.py --selftest
  py extract_pseudo.py --limit 20 --shift 3 --tag _psP        (스모크)
  py extract_pseudo.py --shift 3  --tag _psP                  (본 실행 1: 높게)
  py extract_pseudo.py --shift -3 --tag _psM                  (본 실행 2: 낮게)
"""
import argparse
import warnings
warnings.filterwarnings("ignore")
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


def pseudo(x, rng, shift):
    """x: float32 1차원 16 kHz 파형. 반환: (이동된 파형, 설명). 같은 시드면 같은 결과."""
    import librosa
    n = float(shift) + rng.uniform(-0.3, 0.3)
    y = librosa.effects.pitch_shift(np.asarray(x, dtype=np.float32), sr=SR, n_steps=n)
    if len(y) != len(x):
        y = np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)]
    return np.clip(y, -1.0, 1.0).astype(np.float32), "shift%.2f" % n


def selftest():
    import librosa
    t = np.arange(int(3.5 * SR)) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    bad = 0
    for shift in (3.0, -3.0):
        y, d = pseudo(x, np.random.RandomState(1), shift)
        y2, d2 = pseudo(x, np.random.RandomState(1), shift)
        if not (np.array_equal(y, y2) and d == d2):
            bad += 1
        f0 = librosa.yin(y[SR // 2: 3 * SR], fmin=80, fmax=600, sr=SR).mean()
        want = 220 * 2 ** (float(d.replace("shift", "")) / 12)
        ok = abs(f0 - want) / want < 0.03 and len(y) == len(x) and np.all(np.isfinite(y))
        print("이동 %+.1f 반음 요청 | 설명 %s | 측정 기본주파수 %.1f Hz (기대 %.1f) | %s" % (shift, d, f0, want, "OK" if ok else "문제"))
        bad += 0 if ok else 1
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
    ap.add_argument("--per-class", type=int, default=700)
    ap.add_argument("--part", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--seed-base", type=int, default=2000, help="흔들림 시드 = seed-base + row_id")
    ap.add_argument("--shift", type=float, default=3.0, help="음높이 이동(반음). 양수 높게, 음수 낮게")
    ap.add_argument("--tag", default="_psP", help="출력 폴더 접미사 (예: _psP, _psM)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(0 if selftest() else 1)

    rows = read_rows(a.root)
    old = old_ids(a.root, a.model)
    list_path = os.path.join(a.root, "feat_pseudo_list.csv")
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

    def load_ps(path, row_id):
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
        y, desc = pseudo(wav[0].numpy(), np.random.RandomState(a.seed_base + row_id), a.shift)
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
                wav, desc = load_ps(path, row_id)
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
