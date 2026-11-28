"""
extract_more.py - 학습 데이터 확대용 '추가' 특징 추출 (앞 3초, 학습 없음, 이어하기 가능, 기존 파일/폴더는 수정하지 않음)

extract_features_v2.py 와의 차이 (안전을 위해 따로 만듦)
  1) '이미 뽑은 파일' 을 feat_subset.csv 뿐 아니라 feats\\<모델>_x 와 feats\\<모델>_x2 의 npz 안 row_id 로 확인한다
     (v2 는 feat_subset.csv 만 봐서 cap 을 올려 다시 돌리면 3000 때 뽑은 파일을 또 뽑는다).
  2) 출력은 feats\\<모델>_x2 (v2 는 _x 라서 part 번호가 겹쳐 '이미 있음' 으로 건너뛰는 사고가 난다).
  3) 목록 파일은 feat_more_cap<CAP>.csv.
클래스별로 기존 포함 총 CAP 개가 되도록 '모자란 만큼'만 무작위로 더 뽑는다 (파일이 모자라는 클래스는 있는 만큼만).
목록은 섞어서 저장하므로 중간에 멈춰도 이미 끝난 part 는 클래스가 고르게 섞여 있다.

쓰는 법 (cmd, C:\\Users\\PC_1\\Desktop\\ablehub-model 에서)
  py extract_more.py --dry --cap 4500          (클래스별 추가 개수/시간 추정만, 계산 없음, 파일 안 만듦)
  py extract_more.py --dry --cap 6000
  py extract_more.py --cap 4500 --limit 20     (스모크: 20개 -> feats\\..._x2_smoke, 파일당 실제 시간 확인)
  py extract_more.py --cap 4500                (본 실행, 중간에 꺼져도 같은 명령으로 이어하기)
주의: 같은 cap 으로만 이어하기가 된다. cap 을 바꾸면 새 목록이 만들어진다(이미 끝난 part 는 '이미 뽑은 파일' 로 제외됨).
"""
import argparse
import csv
import os
import random
import time
from collections import Counter, defaultdict

CROP_SEC = 3.0
MIN_SEC = 1.0
SEC_PER_FILE_EST = 0.9      # 추정용 (XLSR 전체 층 기준 0.8~1.0초 실측). 상위 층 생략 시 더 빠를 수 있음


def read_all(root):
    by = defaultdict(list)
    with open(os.path.join(root, "splits_v2.csv"), newline="", encoding="utf-8-sig") as fh:
        for i, r in enumerate(csv.DictReader(fh)):
            by[r["emotion"]].append((i, r["audio_path"], r["emotion"], r["speaker_id"]))
    return by


def read_existing(root, model):
    """이미 특징이 있는 row_id: feat_subset.csv + feats/<모델>_x, _x2 의 npz 안 row_id (실제로 저장된 것 기준)."""
    import glob
    import numpy as np
    p = os.path.join(root, "feat_subset.csv")
    if not os.path.exists(p):
        raise SystemExit("feat_subset.csv 가 없습니다 (v1 로 먼저 만든 목록이 필요).")
    with open(p, newline="", encoding="utf-8-sig") as fh:
        ids = {int(r["row_id"]) for r in csv.DictReader(fh)}
    n_parts = 0
    for suf in ("_x", "_x2"):
        for f in sorted(glob.glob(os.path.join(root, "feats", model + suf, "part_*.npz"))):
            ids.update(int(v) for v in np.load(f)["row_id"])
            n_parts += 1
    print("이미 특징이 있는 파일 %d개 (feat_subset + npz %d개 part 확인)" % (len(ids), n_parts))
    return ids


def plan(by, existing, cap, seed=1):
    """클래스별: 기존 파일 포함 총 cap 개가 되도록 추가분 선택. cap=0 이면 전체."""
    rng = random.Random(seed)
    extra = []
    for e in sorted(by):
        rest = [x for x in by[e] if x[0] not in existing]
        have = sum(1 for x in by[e] if x[0] in existing)
        need = len(rest) if cap == 0 else max(0, min(cap - have, len(rest)))
        extra += rng.sample(rest, need)
    rng.shuffle(extra)
    return extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="WAV2VEC2_XLSR_300M")
    ap.add_argument("--layers", nargs="+", type=int, default=[9, 10, 11, 12, 13, 14, 15])
    ap.add_argument("--num-layers", type=int, default=0, help="이 층까지만 계산 (기본: 저장할 최대 층)")
    ap.add_argument("--cap", type=int, default=3000, help="클래스당 총 파일 수 (기존 포함, 0=전체)")
    ap.add_argument("--part", type=int, default=250)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--root", default=os.getcwd())
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()

    by = read_all(a.root)
    existing = read_existing(a.root, a.model)
    list_path = os.path.join(a.root, "feat_more_cap%d.csv" % a.cap)
    if os.path.exists(list_path):
        with open(list_path, newline="", encoding="utf-8-sig") as fh:
            items = [(int(r["row_id"]), r["audio_path"], r["emotion"], r["speaker_id"])
                     for r in csv.DictReader(fh)]
        print("기존 목록 사용:", list_path)
    else:
        items = plan(by, existing, a.cap)
        if not a.dry:
            with open(list_path, "w", newline="", encoding="utf-8-sig") as fh:
                w = csv.writer(fh)
                w.writerow(["row_id", "audio_path", "emotion", "speaker_id"])
                w.writerows(items)
            print("목록 저장:", list_path)
    cnt = Counter(e for _, _, e, _ in items)
    print("추가로 뽑을 파일 %d개 (기존 %d개는 제외)" % (len(items), len(existing)))
    print("클래스별 추가:", dict(sorted(cnt.items())))
    print("  %-9s %8s %8s %8s %8s" % ("클래스", "전체파일", "기존", "추가", "합계"))
    for e in sorted(by):
        h = sum(1 for x in by[e] if x[0] in existing)
        print("  %-9s %8d %8d %8d %8d" % (e, len(by[e]), h, cnt.get(e, 0), h + cnt.get(e, 0)))
    print("시간 추정(미측정): %d개 x %.1f초 = %.1f시간 (모델에 따라 다름)" % (
        len(items), SEC_PER_FILE_EST, len(items) * SEC_PER_FILE_EST / 3600))
    if a.dry:
        return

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
    layers = sorted(set(a.layers))
    nl = a.num_layers or max(layers)
    if nl < max(layers):
        raise SystemExit("--num-layers 가 저장할 최대 층보다 작습니다.")
    print("%s | 스레드 %d | 저장 층 %s | 계산 층수 %d | 입력 %d Hz | 파형 정규화 %s" % (
        a.model, torch.get_num_threads(), layers, nl, sr, norm))

    def feats_of(wav, num_layers):
        try:
            outs, _ = model.extract_features(wav, num_layers=num_layers) if num_layers else model.extract_features(wav)
        except TypeError:
            if num_layers:
                print("  경고: 이 버전은 num_layers 를 지원하지 않아 전체 층을 계산합니다 (느림).")
            outs, _ = model.extract_features(wav)
            num_layers = None
        sel = [outs[l - 1] for l in layers]
        m = torch.stack([x.mean(dim=1)[0] for x in sel])
        s = torch.stack([x.std(dim=1, unbiased=False)[0] for x in sel])
        return torch.cat([m, s], dim=1), num_layers

    def load_wav(path, resamplers):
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
        return wav, orig, crop

    if a.limit:
        items = items[: a.limit]
        print("스모크 테스트: 앞 %d개만" % len(items))
    resamplers = {}

    if a.verify:
        print("\n[검증] 상위 층 생략 vs 전체 계산 (앞 3개 파일)")
        worst = 0.0
        t_full, t_cut = [], []
        for row_id, path, emo, spk in items[:3]:
            wav, _, _ = load_wav(path, resamplers)
            with torch.inference_mode():
                t0 = time.time()
                f_cut, used = feats_of(wav, nl)
                t_cut.append(time.time() - t0)
                t0 = time.time()
                f_full, _ = feats_of(wav, None)
                t_full.append(time.time() - t0)
            d = float((f_cut - f_full).abs().max())
            worst = max(worst, d)
            print("  최대 절대 차이 %.2e" % d)
        print("  -> 가장 큰 차이 %.2e (0 에 가까워야 함; 1e-4 이하면 같은 결과로 봄)" % worst)
        print("  계산 시간(첫 파일 워밍업 포함): 생략 %.2f초 / 전체 %.2f초 (3개 평균)" % (
            sum(t_cut) / 3, sum(t_full) / 3))
        print()

    out_dir = os.path.join(a.root, "feats", a.model + "_x2" + ("_smoke" if a.limit else ""))
    os.makedirs(out_dir, exist_ok=True)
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
        fs, od, cd, rid = [], [], [], []
        for row_id, path, emo, spk in chunk:
            try:
                wav, orig, crop = load_wav(path, resamplers)
                with torch.inference_mode():
                    f, _ = feats_of(wav, nl)
                f = f.numpy().astype(np.float16)
            except Exception as e:  # noqa
                bad += 1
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
        tmp = pf + ".tmp.npz"            # 전원이 꺼져도 반쯤 쓴 파일이 part 로 남지 않게 임시 이름에 쓰고 바꾼다
        np.savez(tmp, feats=np.stack(fs), layers=np.array(layers), orig_dur=np.array(od, dtype=np.float32),
                 crop_dur=np.array(cd, dtype=np.float32), row_id=np.array(rid, dtype=np.int64))
        os.replace(tmp, pf)
        done = min((k + 1) * a.part, len(items))
        el = time.time() - t_start
        rate = (done - done_before) / max(el, 1e-9)
        eta = (len(items) - done) / max(rate, 1e-9)
        print("  part %d/%d 저장 | %d/%d 파일 | 경과 %.1f분 | 파일당 %.2f초 | 남은 시간 약 %.1f시간 | 실패 %d" % (
            k + 1, n_parts, done, len(items), el / 60, 1.0 / max(rate, 1e-9), eta / 3600, bad))
    print("끝. 출력 폴더:", out_dir)


if __name__ == "__main__":
    main()
