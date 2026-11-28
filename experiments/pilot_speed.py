"""
pilot_speed.py - 사전학습 음성 모델 후보의 CPU 추출 속도 측정 (학습 없음)

새 패키지 설치 없음: 이미 설치된 torch / torchaudio / librosa 만 사용한다.
  torchaudio.pipelines 의 사전학습 번들을 쓴다 (가중치는 처음 실행 때 인터넷에서 내려받아 캐시에 저장).

  번들                    사전학습 데이터 (torchaudio 문서 기준)
  HUBERT_BASE             LibriSpeech (영어)
  WAVLM_BASE_PLUS         영어 위주 (LibriLight, GigaSpeech, VoxPopuli)
  WAV2VEC2_XLSR_300M      128개 언어 436,000시간 (다국어)

하는 일
  1) train.csv 에서 클래스별로 N_PER_CLASS 개씩 파일을 뽑는다 (시드 고정)
  2) 기존 추론 코드와 같은 방식으로 읽고(librosa) 16 kHz 로 맞춘다(torchaudio Resample)
  3) 앞 3초만 쓰고, 짧은 파일은 0 으로 채우지 않는다 (패딩 단서 제거)
  4) 번들별로 파일당 걸린 시간, 층 수, 특징 차원을 출력하고
     전체 파일 수(76,000 / 119,200)를 처리할 때의 예상 시간을 계산한다 (측정값 기반 단순 곱셈)

쓰는 법 (cmd)
  cd /d C:\\Users\\PC_1\\Desktop\\ablehub-model
  py pilot_speed.py --n 1                 (스모크 테스트: 클래스당 1개 = 10개 파일)
  py pilot_speed.py --n 3                 (본 측정: 30개 파일)
  py pilot_speed.py --models HUBERT_BASE  (모델 하나만)

만드는 파일: 없음 (화면 출력만). 모델 가중치는 torch 캐시 폴더에 저장된다.
"""
import argparse
import csv
import os
import random
import sys
import time
from collections import defaultdict

import librosa
import torch
import torchaudio
import torchaudio.transforms as T
import torch.nn.functional as F

MODELS = ["HUBERT_BASE", "WAVLM_BASE_PLUS", "WAV2VEC2_XLSR_300M"]
CROP_SEC = 3.0
MIN_SEC = 1.0


def sample_files(root, n_per_class):
    path = os.path.join(root, "train.csv")
    by = defaultdict(list)
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, newline="", encoding=enc) as fh:
                for r in csv.DictReader(fh):
                    by[r["emotion"]].append(r["audio_path"])
            break
        except UnicodeDecodeError:
            continue
    rng = random.Random(0)
    files = []
    for e in sorted(by):
        files += rng.sample(by[e], min(n_per_class, len(by[e])))
    return files


def load_wave(path, target_sr):
    audio, sr = librosa.load(path, sr=None, mono=False)
    wav = torch.from_numpy(audio).float()
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = T.Resample(orig_freq=sr, new_freq=target_sr)(wav)
    wav = wav[:, : int(CROP_SEC * target_sr)]          # 앞 3초, 패딩 없음
    if wav.shape[1] < int(MIN_SEC * target_sr):
        wav = F.pad(wav, (0, int(MIN_SEC * target_sr) - wav.shape[1]))
    return wav


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1, help="클래스당 파일 수")
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--root", default=os.getcwd())
    a = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    print("torch", torch.__version__, "| torchaudio", torchaudio.__version__,
          "| 스레드", torch.get_num_threads(), "| GPU", torch.cuda.is_available())
    files = sample_files(a.root, a.n)
    print("측정 파일 수:", len(files))
    summary = []
    for name in a.models:
        print("\n=== %s ===" % name)
        try:
            bundle = getattr(torchaudio.pipelines, name)
            t0 = time.time()
            model = bundle.get_model().eval()
            print("모델 로드 %.1f초 (처음이면 다운로드 포함)" % (time.time() - t0))
            sr = bundle.sample_rate
            norm = bool(getattr(bundle, "_normalize_waveform", False))
            nparam = sum(p.numel() for p in model.parameters())
            print("파라미터 %.1fM | 입력 %d Hz | 파형 정규화 %s" % (nparam / 1e6, sr, norm))
            times = []
            shape = None
            with torch.inference_mode():
                for i, p in enumerate(files):
                    wav = load_wave(p, sr)
                    if norm:
                        wav = F.layer_norm(wav, wav.shape)
                    t1 = time.time()
                    feats, _ = model.extract_features(wav)
                    pooled = torch.stack([f.mean(dim=1)[0] for f in feats])   # (층, 차원)
                    dt = time.time() - t1
                    if i > 0:                                  # 첫 파일은 워밍업이라 제외
                        times.append(dt)
                    shape = tuple(pooled.shape)
            if times:
                m = sum(times) / len(times)
                print("특징 (층, 차원) =", shape)
                print("파일당 추출 평균 %.3f초 (워밍업 제외 %d개)" % (m, len(times)))
                for total in (76000, 119200):
                    print("  %d개 처리 예상: %.1f시간 (측정값 x 개수, 읽기·리샘플 시간 제외)" % (
                        total, m * total / 3600))
                summary.append((name, nparam / 1e6, m))
            del model
        except Exception as e:  # noqa
            print("실패:", type(e).__name__, str(e)[:300])
    print("\n=== 요약 ===")
    for name, pm, m in summary:
        print("  %-20s %6.1fM  %.3f초/파일" % (name, pm, m))
    print("(읽기와 16 kHz 변환 시간은 포함되지 않음. 다음 단계에서 따로 측정)")


if __name__ == "__main__":
    main()
