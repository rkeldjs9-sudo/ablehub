import os
import sys
import torch
import librosa
import numpy as np
import torchaudio.transforms as T
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
import config

print("=" * 60)
print("전처리 파이프라인 디버깅")
print("=" * 60)

df = pd.read_csv(config.TRAIN_CSV)
print(f"\nTrain CSV 로딩: {len(df)}개")

sample_path = None
for path in df['audio_path']:
    if os.path.exists(path):
        sample_path = path
        break

print(f"\n[1] WAV 파일 경로: {sample_path}")
print(f"[2] os.path.exists(): {os.path.exists(sample_path)}")
print(f"    파일 크기: {os.path.getsize(sample_path)} bytes")

print("\n" + "=" * 60)
print("[3] librosa.load 직후")
print("=" * 60)
audio_np, sr = librosa.load(sample_path, sr=None, mono=False)
print(f"    shape: {audio_np.shape}")
print(f"    dtype: {audio_np.dtype}")
print(f"    sampling rate: {sr}")
print(f"    min: {audio_np.min():.6f}")
print(f"    max: {audio_np.max():.6f}")
print(f"    mean: {audio_np.mean():.6f}")
print(f"    std: {audio_np.std():.6f}")
print(f"    abs mean: {np.abs(audio_np).mean():.6f}")
print(f"    모두 0인가: {(audio_np == 0).all()}")
print(f"    0이 아닌 값 개수: {(audio_np != 0).sum()}")

waveform = torch.from_numpy(audio_np).float()
if waveform.dim() == 1:
    waveform = waveform.unsqueeze(0)

print("\n" + "=" * 60)
print("[4] Mono 변환 후")
print("=" * 60)
if waveform.shape[0] > 1:
    waveform_mono = waveform.mean(dim=0, keepdim=True)
    print(f"    스테레오 -> 모노 변환")
else:
    waveform_mono = waveform
    print(f"    이미 모노")
print(f"    shape: {waveform_mono.shape}")
print(f"    min: {waveform_mono.min().item():.6f}")
print(f"    max: {waveform_mono.max().item():.6f}")
print(f"    abs mean: {waveform_mono.abs().mean().item():.6f}")

print("\n" + "=" * 60)
print(f"[5] Resample {sr}Hz -> {config.SAMPLE_RATE}Hz")
print("=" * 60)
if sr != config.SAMPLE_RATE:
    resampler = T.Resample(orig_freq=sr, new_freq=config.SAMPLE_RATE)
    waveform_resampled = resampler(waveform_mono)
    print(f"    리샘플링 적용")
else:
    waveform_resampled = waveform_mono
    print(f"    리샘플링 불필요 (이미 {config.SAMPLE_RATE}Hz)")
print(f"    shape: {waveform_resampled.shape}")
print(f"    min: {waveform_resampled.min().item():.6f}")
print(f"    max: {waveform_resampled.max().item():.6f}")
print(f"    abs mean: {waveform_resampled.abs().mean().item():.6f}")

print("\n" + "=" * 60)
print("[6] 길이 정규화")
print("=" * 60)
max_samples = int(config.MAX_DURATION * config.SAMPLE_RATE)
min_samples = int(config.MIN_DURATION * config.SAMPLE_RATE)
length = waveform_resampled.shape[1]
print(f"    원본 길이: {length} samples ({length/config.SAMPLE_RATE:.2f}초)")
print(f"    목표 길이: {max_samples} samples ({config.MAX_DURATION}초)")

if length < min_samples:
    pad = min_samples - length
    waveform_norm = torch.nn.functional.pad(waveform_resampled, (0, pad))
    print(f"    너무 짧음 -> zero padding {pad} samples")
elif length > max_samples:
    waveform_norm = waveform_resampled[:, :max_samples]
    print(f"    너무 김 -> {max_samples}으로 자름")
else:
    waveform_norm = waveform_resampled
    print(f"    정상 범위")

if waveform_norm.shape[1] < max_samples:
    pad = max_samples - waveform_norm.shape[1]
    waveform_norm = torch.nn.functional.pad(waveform_norm, (0, pad))

print(f"    최종 shape: {waveform_norm.shape}")
print(f"    min: {waveform_norm.min().item():.6f}")
print(f"    max: {waveform_norm.max().item():.6f}")
print(f"    abs mean: {waveform_norm.abs().mean().item():.6f}")
print(f"    모두 0인가: {(waveform_norm == 0).all().item()}")

print("\n" + "=" * 60)
print("[7] MelSpectrogram 변환 직후")
print("=" * 60)
mel_transform = T.MelSpectrogram(
    sample_rate=config.SAMPLE_RATE,
    n_fft=config.N_FFT,
    hop_length=config.HOP_LENGTH,
    n_mels=config.N_MELS,
    f_min=config.FMIN,
    f_max=config.FMAX,
)
mel_spec = mel_transform(waveform_norm)
print(f"    shape: {mel_spec.shape}")
print(f"    dtype: {mel_spec.dtype}")
print(f"    min: {mel_spec.min().item():.6f}")
print(f"    max: {mel_spec.max().item():.6f}")
print(f"    mean: {mel_spec.mean().item():.6f}")
print(f"    모두 0인가: {(mel_spec == 0).all().item()}")
print(f"    0이 아닌 값: {(mel_spec != 0).sum().item()}")

print("\n" + "=" * 60)
print("[8] AmplitudeToDB 변환 직후")
print("=" * 60)
amplitude_to_db = T.AmplitudeToDB()
log_mel = amplitude_to_db(mel_spec)
print(f"    shape: {log_mel.shape}")
print(f"    min: {log_mel.min().item():.6f}")
print(f"    max: {log_mel.max().item():.6f}")
print(f"    mean: {log_mel.mean().item():.6f}")
print(f"    std: {log_mel.std().item():.6f}")
print(f"    모두 0인가: {(log_mel == 0).all().item()}")
print(f"    inf 있는가: {torch.isinf(log_mel).any().item()}")
print(f"    nan 있는가: {torch.isnan(log_mel).any().item()}")

print("\n" + "=" * 60)
print("[9] 정규화 직후")
print("=" * 60)
mean = log_mel.mean()
std = log_mel.std()
print(f"    정규화 전 mean: {mean.item():.6f}")
print(f"    정규화 전 std: {std.item():.6f}")
log_mel_norm = (log_mel - mean) / (std + 1e-9)
print(f"    정규화 후 min: {log_mel_norm.min().item():.6f}")
print(f"    정규화 후 max: {log_mel_norm.max().item():.6f}")
print(f"    정규화 후 mean: {log_mel_norm.mean().item():.6f}")
print(f"    정규화 후 std: {log_mel_norm.std().item():.6f}")
print(f"    모두 0인가: {(log_mel_norm == 0).all().item()}")

print("\n" + "=" * 60)
print("디버깅 완료")
print("=" * 60)