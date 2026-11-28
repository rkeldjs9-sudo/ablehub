import os
import sys
import torch
import librosa
import numpy as np
import torchaudio.transforms as T
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
import config
from audio_dataset import AudioEmotionDataset

print("=" * 60)
print("Dataset/DataLoader 디버깅")
print("=" * 60)

dataset = AudioEmotionDataset(config.TRAIN_CSV, augment=False)
print(f"\nDataset 크기: {len(dataset)}")

print("\n" + "=" * 60)
print("dataset[0] 직접 호출")
print("=" * 60)
item = dataset[0]
print(f"반환 타입: {type(item)}")
print(f"반환 길이: {len(item)}")

feature, label = item
print(f"\n[feature]")
print(f"  type: {type(feature)}")
print(f"  shape: {feature.shape}")
print(f"  dtype: {feature.dtype}")
print(f"  min: {feature.min().item():.6f}")
print(f"  max: {feature.max().item():.6f}")
print(f"  mean: {feature.mean().item():.6f}")
print(f"  std: {feature.std().item():.6f}")
print(f"  모두 0인가: {(feature == 0).all().item()}")

print(f"\n[label]")
print(f"  type: {type(label)}")
print(f"  value: {label}")
print(f"  emotion: {config.IDX_TO_EMOTION.get(label if isinstance(label, int) else label.item())}")

print("\n" + "=" * 60)
print("__getitem__ 내부 수동 실행")
print("=" * 60)
df = pd.read_csv(config.TRAIN_CSV)
row = df.iloc[0]
audio_path = row['audio_path']
emotion = row['emotion']
print(f"audio_path: {audio_path}")
print(f"emotion: {emotion}")

audio_np, sr = librosa.load(audio_path, sr=None, mono=False)
waveform = torch.from_numpy(audio_np).float()
if waveform.dim() == 1:
    waveform = waveform.unsqueeze(0)
if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)
if sr != config.SAMPLE_RATE:
    resampler = T.Resample(orig_freq=sr, new_freq=config.SAMPLE_RATE)
    waveform = resampler(waveform)

print(f"\n수동 load 후:")
print(f"  shape: {waveform.shape}")
print(f"  min: {waveform.min().item():.6f}")
print(f"  max: {waveform.max().item():.6f}")
print(f"  abs mean: {waveform.abs().mean().item():.6f}")

max_samples = int(config.MAX_DURATION * config.SAMPLE_RATE)
min_samples = int(config.MIN_DURATION * config.SAMPLE_RATE)
length = waveform.shape[1]
if length < min_samples:
    waveform = torch.nn.functional.pad(waveform, (0, min_samples - length))
if waveform.shape[1] > max_samples:
    waveform = waveform[:, :max_samples]
if waveform.shape[1] < max_samples:
    waveform = torch.nn.functional.pad(waveform, (0, max_samples - waveform.shape[1]))

print(f"\n수동 normalize_length 후:")
print(f"  shape: {waveform.shape}")
print(f"  abs mean: {waveform.abs().mean().item():.6f}")

mel_transform = T.MelSpectrogram(
    sample_rate=config.SAMPLE_RATE,
    n_fft=config.N_FFT,
    hop_length=config.HOP_LENGTH,
    n_mels=config.N_MELS,
    f_min=config.FMIN,
    f_max=config.FMAX,
)
amplitude_to_db = T.AmplitudeToDB()
mel_spec = mel_transform(waveform)
log_mel = amplitude_to_db(mel_spec)
mean = log_mel.mean()
std = log_mel.std()
log_mel_norm = (log_mel - mean) / (std + 1e-9)

print(f"\n수동 mel 변환 후:")
print(f"  shape: {log_mel_norm.shape}")
print(f"  min: {log_mel_norm.min().item():.6f}")
print(f"  max: {log_mel_norm.max().item():.6f}")
print(f"  mean: {log_mel_norm.mean().item():.6f}")
print(f"  std: {log_mel_norm.std().item():.6f}")
print(f"  모두 0인가: {(log_mel_norm == 0).all().item()}")

print(f"\nDataset 반환값과 수동 계산 동일한가:")
print(f"  allclose: {torch.allclose(feature, log_mel_norm)}")

print("\n" + "=" * 60)
print("dataset.load_audio() 직접 호출")
print("=" * 60)
waveform_result, sr_result = dataset.load_audio(audio_path)
if waveform_result is not None:
    print(f"  shape: {waveform_result.shape}")
    print(f"  sr: {sr_result}")
    print(f"  min: {waveform_result.min().item():.6f}")
    print(f"  max: {waveform_result.max().item():.6f}")
    print(f"  abs mean: {waveform_result.abs().mean().item():.6f}")
    print(f"  모두 0인가: {(waveform_result == 0).all().item()}")
else:
    print("  [ERROR] load_audio() 가 None 반환!")

print("\n" + "=" * 60)
print("DataLoader 배치 확인")
print("=" * 60)
from torch.utils.data import DataLoader
loader = DataLoader(dataset, batch_size=4, shuffle=False)
batch_mel, batch_labels = next(iter(loader))
print(f"batch shape: {batch_mel.shape}")
print(f"batch dtype: {batch_mel.dtype}")
print(f"batch min: {batch_mel.min().item():.6f}")
print(f"batch max: {batch_mel.max().item():.6f}")
print(f"batch mean: {batch_mel.mean().item():.6f}")
print(f"batch std: {batch_mel.std().item():.6f}")
print(f"batch 모두 0인가: {(batch_mel == 0).all().item()}")
print(f"labels: {batch_labels}")
print(f"emotions: {[config.IDX_TO_EMOTION[l.item()] for l in batch_labels]}")

print("\n" + "=" * 60)
print("디버깅 완료")
print("=" * 60)