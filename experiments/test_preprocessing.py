# test_preprocessing.py
import sys
import torch
import torchaudio
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import config
from audio_dataset import AudioEmotionDataset

sys.stdout.reconfigure(encoding='utf-8')

print("=" * 60)
print("전처리 파이프라인 테스트")
print("=" * 60)

# 데이터셋 로딩
dataset = AudioEmotionDataset(config.TRAIN_CSV, augment=False)
print(f"Train 데이터셋: {len(dataset)}개")

# 샘플 5개 테스트
print("\n" + "=" * 60)
print("샘플 5개 전처리 테스트")
print("=" * 60)

for i in range(5):
    log_mel, label = dataset[i]
    emotion = config.IDX_TO_EMOTION[label]
    print(f"\n[샘플 {i+1}]")
    print(f"  감정: {emotion}")
    print(f"  Mel Spectrogram shape: {log_mel.shape}")
    print(f"  Min: {log_mel.min():.3f}")
    print(f"  Max: {log_mel.max():.3f}")
    print(f"  Mean: {log_mel.mean():.3f}")
    print(f"  Std: {log_mel.std():.3f}")

# Mel Spectrogram 시각화 저장
print("\n" + "=" * 60)
print("Mel Spectrogram 시각화 저장")
print("=" * 60)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
axes = axes.flatten()

emotions_seen = {}
idx = 0
for i in range(len(dataset)):
    if idx >= 6:
        break
    log_mel, label = dataset[i]
    emotion = config.IDX_TO_EMOTION[label]
    if emotion in emotions_seen:
        continue
    emotions_seen[emotion] = True
    ax = axes[idx]
    ax.imshow(log_mel.squeeze().numpy(), aspect='auto', origin='lower', cmap='viridis')
    ax.set_title(f'{emotion}')
    ax.set_xlabel('Time')
    ax.set_ylabel('Mel Frequency')
    idx += 1

plt.tight_layout()
save_path = r"C:\Users\PC_1\Desktop\ablehub-model\mel_samples.png"
plt.savefig(save_path)
print(f"저장 완료: {save_path}")

# DataLoader 테스트
print("\n" + "=" * 60)
print("DataLoader 배치 테스트")
print("=" * 60)
from audio_dataset import get_dataloaders
train_loader, val_loader, test_loader = get_dataloaders(batch_size=8)

batch_mel, batch_labels = next(iter(train_loader))
print(f"배치 shape: {batch_mel.shape}")
print(f"레이블 shape: {batch_labels.shape}")
print(f"레이블 예시: {[config.IDX_TO_EMOTION[l.item()] for l in batch_labels]}")

print("\n전처리 파이프라인 테스트 완료!")