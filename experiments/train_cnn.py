import os
import sys
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
import config
from audio_dataset import AudioEmotionDataset
from cnn_model import EmotionCNN, count_parameters

sys.stdout.reconfigure(encoding='utf-8')

# 설정
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5
USE_AUGMENTATION = True
SEED = 42
OUTPUT_DIR = r"C:\Users\PC_1\Desktop\ablehub-model"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("=" * 60)
print("에이블허브 감정 분류 CNN 학습")
print("=" * 60)
print(f"Device: {device}")
print(f"Epochs: {EPOCHS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Augmentation: {USE_AUGMENTATION}")
print(f"Early stopping patience: {EARLY_STOPPING_PATIENCE}")

# 데이터 로딩
print("\n데이터셋 로딩 중...")
train_dataset = AudioEmotionDataset(config.TRAIN_CSV, augment=USE_AUGMENTATION)
val_dataset = AudioEmotionDataset(config.VAL_CSV, augment=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train: {len(train_dataset)}개")
print(f"Validation: {len(val_dataset)}개")

# Class weights 로딩
weights_path = config.WEIGHTS_JSON
with open(weights_path, 'r') as f:
    class_weights_dict = json.load(f)

weights = torch.tensor(
    [class_weights_dict[e] for e in config.EMOTIONS],
    dtype=torch.float32
).to(device)
print(f"\nClass weights 로딩 완료")

# 모델 생성
model = EmotionCNN(num_classes=config.NUM_CLASSES, dropout=0.3).to(device)
print(f"\n모델 파라미터 수: {count_parameters(model):,}")
print(model)

# 손실 함수 / 옵티마이저
criterion = nn.CrossEntropyLoss(weight=weights)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

# Sanity check
print("\n" + "=" * 60)
print("Sanity Check")
print("=" * 60)
sample_batch, sample_labels = next(iter(train_loader))
sample_batch = sample_batch.to(device)
sample_labels = sample_labels.to(device)
print(f"Input shape: {sample_batch.shape}")
with torch.no_grad():
    sample_output = model(sample_batch)
print(f"Output shape: {sample_output.shape}")
sample_loss = criterion(sample_output, sample_labels)
print(f"Loss: {sample_loss.item():.4f}")
print("Sanity Check 통과!")

# 학습 함수
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch_mel, batch_labels in loader:
        batch_mel = batch_mel.to(device)
        batch_labels = batch_labels.to(device)

        optimizer.zero_grad()
        outputs = model(batch_mel)
        loss = criterion(outputs, batch_labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_mel.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(batch_labels).sum().item()
        total += batch_mel.size(0)

    return total_loss / total, correct / total

def val_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_mel, batch_labels in loader:
            batch_mel = batch_mel.to(device)
            batch_labels = batch_labels.to(device)

            outputs = model(batch_mel)
            loss = criterion(outputs, batch_labels)

            total_loss += loss.item() * batch_mel.size(0)
            _, predicted = outputs.max(1)
            correct += predicted.eq(batch_labels).sum().item()
            total += batch_mel.size(0)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())

    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    return total_loss / total, correct / total, macro_f1

# 학습 루프
print("\n" + "=" * 60)
print("학습 시작")
print("=" * 60)

best_val_f1 = 0
patience_counter = 0
history = []
best_model_path = os.path.join(OUTPUT_DIR, 'best_cnn_model.pt')

for epoch in range(1, EPOCHS + 1):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc, val_f1 = val_epoch(model, val_loader, criterion, device)
    scheduler.step(val_f1)

    history.append({
        'epoch': epoch,
        'train_loss': round(train_loss, 4),
        'train_accuracy': round(train_acc, 4),
        'val_loss': round(val_loss, 4),
        'val_accuracy': round(val_acc, 4),
        'val_macro_f1': round(val_f1, 4)
    })

    print(f"Epoch {epoch:3d}/{EPOCHS} | "
          f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
          f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} F1: {val_f1:.4f}")

    if val_f1 > best_val_f1:
        best_val_f1 = val_f1
        patience_counter = 0
        torch.save(model.state_dict(), best_model_path)
        print(f"  [BEST] 모델 저장 (Val F1: {val_f1:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\nEarly Stopping! ({EARLY_STOPPING_PATIENCE}에포크 동안 개선 없음)")
            break

# 학습 히스토리 저장
history_path = os.path.join(OUTPUT_DIR, 'training_history.csv')
pd.DataFrame(history).to_csv(history_path, index=False)
print(f"\n학습 히스토리 저장: {history_path}")
print(f"Best Val F1: {best_val_f1:.4f}")
print("학습 완료!")