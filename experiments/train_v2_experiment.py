import os
import sys
import json
import time
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    precision_recall_fscore_support
)

sys.stdout.reconfigure(encoding='utf-8')

import config
from audio_dataset import AudioEmotionDataset  # 기존 그대로 재사용
from models_v2 import SEEmotionCNN, count_parameters

# ==================== 설정 ====================
SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 40
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 7
RESULTS_DIR = "results"
HISTORY_CSV = os.path.join(RESULTS_DIR, "exp5_se_history.csv")
MODEL_PATH = os.path.join(RESULTS_DIR, "exp5_se_model.pt")

os.makedirs(RESULTS_DIR, exist_ok=True)

# ==================== 재현성 ====================
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ==================== 데이터 로딩 (기존 split/전처리 그대로) ====================
print("\n데이터 로딩 중...")
train_dataset = AudioEmotionDataset(config.TRAIN_CSV, augment=True)
val_dataset = AudioEmotionDataset(config.VAL_CSV, augment=False)
# test는 여기서 아예 로딩하지 않음 -> 실수로도 사용 못 하게

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

print(f"Train: {len(train_dataset)}개 / Val: {len(val_dataset)}개")

# ==================== Class weight 로딩 (Baseline과 동일 조건) ====================
with open(config.WEIGHTS_JSON, 'r', encoding='utf-8') as f:
    weights_dict = json.load(f)

class_weights = torch.tensor(
    [weights_dict[emotion] for emotion in config.EMOTIONS],
    dtype=torch.float32
).to(device)

print(f"Class weights 로딩 완료: {class_weights.tolist()}")

# ==================== 모델 ====================
model = SEEmotionCNN(num_classes=config.NUM_CLASSES, dropout=0.3).to(device)
num_params = count_parameters(model)
print(f"\n모델 파라미터 수: {num_params:,}")

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==================== Sanity check: 실제 batch 하나로 정상 동작 확인 ====================
print("\n[Sanity Check] 배치 하나로 forward/loss 확인...")
sample_x, sample_y = next(iter(train_loader))
sample_x, sample_y = sample_x.to(device), sample_y.to(device)
sample_out = model(sample_x)
sample_loss = criterion(sample_out, sample_y)
print(f"  input shape: {sample_x.shape}")
print(f"  output shape: {sample_out.shape}")
print(f"  loss: {sample_loss.item():.4f}")
assert sample_out.shape[1] == config.NUM_CLASSES, "출력 클래스 수 불일치!"
print("  OK\n")


# ==================== 평가 함수 (Validation 전용) ====================
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            loss = criterion(outputs, y)
            total_loss += loss.item() * x.size(0)

            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    acc = accuracy_score(all_labels, all_preds)
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    macro_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    macro_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)

    return {
        'loss': avg_loss,
        'accuracy': acc,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'preds': all_preds,
        'labels': all_labels,
    }


# ==================== 학습 루프 ====================
history = []
best_val_macro_f1 = -1.0
epochs_without_improve = 0
epoch_times = []

print(f"\n{'='*80}")
print("SE-CNN 학습 시작 (exp5_se)")
print(f"{'='*80}\n")

for epoch in range(1, MAX_EPOCHS + 1):
    epoch_start = time.time()

    # ---- Train ----
    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * x.size(0)
    train_loss /= len(train_loader.dataset)

    # ---- Validation ----
    val_metrics = evaluate(model, val_loader, criterion, device)

    epoch_time = time.time() - epoch_start
    epoch_times.append(epoch_time)

    print(f"[Epoch {epoch:02d}] "
          f"train_loss={train_loss:.4f} | "
          f"val_loss={val_metrics['loss']:.4f} | "
          f"val_acc={val_metrics['accuracy']:.4f} | "
          f"val_macro_f1={val_metrics['macro_f1']:.4f} | "
          f"val_weighted_f1={val_metrics['weighted_f1']:.4f} | "
          f"time={epoch_time:.1f}s")

    # ---- Epoch 1~2 종료 후 예상 전체 학습 시간 출력 ----
    if epoch == 2:
        avg_time = sum(epoch_times) / len(epoch_times)
        estimated_total = avg_time * MAX_EPOCHS
        print(f"\n  >>> 평균 epoch 시간: {avg_time:.1f}s | "
              f"최대 {MAX_EPOCHS} epoch 기준 예상 전체 시간: "
              f"약 {estimated_total/60:.1f}분 ({estimated_total/3600:.2f}시간) "
              f"(Early stopping으로 더 짧아질 수 있음)\n")

    # ---- History 기록 ----
    history.append({
        'epoch': epoch,
        'train_loss': train_loss,
        'val_loss': val_metrics['loss'],
        'val_accuracy': val_metrics['accuracy'],
        'val_macro_f1': val_metrics['macro_f1'],
        'val_weighted_f1': val_metrics['weighted_f1'],
        'val_macro_precision': val_metrics['macro_precision'],
        'val_macro_recall': val_metrics['macro_recall'],
        'epoch_time_sec': epoch_time,
    })

    # ---- Best model 저장 (Validation Macro F1 기준) ----
    if val_metrics['macro_f1'] > best_val_macro_f1:
        best_val_macro_f1 = val_metrics['macro_f1']
        epochs_without_improve = 0
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"  >>> Best model 갱신! val_macro_f1={best_val_macro_f1:.4f} -> {MODEL_PATH} 저장")
        best_val_metrics = val_metrics  # 마지막 best 시점의 상세 결과 보관
    else:
        epochs_without_improve += 1
        print(f"  >>> 개선 없음 ({epochs_without_improve}/{EARLY_STOPPING_PATIENCE})")

    # ---- Early Stopping ----
    if epochs_without_improve >= EARLY_STOPPING_PATIENCE:
        print(f"\nEarly stopping! (epoch {epoch}에서 중단, "
              f"{EARLY_STOPPING_PATIENCE} epoch 연속 개선 없음)")
        break

# ==================== History CSV 저장 ====================
history_df = pd.DataFrame(history)
history_df.to_csv(HISTORY_CSV, index=False, encoding='utf-8')
print(f"\nHistory 저장 완료: {HISTORY_CSV}")

# ==================== 최종 결과 출력 (Validation만, Test는 절대 사용 안 함) ====================
print(f"\n{'='*80}")
print("최종 결과 (Best Model 기준, Validation Set)")
print(f"{'='*80}")
print(f"모델 파라미터 수: {num_params:,}")
print(f"Best Val Macro F1     : {best_val_metrics['macro_f1']:.4f}")
print(f"Val Accuracy          : {best_val_metrics['accuracy']:.4f}")
print(f"Val Weighted F1       : {best_val_metrics['weighted_f1']:.4f}")
print(f"Val Macro Precision   : {best_val_metrics['macro_precision']:.4f}")
print(f"Val Macro Recall      : {best_val_metrics['macro_recall']:.4f}")

print(f"\n--- Baseline과 비교 ---")
print(f"{'항목':<20}{'Baseline':<12}{'SE-CNN':<12}")
print(f"{'Val Macro F1':<20}{0.3324:<12.4f}{best_val_metrics['macro_f1']:<12.4f}")

# ---- 클래스별 precision/recall/f1 (Validation 기준) ----
precisions, recalls, f1s, supports = precision_recall_fscore_support(
    best_val_metrics['labels'], best_val_metrics['preds'],
    labels=list(range(config.NUM_CLASSES)), zero_division=0
)
per_class_df = pd.DataFrame({
    'emotion': config.EMOTIONS,
    'precision': precisions,
    'recall': recalls,
    'f1': f1s,
    'support': supports,
})
per_class_path = os.path.join(RESULTS_DIR, "exp5_se_val_per_class.csv")
per_class_df.to_csv(per_class_path, index=False, encoding='utf-8')
print(f"\n클래스별 결과 저장: {per_class_path}")
print(per_class_df.to_string(index=False))

# ---- Confusion Matrix (Validation 기준) ----
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(best_val_metrics['labels'], best_val_metrics['preds'],
                       labels=list(range(config.NUM_CLASSES)))
cm_df = pd.DataFrame(cm, index=config.EMOTIONS, columns=config.EMOTIONS)
cm_path = os.path.join(RESULTS_DIR, "exp5_se_val_confusion_matrix.csv")
cm_df.to_csv(cm_path, encoding='utf-8')
print(f"Confusion matrix 저장: {cm_path}")

print(f"\n(Test set 평가는 아직 수행하지 않았습니다 — 세 실험 다 끝난 뒤 최종 모델 선정 시에만 진행)")