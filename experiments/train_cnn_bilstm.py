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
    precision_recall_fscore_support, confusion_matrix
)

sys.stdout.reconfigure(encoding='utf-8')

import config
from audio_dataset import AudioEmotionDataset          # 기존 그대로, 무수정
from cnn_bilstm_model import CNNBiLSTMEmotionModel, count_parameters

# ==================== 설정 ====================
# lr/batch/epoch/patience는 기존 프로젝트(train_v2_checkpoint.py) 설정을 그대로 사용.
# gradient clipping(GRAD_CLIP_NORM)만 추가 - 지난 BiLSTM 실험에서 관찰된 validation loss
# 불안정 문제에 대한 안전장치이며, optimizer/lr/batch/epoch 설정 자체는 변경하지 않음.
EXP_NAME = "cnn_bilstm"
SEED = 42
BATCH_SIZE = 32
MAX_EPOCHS = 40
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 7
GRAD_CLIP_NORM = 5.0
RESULTS_DIR = "results"

HISTORY_CSV = os.path.join(RESULTS_DIR, f"{EXP_NAME}_history.csv")
MODEL_PATH = os.path.join(RESULTS_DIR, f"{EXP_NAME}_model.pt")
CKPT_PATH = os.path.join(RESULTS_DIR, f"{EXP_NAME}_checkpoint.pt")

os.makedirs(RESULTS_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ==================== 데이터 로딩 (기존 split/전처리 그대로, 무수정) ====================
print("\n데이터 로딩 중...")
train_dataset = AudioEmotionDataset(config.TRAIN_CSV, augment=True)
val_dataset = AudioEmotionDataset(config.VAL_CSV, augment=False)
# test는 로딩하지 않음 -> 학습 과정에서 절대 사용 못 하게 (데이터 누수/early stopping 오염 방지)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"Train: {len(train_dataset)}개 / Val: {len(val_dataset)}개")

# ==================== Class weight (기존과 동일, 임의 재조정 없음) ====================
with open(config.WEIGHTS_JSON, 'r', encoding='utf-8') as f:
    weights_dict = json.load(f)
class_weights = torch.tensor(
    [weights_dict[emotion] for emotion in config.EMOTIONS],
    dtype=torch.float32
).to(device)
print(f"Class weights 로딩 완료: {class_weights.tolist()}")

# ==================== 모델 ====================
model = CNNBiLSTMEmotionModel(
    num_classes=config.NUM_CLASSES,
    hidden_size=128,
    num_layers=2,
    dropout=0.3,
).to(device)
num_params = count_parameters(model)
print(f"\nCNN feature extractor 출력 채널 수(자동 감지): {model.cnn_out_channels}")
print(f"모델 파라미터 수: {num_params:,}")
print(f"  (참고 - Baseline CNN: 391,370 / 순수 BiLSTM: 678,538)")

criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==================== 체크포인트에서 재개 (있으면) ====================
start_epoch = 1
best_val_macro_f1 = -1.0
epochs_without_improve = 0
history = []
best_val_metrics = None

if os.path.exists(CKPT_PATH):
    print(f"\n체크포인트 발견: {CKPT_PATH} → 이어서 학습합니다.")
    ckpt = torch.load(CKPT_PATH, map_location=device)
    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    start_epoch = ckpt['epoch'] + 1
    best_val_macro_f1 = ckpt['best_val_macro_f1']
    epochs_without_improve = ckpt['epochs_without_improve']
    history = ckpt['history']
    print(f"  -> epoch {start_epoch}부터 재개, 현재 best_val_macro_f1={best_val_macro_f1:.4f}")
else:
    print("\n체크포인트 없음 → 처음부터 시작합니다.")

# ==================== Sanity check (요청 10번: 중간 shape 전부 출력) ====================
if start_epoch == 1:
    print("\n[Sanity Check] 배치 하나로 forward/loss 및 중간 shape 확인...")
    sample_x, sample_y = next(iter(train_loader))
    sample_x, sample_y = sample_x.to(device), sample_y.to(device)
    print(f"  Input: {sample_x.shape}")

    model.verbose = True
    sample_out = model(sample_x)
    model.verbose = False

    sample_loss = criterion(sample_out, sample_y)
    print(f"  Output: {sample_out.shape}")
    print(f"  loss: {sample_loss.item():.4f}")
    assert sample_out.shape[1] == config.NUM_CLASSES, "출력 클래스 수 불일치!"
    assert sample_out.shape == (sample_x.shape[0], config.NUM_CLASSES), "출력 shape 불일치!"
    print("  OK\n")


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
    return {
        'loss': avg_loss,
        'accuracy': accuracy_score(all_labels, all_preds),
        'macro_f1': f1_score(all_labels, all_preds, average='macro', zero_division=0),
        'weighted_f1': f1_score(all_labels, all_preds, average='weighted', zero_division=0),
        'macro_precision': precision_score(all_labels, all_preds, average='macro', zero_division=0),
        'macro_recall': recall_score(all_labels, all_preds, average='macro', zero_division=0),
        'preds': all_preds,
        'labels': all_labels,
    }


# ==================== 학습 루프 ====================
print(f"\n{'='*80}")
print(f"{EXP_NAME} 학습 시작 (epoch {start_epoch}부터)")
print(f"{'='*80}\n")

epoch_times = []
best_epoch = None

for epoch in range(start_epoch, MAX_EPOCHS + 1):
    epoch_start = time.time()

    model.train()
    train_loss = 0.0
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        outputs = model(x)
        loss = criterion(outputs, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
        optimizer.step()
        train_loss += loss.item() * x.size(0)
    train_loss /= len(train_loader.dataset)

    val_metrics = evaluate(model, val_loader, criterion, device)

    epoch_time = time.time() - epoch_start
    epoch_times.append(epoch_time)

    print(f"[Epoch {epoch:02d}] "
          f"train_loss={train_loss:.4f} | val_loss={val_metrics['loss']:.4f} | "
          f"val_acc={val_metrics['accuracy']:.4f} | val_macro_f1={val_metrics['macro_f1']:.4f} | "
          f"val_weighted_f1={val_metrics['weighted_f1']:.4f} | time={epoch_time:.1f}s")

    if len(epoch_times) == 2:
        avg_time = sum(epoch_times) / len(epoch_times)
        remaining = MAX_EPOCHS - epoch
        estimated_remaining = avg_time * remaining
        print(f"\n  >>> 평균 epoch 시간: {avg_time:.1f}s | "
              f"남은 최대 {remaining} epoch 기준 예상 추가 시간: "
              f"약 {estimated_remaining/60:.1f}분 (순수 BiLSTM보다 훨씬 빠를 것으로 예상 — "
              f"CNN이 시간축을 94→11로 줄여준 뒤 LSTM에 넣기 때문)\n")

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

    pd.DataFrame(history).to_csv(HISTORY_CSV, index=False, encoding='utf-8')

    improved = val_metrics['macro_f1'] > best_val_macro_f1
    if improved:
        best_val_macro_f1 = val_metrics['macro_f1']
        epochs_without_improve = 0
        best_epoch = epoch
        torch.save(model.state_dict(), MODEL_PATH)
        best_val_metrics = val_metrics
        print(f"  >>> Best model 갱신! val_macro_f1={best_val_macro_f1:.4f} -> {MODEL_PATH} 저장")
    else:
        epochs_without_improve += 1
        print(f"  >>> 개선 없음 ({epochs_without_improve}/{EARLY_STOPPING_PATIENCE})")

    torch.save({
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epoch': epoch,
        'best_val_macro_f1': best_val_macro_f1,
        'epochs_without_improve': epochs_without_improve,
        'history': history,
    }, CKPT_PATH)

    if epochs_without_improve >= EARLY_STOPPING_PATIENCE:
        print(f"\nEarly stopping! (epoch {epoch}에서 중단)")
        break

# ==================== 최종 결과 (Validation만, Test는 절대 사용하지 않음) ====================
if best_val_metrics is None:
    best_val_metrics = evaluate(model, val_loader, criterion, device)

print(f"\n{'='*80}")
print(f"최종 결과 (Best Model 기준, Validation Set) — {EXP_NAME}")
print(f"{'='*80}")
print(f"Best Epoch: {best_epoch}")
print(f"모델 파라미터 수: {num_params:,}")
print(f"Best Val Macro F1     : {best_val_metrics['macro_f1']:.4f}")
print(f"Val Accuracy          : {best_val_metrics['accuracy']:.4f}")
print(f"Val Weighted F1       : {best_val_metrics['weighted_f1']:.4f}")
print(f"Val Macro Precision   : {best_val_metrics['macro_precision']:.4f}")
print(f"Val Macro Recall      : {best_val_metrics['macro_recall']:.4f}")

print(f"\n--- 참고: 기존 모델들의 Validation Macro F1 ---")
print(f"{'항목':<20}{'Baseline':<12}{'SE-CNN':<12}{'Residual-CNN':<14}{'BiLSTM':<12}{'CNN-BiLSTM':<12}")
print(f"{'Val Macro F1':<20}{0.3324:<12.4f}{0.3335:<12.4f}{0.3355:<14.4f}{0.2766:<12.4f}{best_val_metrics['macro_f1']:<12.4f}")

precisions, recalls, f1s, supports = precision_recall_fscore_support(
    best_val_metrics['labels'], best_val_metrics['preds'],
    labels=list(range(config.NUM_CLASSES)), zero_division=0
)
per_class_df = pd.DataFrame({
    'emotion': config.EMOTIONS,
    'precision': precisions, 'recall': recalls, 'f1': f1s, 'support': supports,
})
per_class_path = os.path.join(RESULTS_DIR, f"{EXP_NAME}_val_per_class.csv")
per_class_df.to_csv(per_class_path, index=False, encoding='utf-8')
print(f"\n클래스별 결과 저장: {per_class_path}")
print(per_class_df.to_string(index=False))

cm = confusion_matrix(best_val_metrics['labels'], best_val_metrics['preds'],
                       labels=list(range(config.NUM_CLASSES)))
cm_df = pd.DataFrame(cm, index=config.EMOTIONS, columns=config.EMOTIONS)
cm_path = os.path.join(RESULTS_DIR, f"{EXP_NAME}_val_confusion_matrix.csv")
cm_df.to_csv(cm_path, encoding='utf-8')
print(f"Confusion matrix 저장: {cm_path}")

print(f"\n(Test set 평가는 아직 수행하지 않았습니다 — evaluate_final_test.py에서 진행)")
