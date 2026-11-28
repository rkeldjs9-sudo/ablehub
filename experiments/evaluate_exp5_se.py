import os
import sys
import json
import torch
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    precision_recall_fscore_support, confusion_matrix
)

sys.stdout.reconfigure(encoding='utf-8')

import config
from audio_dataset import AudioEmotionDataset
from models_v2 import SEEmotionCNN, count_parameters

RESULTS_DIR = "results"
MODEL_PATH = os.path.join(RESULTS_DIR, "exp5_se_model.pt")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ==================== 모델 로딩 ====================
model = SEEmotionCNN(num_classes=config.NUM_CLASSES, dropout=0.3).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

num_params = count_parameters(model)
print(f"모델 파라미터 수: {num_params:,}")

# ==================== Validation 데이터 (Test는 로딩조차 안 함) ====================
val_dataset = AudioEmotionDataset(config.VAL_CSV, augment=False)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
print(f"Validation: {len(val_dataset)}개")

# ==================== 평가 ====================
all_preds, all_labels = [], []
with torch.no_grad():
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        outputs = model(x)
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y.cpu().numpy())

acc = accuracy_score(all_labels, all_preds)
macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
macro_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
macro_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)

print(f"\n{'='*80}")
print("exp5_se 모델 - Validation 결과 (재학습 없이, 저장된 모델 그대로 평가)")
print(f"{'='*80}")
print(f"Val Accuracy        : {acc:.4f}")
print(f"Val Macro F1         : {macro_f1:.4f}")
print(f"Val Weighted F1       : {weighted_f1:.4f}")
print(f"Val Macro Precision   : {macro_precision:.4f}")
print(f"Val Macro Recall      : {macro_recall:.4f}")

print(f"\n--- Baseline과 비교 ---")
print(f"{'항목':<20}{'Baseline':<12}{'SE-CNN':<12}")
print(f"{'Val Macro F1':<20}{0.3324:<12.4f}{macro_f1:<12.4f}")

# ==================== 클래스별 결과 저장 ====================
precisions, recalls, f1s, supports = precision_recall_fscore_support(
    all_labels, all_preds, labels=list(range(config.NUM_CLASSES)), zero_division=0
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

# ==================== Confusion Matrix 저장 ====================
cm = confusion_matrix(all_labels, all_preds, labels=list(range(config.NUM_CLASSES)))
cm_df = pd.DataFrame(cm, index=config.EMOTIONS, columns=config.EMOTIONS)
cm_path = os.path.join(RESULTS_DIR, "exp5_se_val_confusion_matrix.csv")
cm_df.to_csv(cm_path, encoding='utf-8')
print(f"Confusion matrix 저장: {cm_path}")

print(f"\n(Test set 평가는 아직 수행하지 않았습니다)")