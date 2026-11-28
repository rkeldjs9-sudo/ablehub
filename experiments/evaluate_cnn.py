import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import config
from audio_dataset import AudioEmotionDataset
from cnn_model import EmotionCNN

sys.stdout.reconfigure(encoding='utf-8')

OUTPUT_DIR = r"C:\Users\PC_1\Desktop\ablehub-model"
MODEL_PATH = os.path.join(OUTPUT_DIR, 'best_cnn_model.pt')
BATCH_SIZE = 32

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("=" * 60)
print("CNN 모델 평가")
print("=" * 60)
print(f"Device: {device}")

# 모델 로딩
model = EmotionCNN(num_classes=config.NUM_CLASSES, dropout=0.3).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print(f"모델 로딩 완료: {MODEL_PATH}")

# Test 데이터 로딩
test_dataset = AudioEmotionDataset(config.TEST_CSV, augment=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
print(f"Test 데이터: {len(test_dataset)}개")

# Class weights
with open(config.WEIGHTS_JSON, 'r') as f:
    class_weights_dict = json.load(f)
weights = torch.tensor(
    [class_weights_dict[e] for e in config.EMOTIONS],
    dtype=torch.float32
).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)

# 평가
all_preds = []
all_labels = []
total_loss = 0
total = 0

with torch.no_grad():
    for batch_mel, batch_labels in test_loader:
        batch_mel = batch_mel.to(device)
        batch_labels = batch_labels.to(device)
        outputs = model(batch_mel)
        loss = criterion(outputs, batch_labels)
        total_loss += loss.item() * batch_mel.size(0)
        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(batch_labels.cpu().numpy())
        total += batch_mel.size(0)

# 지표 계산
test_loss = total_loss / total
accuracy = accuracy_score(all_labels, all_preds)
macro_precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
macro_recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

print("\n" + "=" * 60)
print("Test 평가 결과")
print("=" * 60)
print(f"Test Loss:        {test_loss:.4f}")
print(f"Accuracy:         {accuracy:.4f}")
print(f"Macro Precision:  {macro_precision:.4f}")
print(f"Macro Recall:     {macro_recall:.4f}")
print(f"Macro F1:         {macro_f1:.4f}")
print(f"Weighted F1:      {weighted_f1:.4f}")

# 클래스별 결과
print("\n" + "=" * 60)
print("클래스별 결과")
print("=" * 60)
report = classification_report(
    all_labels, all_preds,
    target_names=config.EMOTIONS,
    zero_division=0,
    output_dict=True
)
report_df = pd.DataFrame(report).transpose()
print(report_df.to_string())

report_path = os.path.join(OUTPUT_DIR, 'classification_report.csv')
report_df.to_csv(report_path, encoding='utf-8')
print(f"\n클래스별 결과 저장: {report_path}")

# 결과 요약 저장
summary = {
    'test_loss': test_loss,
    'accuracy': accuracy,
    'macro_precision': macro_precision,
    'macro_recall': macro_recall,
    'macro_f1': macro_f1,
    'weighted_f1': weighted_f1
}
summary_path = os.path.join(OUTPUT_DIR, 'test_summary.json')
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)
print(f"결과 요약 저장: {summary_path}")

# Confusion Matrix
print("\n" + "=" * 60)
print("Confusion Matrix 생성")
print("=" * 60)
cm = confusion_matrix(all_labels, all_preds)
cm_df = pd.DataFrame(cm, index=config.EMOTIONS, columns=config.EMOTIONS)
cm_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.csv')
cm_df.to_csv(cm_path, encoding='utf-8')
print(f"Confusion Matrix CSV 저장: {cm_path}")

plt.figure(figsize=(12, 10))
sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues',
            xticklabels=config.EMOTIONS, yticklabels=config.EMOTIONS)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
cm_img_path = os.path.join(OUTPUT_DIR, 'confusion_matrix.png')
plt.savefig(cm_img_path, dpi=150)
print(f"Confusion Matrix 이미지 저장: {cm_img_path}")

print("\n평가 완료!")