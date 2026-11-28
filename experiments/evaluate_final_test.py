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
from audio_dataset import AudioEmotionDataset               # baseline
from cnn_model import EmotionCNN                             # baseline
from models_v2 import SEEmotionCNN, ResidualEmotionCNN, count_parameters
from bilstm_model import BiLSTMEmotionModel                  # 신규 추가
from cnn_bilstm_model import CNNBiLSTMEmotionModel            # 이번에 추가

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# ==================== Test 데이터 (한 번만 로딩, 모든 모델이 동일하게 사용) ====================
print("Test 데이터 로딩 중...")
test_dataset = AudioEmotionDataset(config.TEST_CSV, augment=False)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)
print(f"Test: {len(test_dataset)}개\n")

# ==================== 평가 대상 모델 정의 ====================
# (표시 이름, 모델 클래스, 생성자 kwargs, 체크포인트 경로)
MODEL_SPECS = [
    ("Baseline",     EmotionCNN,          {"num_classes": config.NUM_CLASSES, "dropout": 0.3},
     "best_cnn_model.pt"),  # 루트 폴더에 위치
    ("SE-CNN",       SEEmotionCNN,        {"num_classes": config.NUM_CLASSES, "dropout": 0.3},
     os.path.join(RESULTS_DIR, "exp5_se_model.pt")),
    ("Residual-CNN", ResidualEmotionCNN,  {"num_classes": config.NUM_CLASSES, "dropout": 0.3},
     os.path.join(RESULTS_DIR, "exp6_residual_model.pt")),
    # ---- 이번에 추가된 항목 ----
    ("BiLSTM",       BiLSTMEmotionModel,  {"num_classes": config.NUM_CLASSES, "input_size": 128,
                                            "hidden_size": 128, "num_layers": 2, "dropout": 0.3},
     os.path.join(RESULTS_DIR, "bilstm_model.pt")),
    # ---- 이번에 추가된 항목 ----
    ("CNN-BiLSTM",   CNNBiLSTMEmotionModel, {"num_classes": config.NUM_CLASSES, "hidden_size": 128,
                                              "num_layers": 2, "dropout": 0.3},
     os.path.join(RESULTS_DIR, "cnn_bilstm_model.pt")),
]


def evaluate_on_test(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            outputs = model(x)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
    return all_preds, all_labels


summary_rows = []
per_class_all = []

for model_name, ModelClass, kwargs, ckpt_path in MODEL_SPECS:
    print(f"{'='*80}")
    print(f"평가 중: {model_name}  ({ckpt_path})")
    print(f"{'='*80}")

    if not os.path.exists(ckpt_path):
        print(f"  [SKIP] 체크포인트 파일을 찾을 수 없습니다: {ckpt_path}\n")
        continue

    model = ModelClass(**kwargs).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  파라미터 수: {num_params:,}")

    preds, labels = evaluate_on_test(model, test_loader, device)

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average='macro', zero_division=0)
    weighted_f1 = f1_score(labels, preds, average='weighted', zero_division=0)
    macro_precision = precision_score(labels, preds, average='macro', zero_division=0)
    macro_recall = recall_score(labels, preds, average='macro', zero_division=0)

    print(f"  Test Accuracy       : {acc:.4f}")
    print(f"  Test Macro F1        : {macro_f1:.4f}")
    print(f"  Test Weighted F1      : {weighted_f1:.4f}")
    print(f"  Test Macro Precision  : {macro_precision:.4f}")
    print(f"  Test Macro Recall     : {macro_recall:.4f}\n")

    summary_rows.append({
        'model': model_name,
        'num_params': num_params,
        'test_accuracy': acc,
        'test_macro_precision': macro_precision,
        'test_macro_recall': macro_recall,
        'test_macro_f1': macro_f1,
        'test_weighted_f1': weighted_f1,
    })

    # ---- 클래스별 precision/recall/f1 ----
    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        labels, preds, labels=list(range(config.NUM_CLASSES)), zero_division=0
    )
    per_class_df = pd.DataFrame({
        'model': model_name,
        'emotion': config.EMOTIONS,
        'precision': precisions,
        'recall': recalls,
        'f1': f1s,
        'support': supports,
    })
    per_class_all.append(per_class_df)

    per_class_path = os.path.join(RESULTS_DIR, f"final_test_{model_name.lower().replace('-', '_')}_per_class.csv")
    per_class_df.to_csv(per_class_path, index=False, encoding='utf-8')
    print(f"  클래스별 결과 저장: {per_class_path}")

    # ---- Confusion Matrix ----
    cm = confusion_matrix(labels, preds, labels=list(range(config.NUM_CLASSES)))
    cm_df = pd.DataFrame(cm, index=config.EMOTIONS, columns=config.EMOTIONS)
    cm_path = os.path.join(RESULTS_DIR, f"final_test_{model_name.lower().replace('-', '_')}_confusion_matrix.csv")
    cm_df.to_csv(cm_path, encoding='utf-8')
    print(f"  Confusion matrix 저장: {cm_path}\n")

# ==================== 통합 비교표 저장 ====================
summary_df = pd.DataFrame(summary_rows)
summary_path = os.path.join(RESULTS_DIR, "final_test_comparison.csv")
summary_df.to_csv(summary_path, index=False, encoding='utf-8')

per_class_combined_df = pd.concat(per_class_all, ignore_index=True)
per_class_combined_path = os.path.join(RESULTS_DIR, "final_test_per_class_all_models.csv")
per_class_combined_df.to_csv(per_class_combined_path, index=False, encoding='utf-8')

print(f"{'='*80}")
print("최종 비교표 (Test Set)")
print(f"{'='*80}")
print(f"{'Model':<15}{'Test Accuracy':<16}{'Test Macro F1':<16}{'Test Weighted F1':<18}")
for row in summary_rows:
    print(f"{row['model']:<15}{row['test_accuracy']:<16.4f}{row['test_macro_f1']:<16.4f}{row['test_weighted_f1']:<18.4f}")

print(f"\n통합 비교표 저장: {summary_path}")
print(f"클래스별 통합 결과 저장: {per_class_combined_path}")
print("\n(이 스크립트는 저장된 checkpoint만 불러와 평가했으며, 어떤 모델도 재학습하지 않았습니다.)")