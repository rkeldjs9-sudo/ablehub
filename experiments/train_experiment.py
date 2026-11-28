import os
import sys
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score
import config
from audio_dataset import AudioEmotionDataset
from cnn_model import EmotionCNN, count_parameters
from focal_loss import FocalLoss

sys.stdout.reconfigure(encoding='utf-8')

# 실험 설정
EXPERIMENTS = [
    {
        'name': 'exp1_focal_loss',
        'loss': 'focal',
        'focal_gamma': 2.0,
        'sampler': False,
        'augment': True,
    },
    {
        'name': 'exp2_weighted_sampler',
        'loss': 'weighted_ce',
        'focal_gamma': None,
        'sampler': True,
        'augment': True,
    },
    {
        'name': 'exp3_focal_sampler',
        'loss': 'focal',
        'focal_gamma': 2.0,
        'sampler': True,
        'augment': True,
    },
]

EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5
SEED = 42
OUTPUT_DIR = r"C:\Users\PC_1\Desktop\ablehub-model"

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def get_sampler(dataset):
    labels = [config.EMOTION_TO_IDX[row['emotion']] for _, row in dataset.df.iterrows()]
    class_counts = np.bincount(labels)
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[l] for l in labels]
    sampler = WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float),
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler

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

def run_experiment(exp_config):
    set_seed(SEED)
    name = exp_config['name']
    print(f"\n{'='*60}")
    print(f"실험: {name}")
    print(f"{'='*60}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 데이터셋
    train_dataset = AudioEmotionDataset(config.TRAIN_CSV, augment=exp_config['augment'])
    val_dataset = AudioEmotionDataset(config.VAL_CSV, augment=False)

    # Sampler
    if exp_config['sampler']:
        sampler = get_sampler(train_dataset)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    else:
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)

    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    # Class weights
    with open(config.WEIGHTS_JSON, 'r') as f:
        class_weights_dict = json.load(f)
    weights = torch.tensor(
        [class_weights_dict[e] for e in config.EMOTIONS],
        dtype=torch.float32
    ).to(device)

    # Loss
    if exp_config['loss'] == 'focal':
        criterion = FocalLoss(weight=weights, gamma=exp_config['focal_gamma'])
        print(f"Loss: Focal Loss (gamma={exp_config['focal_gamma']})")
    else:
        criterion = nn.CrossEntropyLoss(weight=weights)
        print(f"Loss: Weighted CrossEntropy")

    print(f"Sampler: {exp_config['sampler']}")
    print(f"Augment: {exp_config['augment']}")

    # 모델
    model = EmotionCNN(num_classes=config.NUM_CLASSES, dropout=0.3).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

    best_val_f1 = 0
    patience_counter = 0
    history = []
    model_path = os.path.join(OUTPUT_DIR, f'{name}_model.pt')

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
            torch.save(model.state_dict(), model_path)
            print(f"  [BEST] 저장 (Val F1: {val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"Early Stopping!")
                break

    hist_path = os.path.join(OUTPUT_DIR, f'{name}_history.csv')
    pd.DataFrame(history).to_csv(hist_path, index=False)
    print(f"히스토리 저장: {hist_path}")
    print(f"Best Val F1: {best_val_f1:.4f}")

    return best_val_f1, model_path

# 전체 실험 실행
all_results = []

for exp in EXPERIMENTS:
    best_f1, model_path = run_experiment(exp)
    all_results.append({
        'experiment': exp['name'],
        'loss': exp['loss'],
        'sampler': exp['sampler'],
        'augment': exp['augment'],
        'best_val_macro_f1': best_f1,
        'model_path': model_path
    })

# 결과 비교 표
print(f"\n{'='*60}")
print("실험 결과 비교")
print(f"{'='*60}")
results_df = pd.DataFrame(all_results)
print(results_df.to_string())

results_path = os.path.join(OUTPUT_DIR, 'experiment_results.csv')
results_df.to_csv(results_path, index=False, encoding='utf-8')
print(f"\n결과 저장: {results_path}")

best_exp = results_df.loc[results_df['best_val_macro_f1'].idxmax()]
print(f"\n최고 실험: {best_exp['experiment']}")
print(f"Best Val Macro F1: {best_exp['best_val_macro_f1']:.4f}")