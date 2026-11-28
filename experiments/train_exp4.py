import os
import sys
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score,
    recall_score, confusion_matrix, classification_report
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import librosa
import torchaudio.transforms as T
import config
from cnn_model import EmotionCNN, count_parameters

sys.stdout.reconfigure(encoding='utf-8')

# 설정
EXP_NAME = 'exp4_specaugment'
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 5
SEED = 42
OUTPUT_DIR = r"C:\Users\PC_1\Desktop\ablehub-model"

# SpecAugment 파라미터 (보수적 설정)
TIME_MASK_PARAM = 10      # 최대 마스킹 시간 프레임 수
FREQ_MASK_PARAM = 15      # 최대 마스킹 주파수 bin 수
NUM_TIME_MASKS = 1        # 시간 마스크 적용 횟수
NUM_FREQ_MASKS = 1        # 주파수 마스크 적용 횟수

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 60)
print(f"실험: {EXP_NAME}")
print("=" * 60)
print(f"Device: {device}")
print(f"SpecAugment: Time Mask={TIME_MASK_PARAM} Freq Mask={FREQ_MASK_PARAM}")


class SpecAugmentDataset(Dataset):
    def __init__(self, csv_path, augment=False, spec_augment=False):
        import pandas as pd
        self.df = pd.read_csv(csv_path)
        valid_mask = self.df['audio_path'].apply(os.path.exists)
        self.df = self.df[valid_mask].reset_index(drop=True)
        self.augment = augment
        self.spec_augment = spec_augment

        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.SAMPLE_RATE,
            n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH,
            n_mels=config.N_MELS,
            f_min=config.FMIN,
            f_max=config.FMAX,
        )
        self.amplitude_to_db = T.AmplitudeToDB()

        # SpecAugment transforms
        self.time_masking = T.TimeMasking(time_mask_param=TIME_MASK_PARAM)
        self.freq_masking = T.FrequencyMasking(freq_mask_param=FREQ_MASK_PARAM)

        print(f"Dataset: {len(self.df)}개 (augment={augment}, spec_augment={spec_augment})")

    def __len__(self):
        return len(self.df)

    def load_audio(self, audio_path):
        try:
            audio_np, sr = librosa.load(audio_path, sr=None, mono=False)
        except Exception as e:
            print(f"[ERROR] {audio_path}: {e}")
            return None, None
        waveform = torch.from_numpy(audio_np).float()
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sr != config.SAMPLE_RATE:
            resampler = T.Resample(orig_freq=sr, new_freq=config.SAMPLE_RATE)
            waveform = resampler(waveform)
        return waveform, config.SAMPLE_RATE

    def normalize_length(self, waveform):
        max_samples = int(config.MAX_DURATION * config.SAMPLE_RATE)
        min_samples = int(config.MIN_DURATION * config.SAMPLE_RATE)
        if waveform.shape[1] < min_samples:
            waveform = torch.nn.functional.pad(waveform, (0, min_samples - waveform.shape[1]))
        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]
        if waveform.shape[1] < max_samples:
            waveform = torch.nn.functional.pad(waveform, (0, max_samples - waveform.shape[1]))
        return waveform

    def augment_waveform(self, waveform):
        if np.random.random() < 0.5:
            shift = np.random.randint(-1600, 1600)
            waveform = torch.roll(waveform, shift, dims=1)
        if np.random.random() < 0.3:
            noise = torch.randn_like(waveform) * 0.005
            waveform = waveform + noise
        return waveform

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = row['audio_path']
        emotion = row['emotion']
        label = config.EMOTION_TO_IDX[emotion]

        waveform, sr = self.load_audio(audio_path)
        if waveform is None:
            max_samples = int(config.MAX_DURATION * config.SAMPLE_RATE)
            waveform = torch.zeros(1, max_samples)

        waveform = self.normalize_length(waveform)

        # Waveform augmentation (Train만)
        if self.augment:
            waveform = self.augment_waveform(waveform)

        # Mel Spectrogram
        mel_spec = self.mel_transform(waveform)
        log_mel = self.amplitude_to_db(mel_spec)

        # SpecAugment (Train만)
        if self.spec_augment:
            for _ in range(NUM_FREQ_MASKS):
                log_mel = self.freq_masking(log_mel)
            for _ in range(NUM_TIME_MASKS):
                log_mel = self.time_masking(log_mel)

        # 정규화
        mean = log_mel.mean()
        std = log_mel.std()
        log_mel = (log_mel - mean) / (std + 1e-9)

        return log_mel, label


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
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
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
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


def evaluate_test(model, loader, criterion, device):
    model.eval()
    total_loss, total = 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_mel, batch_labels in loader:
            batch_mel = batch_mel.to(device)
            batch_labels = batch_labels.to(device)
            outputs = model(batch_mel)
            loss = criterion(outputs, batch_labels)
            total_loss += loss.item() * batch_mel.size(0)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(batch_labels.cpu().numpy())
            total += batch_mel.size(0)
    return total_loss / total, all_preds, all_labels


# 데이터 로딩
print("\n데이터셋 로딩...")
train_dataset = SpecAugmentDataset(config.TRAIN_CSV, augment=True, spec_augment=True)
val_dataset = SpecAugmentDataset(config.VAL_CSV, augment=False, spec_augment=False)
test_dataset = SpecAugmentDataset(config.TEST_CSV, augment=False, spec_augment=False)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# Class weights
with open(config.WEIGHTS_JSON, 'r') as f:
    class_weights_dict = json.load(f)
weights = torch.tensor(
    [class_weights_dict[e] for e in config.EMOTIONS],
    dtype=torch.float32
).to(device)

criterion = nn.CrossEntropyLoss(weight=weights)
model = EmotionCNN(num_classes=config.NUM_CLASSES, dropout=0.3).to(device)
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

print(f"파라미터 수: {count_parameters(model):,}")

# 학습
print("\n" + "=" * 60)
print("학습 시작")
print("=" * 60)

best_val_f1 = 0
patience_counter = 0
history = []
best_model_path = os.path.join(OUTPUT_DIR, f'{EXP_NAME}_best.pt')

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
        print(f"  [BEST] 저장 (Val F1: {val_f1:.4f})")
    else:
        patience_counter += 1
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"Early Stopping!")
            break

hist_path = os.path.join(OUTPUT_DIR, f'{EXP_NAME}_history.csv')
pd.DataFrame(history).to_csv(hist_path, index=False)
print(f"\n히스토리 저장: {hist_path}")
print(f"Best Val F1: {best_val_f1:.4f}")

# Test 평가
print("\n" + "=" * 60)
print("Test 평가")
print("=" * 60)

model.load_state_dict(torch.load(best_model_path, map_location=device))
test_loss, all_preds, all_labels = evaluate_test(model, test_loader, criterion, device)

accuracy = accuracy_score(all_labels, all_preds)
macro_p = precision_score(all_labels, all_preds, average='macro', zero_division=0)
macro_r = recall_score(all_labels, all_preds, average='macro', zero_division=0)
macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
weighted_f1 = f1_score(all_labels, all_preds, average='weighted', zero_division=0)

print(f"Test Loss:        {test_loss:.4f}")
print(f"Accuracy:         {accuracy:.4f}")
print(f"Macro Precision:  {macro_p:.4f}")
print(f"Macro Recall:     {macro_r:.4f}")
print(f"Macro F1:         {macro_f1:.4f}")
print(f"Weighted F1:      {weighted_f1:.4f}")

# 결과 저장
summary = {
    'experiment': EXP_NAME,
    'best_val_macro_f1': best_val_f1,
    'test_loss': test_loss,
    'accuracy': accuracy,
    'macro_precision': macro_p,
    'macro_recall': macro_r,
    'macro_f1': macro_f1,
    'weighted_f1': weighted_f1
}
summary_path = os.path.join(OUTPUT_DIR, f'{EXP_NAME}_summary.json')
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)

# Classification report
report = classification_report(
    all_labels, all_preds,
    target_names=config.EMOTIONS,
    zero_division=0,
    output_dict=True
)
report_df = pd.DataFrame(report).transpose()
report_path = os.path.join(OUTPUT_DIR, f'{EXP_NAME}_classification_report.csv')
report_df.to_csv(report_path, encoding='utf-8')
print(f"리포트 저장: {report_path}")

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
cm_df = pd.DataFrame(cm, index=config.EMOTIONS, columns=config.EMOTIONS)
cm_csv_path = os.path.join(OUTPUT_DIR, f'{EXP_NAME}_confusion_matrix.csv')
cm_df.to_csv(cm_csv_path, encoding='utf-8')

plt.figure(figsize=(12, 10))
sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues')
plt.title(f'Confusion Matrix - {EXP_NAME}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
cm_img_path = os.path.join(OUTPUT_DIR, f'{EXP_NAME}_confusion_matrix.png')
plt.savefig(cm_img_path, dpi=150)
print(f"Confusion Matrix 저장: {cm_img_path}")

# 실험 비교 표
print("\n" + "=" * 60)
print("실험 비교 표")
print("=" * 60)
comparison = [
    {
        'Experiment': 'baseline',
        'Loss': 'Weighted CE',
        'Sampler': False,
        'Augmentation': 'Waveform',
        'Best Val F1': 0.3324,
        'Test Accuracy': 0.5657,
        'Test Macro F1': 0.4018,
        'Test Weighted F1': 0.5709
    },
    {
        'Experiment': 'exp1_focal_loss',
        'Loss': 'Focal γ=2',
        'Sampler': False,
        'Augmentation': 'Waveform',
        'Best Val F1': 0.3185,
        'Test Accuracy': None,
        'Test Macro F1': None,
        'Test Weighted F1': None
    },
    {
        'Experiment': 'exp2_weighted_sampler',
        'Loss': 'Weighted CE',
        'Sampler': True,
        'Augmentation': 'Waveform',
        'Best Val F1': 0.2851,
        'Test Accuracy': None,
        'Test Macro F1': None,
        'Test Weighted F1': None
    },
    {
        'Experiment': EXP_NAME,
        'Loss': 'Weighted CE',
        'Sampler': False,
        'Augmentation': 'Waveform+SpecAugment',
        'Best Val F1': round(best_val_f1, 4),
        'Test Accuracy': round(accuracy, 4),
        'Test Macro F1': round(macro_f1, 4),
        'Test Weighted F1': round(weighted_f1, 4)
    },
]
comp_df = pd.DataFrame(comparison)
print(comp_df.to_string(index=False))

comp_path = os.path.join(OUTPUT_DIR, 'experiment_comparison.csv')
comp_df.to_csv(comp_path, index=False, encoding='utf-8')
print(f"\n비교 표 저장: {comp_path}")
print("\n실험 완료!")