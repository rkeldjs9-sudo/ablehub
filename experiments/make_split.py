import os
import sys
import json
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

CSV_PATH = r"C:\Users\PC_1\Desktop\ablehub-model\normalized_dataset.csv"
OUTPUT_DIR = r"C:\Users\PC_1\Desktop\ablehub-model"

TRAIN_SPEAKERS = ['F0001', 'F0002', 'F0003', 'F0004', 'M0001', 'M0002']
VAL_SPEAKERS = ['M0003']
TEST_SPEAKERS = ['M0004']

print("=" * 60)
print("normalized_dataset.csv 로딩")
print("=" * 60)
df = pd.read_csv(CSV_PATH)
print(f"전체 데이터: {len(df)}개")
print(f"컬럼: {df.columns.tolist()}")

# Split
train_df = df[df['speaker_id'].isin(TRAIN_SPEAKERS)].copy()
val_df = df[df['speaker_id'].isin(VAL_SPEAKERS)].copy()
test_df = df[df['speaker_id'].isin(TEST_SPEAKERS)].copy()

# 데이터 누수 검사
print("\n" + "=" * 60)
print("데이터 누수 검사")
print("=" * 60)
train_speakers = set(train_df['speaker_id'].unique())
val_speakers = set(val_df['speaker_id'].unique())
test_speakers = set(test_df['speaker_id'].unique())

tv_overlap = train_speakers & val_speakers
tt_overlap = train_speakers & test_speakers
vt_overlap = val_speakers & test_speakers

if tv_overlap:
    print(f"[ERROR] Train-Val 겹침: {tv_overlap}")
else:
    print("[OK] Train-Val 겹침 없음")

if tt_overlap:
    print(f"[ERROR] Train-Test 겹침: {tt_overlap}")
else:
    print("[OK] Train-Test 겹침 없음")

if vt_overlap:
    print(f"[ERROR] Val-Test 겹침: {vt_overlap}")
else:
    print("[OK] Val-Test 겹침 없음")

# Split 통계
def print_split_stats(name, split_df):
    print(f"\n{'=' * 60}")
    print(f"{name}")
    print(f"{'=' * 60}")
    print(f"전체: {len(split_df)}개")
    print(f"\n화자별:")
    for speaker, count in split_df['speaker_id'].value_counts().sort_index().items():
        print(f"  {speaker}: {count}개")
    print(f"\n감정별:")
    total = len(split_df)
    for emotion, count in split_df['emotion'].value_counts().items():
        print(f"  {emotion}: {count}개 ({count/total*100:.1f}%)")

print_split_stats("Train", train_df)
print_split_stats("Validation", val_df)
print_split_stats("Test", test_df)

# 불균형 분석
print("\n" + "=" * 60)
print("감정별 불균형 분석 (Train 기준)")
print("=" * 60)
emotion_counts = train_df['emotion'].value_counts()
max_count = emotion_counts.max()
min_count = emotion_counts.min()
print(f"최대: {emotion_counts.index[0]} ({max_count}개)")
print(f"최소: {emotion_counts.index[-1]} ({min_count}개)")
print(f"불균형 비율: {max_count/min_count:.1f}:1")

# Class weights 계산
print("\n" + "=" * 60)
print("Class Weights 계산")
print("=" * 60)
emotions = sorted(train_df['emotion'].unique())
counts = np.array([emotion_counts.get(e, 1) for e in emotions])
total = counts.sum()
n_classes = len(emotions)
weights = total / (n_classes * counts)
weights = weights / weights.min()

class_weights = {}
for emotion, weight in zip(emotions, weights):
    class_weights[emotion] = round(float(weight), 4)
    print(f"  {emotion}: {weight:.4f}")

# 저장
train_path = os.path.join(OUTPUT_DIR, 'train.csv')
val_path = os.path.join(OUTPUT_DIR, 'validation.csv')
test_path = os.path.join(OUTPUT_DIR, 'test.csv')
weights_path = os.path.join(OUTPUT_DIR, 'class_weights.json')

train_df.to_csv(train_path, index=False, encoding='utf-8')
val_df.to_csv(val_path, index=False, encoding='utf-8')
test_df.to_csv(test_path, index=False, encoding='utf-8')

with open(weights_path, 'w', encoding='utf-8') as f:
    json.dump(class_weights, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 60)
print("파일 저장 완료")
print("=" * 60)
print(f"train.csv:       {len(train_df)}개")
print(f"validation.csv:  {len(val_df)}개")
print(f"test.csv:        {len(test_df)}개")
print(f"class_weights.json 저장 완료")
print(f"\n합계: {len(train_df)+len(val_df)+len(test_df)}개")