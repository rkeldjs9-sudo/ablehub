import pandas as pd
import os

CSV_PATH = r"C:\Users\PC_1\Desktop\ablehub-model\dataset.csv"

df = pd.read_csv(CSV_PATH)

print("=" * 50)
print("1. CSV 컬럼 확인")
print("=" * 50)
print(df.columns.tolist())
print(f"총 행 수: {len(df)}")

print("\n" + "=" * 50)
print("2. 첫 5행 확인")
print("=" * 50)
print(df.head())

print("\n" + "=" * 50)
print("3. WAV 파일 실제 존재 여부 확인 (첫 100개)")
print("=" * 50)
missing = 0
for path in df['audio_path'].head(100):
    if not os.path.exists(path):
        missing += 1
print(f"100개 중 없는 파일: {missing}개")

print("\n" + "=" * 50)
print("4. 감정별 데이터 개수 및 비율")
print("=" * 50)
emotion_counts = df['emotion'].value_counts()
total = len(df)
for emotion, count in emotion_counts.items():
    print(f"  {emotion}: {count}개 ({count/total*100:.1f}%)")

print("\n" + "=" * 50)
print("5. speaker_id 컬럼 확인")
print("=" * 50)
if 'speaker_id' in df.columns:
    print("speaker_id 컬럼 존재!")
    speaker_counts = df['speaker_id'].value_counts()
    print(f"총 화자 수: {len(speaker_counts)}")
    print("\n화자별 데이터 개수:")
    for speaker, count in speaker_counts.items():
        print(f"  {speaker}: {count}개")
else:
    print("speaker_id 컬럼 없음 → 파일명에서 추출 시도")
    df['speaker_id'] = df['audio_path'].apply(
        lambda x: os.path.basename(x).split('_')[0]
    )
    print(df['speaker_id'].value_counts())

print("\n" + "=" * 50)
print("6. 화자별 감정 분포")
print("=" * 50)
if 'speaker_id' in df.columns:
    print(pd.crosstab(df['speaker_id'], df['emotion']))

print("\n" + "=" * 50)
print("7. FEAR / HURRY 화자별 분포")
print("=" * 50)
for emotion in ['FEAR', 'HURRY']:
    sub = df[df['emotion'] == emotion]
    print(f"\n{emotion} ({len(sub)}개):")
    if 'speaker_id' in df.columns:
        print(sub['speaker_id'].value_counts())

print("\n" + "=" * 50)
print("8. Speaker-independent split 설계")
print("=" * 50)
if 'speaker_id' in df.columns:
    speakers = df['speaker_id'].unique().tolist()
    print(f"전체 화자: {speakers}")
    n = len(speakers)
    train = speakers[:int(n*0.6)]
    val = speakers[int(n*0.6):int(n*0.8)]
    test = speakers[int(n*0.8):]
    print(f"Train 화자 ({len(train)}명): {train}")
    print(f"Val 화자 ({len(val)}명): {val}")
    print(f"Test 화자 ({len(test)}명): {test}")

    train_df = df[df['speaker_id'].isin(train)]
    val_df = df[df['speaker_id'].isin(val)]
    test_df = df[df['speaker_id'].isin(test)]

    print(f"\nTrain: {len(train_df)}개")
    print(f"Val:   {len(val_df)}개")
    print(f"Test:  {len(test_df)}개")

print("\n분석 완료!")