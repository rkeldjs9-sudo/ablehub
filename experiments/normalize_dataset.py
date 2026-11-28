import os
import sys
import pandas as pd
from collections import defaultdict

sys.stdout.reconfigure(encoding='utf-8')

DATA_PATH = r"E:\sktdata\extracted\large"
SPEAKERS = [
    'F0001', 'F0002', 'F0003', 'F0004',
    'M0001', 'M0002', 'M0003', 'M0004'
]

NORMALIZE = {
    'NEUTRA': 'NEUTRAL',
    'URRY': 'HURRY',
    'ESITATE': 'HESITATE',
    'SY': 'SHY',
    'UNPEASURE': 'UNPLEASURE',
}

TARGET_EMOTIONS = {
    'NEUTRAL', 'JOY', 'ANGRY', 'ANXIOUS',
    'SAD', 'DOUBT', 'DRY', 'HURRY',
    'FEAR', 'SURPRISE'
}

def parse_records(speaker):
    script_path = os.path.join(DATA_PATH, speaker, 'script.txt')
    records = []
    if not os.path.exists(script_path):
        print(f"  [{speaker}] script.txt 없음")
        return records
    with open(script_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines:
        line_strip = line.strip()
        if not line_strip:
            continue
        parts = line_strip.split()
        if len(parts) < 2:
            continue
        if not parts[0].startswith(speaker + '_'):
            continue
        file_id = parts[0]
        emotion = parts[1]
        wav_path = os.path.join(DATA_PATH, speaker, 'wav_48000', file_id + '.wav')
        if os.path.exists(wav_path):
            records.append({
                'audio_path': wav_path,
                'original_emotion': emotion,
                'speaker_id': speaker
            })
    return records

print("=" * 60)
print("레코드 수집 중...")
print("=" * 60)
all_records = []
for speaker in SPEAKERS:
    records = parse_records(speaker)
    all_records.extend(records)
    print(f"  {speaker}: {len(records)}개")

print(f"\n전체 원본 WAV 매칭 레코드: {len(all_records)}개")

df = pd.DataFrame(all_records)

# 정규화
df['normalized_emotion'] = df['original_emotion'].apply(
    lambda x: NORMALIZE.get(x, x)
)

# 원본 라벨 통계
print("\n" + "=" * 60)
print("원본 라벨별 개수")
print("=" * 60)
orig_counts = df['original_emotion'].value_counts()
for emotion, count in orig_counts.items():
    normalized = NORMALIZE.get(emotion, emotion)
    arrow = f" -> {normalized}" if emotion != normalized else ""
    print(f"  {emotion}{arrow}: {count}개")

# 정규화 후 통계
print("\n" + "=" * 60)
print("정규화 후 라벨별 개수")
print("=" * 60)
norm_counts = df['normalized_emotion'].value_counts()
for emotion, count in norm_counts.items():
    status = "[OK]" if emotion in TARGET_EMOTIONS else "[EXCLUDE]"
    print(f"  {status} {emotion}: {count}개")

# 필터링
df_target = df[df['normalized_emotion'].isin(TARGET_EMOTIONS)].copy()
df_excluded = df[~df['normalized_emotion'].isin(TARGET_EMOTIONS)].copy()

print("\n" + "=" * 60)
print("필터링 통계")
print("=" * 60)
print(f"전체 원본:          {len(df)}개")
print(f"10개 클래스 포함:   {len(df_target)}개 ({len(df_target)/len(df)*100:.1f}%)")
print(f"제외된 레코드:      {len(df_excluded)}개 ({len(df_excluded)/len(df)*100:.1f}%)")

print("\n제외된 라벨별 개수:")
excl_counts = df_excluded['normalized_emotion'].value_counts()
for emotion, count in excl_counts.items():
    print(f"  {emotion}: {count}개")

# 최종 데이터
df_final = df_target.rename(columns={'normalized_emotion': 'emotion'})
df_final = df_final[['audio_path', 'emotion', 'speaker_id']]

print("\n" + "=" * 60)
print("화자 x 감정 분포")
print("=" * 60)
print(pd.crosstab(df_final['speaker_id'], df_final['emotion']))

print("\n화자별 합계:")
for speaker, count in df_final['speaker_id'].value_counts().sort_index().items():
    print(f"  {speaker}: {count}개")

print("\n감정별 합계:")
total = len(df_final)
for emotion, count in df_final['emotion'].value_counts().items():
    print(f"  {emotion}: {count}개 ({count/total*100:.1f}%)")

# CSV 저장
output = r"C:\Users\PC_1\Desktop\ablehub-model\normalized_dataset.csv"
df_final.to_csv(output, index=False, encoding='utf-8')

print("\n" + "=" * 60)
print("normalized_dataset.csv 저장 완료")
print(f"최종 데이터 수: {len(df_final)}개")
print("=" * 60)