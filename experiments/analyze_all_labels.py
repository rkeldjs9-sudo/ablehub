import os
import pandas as pd
from collections import defaultdict

DATA_PATH = r"E:\sktdata\extracted\large"
SPEAKERS = ['F0001', 'F0002', 'F0003', 'F0004', 'M0001', 'M0002', 'M0003', 'M0004']

# 1. 전체 화자별 라벨 추출
print("=" * 60)
print("1. 전체 화자별 라벨 종류 및 개수")
print("=" * 60)

all_labels = defaultdict(lambda: defaultdict(int))
label_samples = defaultdict(list)

for speaker in SPEAKERS:
    script_path = os.path.join(DATA_PATH, speaker, 'script.txt')
    if not os.path.exists(script_path):
        print(f"❌ {speaker} script.txt 없음")
        continue

    with open(script_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith(speaker + '_'):
            file_id = parts[0]
            emotion = parts[1]
            tag = parts[2] if len(parts) > 2 else ''
            all_labels[speaker][emotion] += 1

            # 샘플 수집 (라벨당 최대 2개)
            if len(label_samples[emotion]) < 2:
                # 다음 줄 발화 내용도 가져오기
                utterance = lines[i+1].strip() if i+1 < len(lines) else ''
                label_samples[emotion].append({
                    'speaker': speaker,
                    'file_id': file_id,
                    'tag': tag,
                    'utterance': utterance[:50]
                })
        i += 1

# 2. 전체 라벨 종류 취합
all_emotion_types = set()
for speaker in SPEAKERS:
    all_emotion_types.update(all_labels[speaker].keys())

print(f"\n전체 감정 라벨 종류: {len(all_emotion_types)}개")
print(sorted(all_emotion_types))

# 3. 화자 × 라벨 분포 테이블
print("\n" + "=" * 60)
print("2. 화자 × 라벨 분포 테이블")
print("=" * 60)
df_data = {}
for speaker in SPEAKERS:
    df_data[speaker] = {}
    for emotion in sorted(all_emotion_types):
        df_data[speaker][emotion] = all_labels[speaker].get(emotion, 0)

df = pd.DataFrame(df_data).T
df['합계'] = df.sum(axis=1)
print(df.to_string())

# 4. 추가 라벨 샘플 확인
extra_labels = ['ESITATE', 'KIND', 'SERIOUS', 'SY', 'TEASE', 'UNPEASURE', 'NEUTRA', 'URRY']
print("\n" + "=" * 60)
print("3. 추가 라벨 샘플 발화 확인")
p