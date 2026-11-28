import os
import pandas as pd

DATA_PATH = r"E:\sktdata\extracted\large"
SPEAKERS = ['F0001', 'F0002', 'F0003', 'F0004', 'M0001', 'M0002', 'M0003', 'M0004']

VALID_EMOTIONS = {
    'NEUTRAL', 'JOY', 'ANGRY', 'ANXIOUS',
    'SAD', 'DOUBT', 'DRY', 'HURRY',
    'DISGUST', 'FEAR', 'SURPRISE', 'EMBARRASS'
}

all_rows = []

for speaker in SPEAKERS:
    speaker_path = os.path.join(DATA_PATH, speaker)
    script_path = os.path.join(speaker_path, 'script.txt')
    wav_path = os.path.join(speaker_path, 'wav_48000')

    print(f"\n{'='*50}")
    print(f"화자: {speaker}")
    print(f"{'='*50}")

    if not os.path.isdir(speaker_path):
        print(f"❌ 폴더 없음")
        continue
    print(f"✅ 폴더 존재")

    if not os.path.exists(script_path):
        print(f"❌ script.txt 없음")
        continue
    print(f"✅ script.txt 존재")

    if not os.path.isdir(wav_path):
        print(f"❌ wav_48000 없음")
        continue

    wav_files = [f for f in os.listdir(wav_path) if f.endswith('.wav')]
    print(f"✅ WAV 파일 수: {len(wav_files)}개")

    emotion_count = {}
    matched = 0
    no_wav = 0

    with open(script_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            file_id = parts[0]
            emotion = parts[1]
            if emotion not in VALID_EMOTIONS:
                continue
            wav_file = os.path.join(wav_path, file_id + '.wav')
            if os.path.exists(wav_file):
                matched += 1
                emotion_count[emotion] = emotion_count.get(emotion, 0) + 1
                all_rows.append({
                    'audio_path': wav_file,
                    'emotion': emotion,
                    'speaker_id': speaker
                })
            else:
                no_wav += 1

    print(f"✅ WAV-라벨 매칭: {matched}개")
    print(f"❌ WAV 없는 라벨: {no_wav}개")
    print(f"\n감정별 분포:")
    for emotion, count in sorted(emotion_count.items()):
        print(f"  {emotion}: {count}개")

print(f"\n{'='*50}")
print(f"8명 전체 합계")
print(f"{'='*50}")
df = pd.DataFrame(all_rows)
print(f"총 데이터: {len(df)}개")

print(f"\n감정별 전체:")
emotion_total = df['emotion'].value_counts()
total = len(df)
for emotion, count in emotion_total.items():
    print(f"  {emotion}: {count}개 ({count/total*100:.1f}%)")

print(f"\n화자별 전체:")
print(df['speaker_id'].value_counts())

print(f"\n화자 × 감정 분포:")
print(pd.crosstab(df['speaker_id'], df['emotion']))

output = r"C:\Users\PC_1\Desktop\ablehub-model\dataset_8speakers.csv"
df.to_csv(output, index=False)
print(f"\nCSV 저장 완료: {output}")