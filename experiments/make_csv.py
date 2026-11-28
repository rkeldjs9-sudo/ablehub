import os
import re
import csv

DATA_PATH = r"E:\sktdata\extracted\large"
OUTPUT_CSV = r"C:\Users\PC_1\Desktop\ablehub-model\dataset.csv"

VALID_EMOTIONS = {
    'NEUTRAL', 'JOY', 'ANGRY', 'ANXIOUS',
    'SAD', 'DOUBT', 'DRY', 'HURRY',
    'DISGUST', 'FEAR', 'SURPRISE', 'EMBARRASS'
}

rows = []
emotion_count = {}

for speaker in os.listdir(DATA_PATH):
    speaker_path = os.path.join(DATA_PATH, speaker)
    if not os.path.isdir(speaker_path):
        continue

    script_path = os.path.join(speaker_path, 'script.txt')
    wav_path = os.path.join(speaker_path, 'wav_48000')

    if not os.path.exists(script_path) or not os.path.exists(wav_path):
        continue

    print(f"{speaker} 처리 중...")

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

            wav_file = file_id + '.wav'
            full_wav_path = os.path.join(wav_path, wav_file)

            if not os.path.exists(full_wav_path):
                continue

            rows.append({
                'audio_path': full_wav_path,
                'emotion': emotion,
                'speaker_id': speaker
            })

            emotion_count[emotion] = emotion_count.get(emotion, 0) + 1

with open(OUTPUT_CSV, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=['audio_path', 'emotion', 'speaker_id'])
    writer.writeheader()
    writer.writerows(rows)

print(f"\n총 {len(rows)}개 데이터 저장 완료!")
print("\n감정별 분포:")
for emotion, count in sorted(emotion_count.items()):
    print(f"  {emotion}: {count}개")
print(f"\nCSV 저장 위치: {OUTPUT_CSV}")