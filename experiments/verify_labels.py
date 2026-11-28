import os
from collections import defaultdict

DATA_PATH = r"E:\sktdata\extracted\large"
SPEAKERS = ['F0001', 'F0002', 'F0003', 'F0004', 'M0001', 'M0002', 'M0003', 'M0004']

# 확인할 라벨 쌍
VARIANT_PAIRS = [
    ('NEUTRAL', 'NEUTRA'),
    ('HURRY', 'URRY'),
    ('HESITATE', 'ESITATE'),
    ('SHY', 'SY'),
    ('UNPLEASURE', 'UNPEASURE'),
]

# 추가 분석 라벨
EXTRA_LABELS = ['KIND', 'SERIOUS', 'TEASE', 'DOUBT', 'DRY']

def parse_records(speaker):
    script_path = os.path.join(DATA_PATH, speaker, 'script.txt')
    records = []
    if not os.path.exists(script_path):
        return records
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
            tag = ' '.join(parts[2:]) if len(parts) > 2 else ''
            utterance = lines[i+1].strip() if i+1 < len(lines) else ''
            records.append({
                'speaker': speaker,
                'file_id': file_id,
                'emotion': emotion,
                'tag': tag,
                'utterance': utterance
            })
        i += 1
    return records

# 전체 레코드 수집
print("레코드 수집 중...")
all_records = []
for speaker in SPEAKERS:
    records = parse_records(speaker)
    all_records.extend(records)
    print(f"  {speaker}: {len(records)}개")

print(f"\n전체: {len(all_records)}개")

# 1. 변형 라벨 쌍 검증
print("\n" + "=" * 60)
print("1. 변형 라벨 쌍 검증")
print("=" * 60)

for label_a, label_b in VARIANT_PAIRS:
    print(f"\n[{label_a} vs {label_b}]")
    
    samples_a = [r for r in all_records if r['emotion'] == label_a]
    samples_b = [r for r in all_records if r['emotion'] == label_b]
    
    print(f"  {label_a} 총 {len(samples_a)}개:")
    by_speaker_a = defaultdict(int)
    for r in samples_a:
        by_speaker_a[r['speaker']] += 1
    for sp, cnt in sorted(by_speaker_a.items()):
        print(f"    {sp}: {cnt}개")

    print(f"  {label_b} 총 {len(samples_b)}개:")
    by_speaker_b = defaultdict(int)
    for r in samples_b:
        by_speaker_b[r['speaker']] += 1
    for sp, cnt in sorted(by_speaker_b.items()):
        print(f"    {sp}: {cnt}개")

    print(f"\n  {label_a} 샘플 5개:")
    for r in samples_a[:5]:
        print(f"    [{r['speaker']}] {r['file_id']} | {r['tag']}")
        print(f"    발화: {r['utterance'][:60]}")

    print(f"\n  {label_b} 샘플 5개:")
    for r in samples_b[:5]:
        print(f"    [{r['speaker']}] {r['file_id']} | {r['tag']}")
        print(f"    발화: {r['utterance'][:60]}")

# 2. 추가 라벨 분석
print("\n" + "=" * 60)
print("2. 추가 라벨 분석 (KIND/SERIOUS/TEASE/DOUBT/DRY)")
print("=" * 60)

for label in EXTRA_LABELS:
    samples = [r for r in all_records if r['emotion'] == label]
    print(f"\n[{label}] 총 {len(samples)}개")
    by_speaker = defaultdict(int)
    for r in samples:
        by_speaker[r['speaker']] += 1
    for sp, cnt in sorted(by_speaker.items()):
        print(f"  {sp}: {cnt}개")
    print(f"  샘플 5개:")
    for r in samples[:5]:
        print(f"    [{r['speaker']}] {r['file_id']} | {r['tag']}")
        print(f"    발화: {r['utterance'][:60]}")

# 3. 전체 라벨 개수 요약
print("\n" + "=" * 60)
print("3. 전체 라벨 개수 요약")
print("=" * 60)
total = defaultdict(int)
for r in all_records:
    total[r['emotion']] += 1
for emotion, count in sorted(total.items(), key=lambda x: -x[1]):
    print(f"  {emotion}: {count}개")
print(f"\n전체: {sum(total.values())}개")