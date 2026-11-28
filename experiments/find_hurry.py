import os

DATA_PATH = r"E:\sktdata\extracted\large"

# F0004에서 HURRY 관련 실제 표기 찾기
print("=" * 60)
print("F0004 - HURRY 관련 라벨 원문 확인")
print("=" * 60)

script_path = os.path.join(DATA_PATH, 'F0004', 'script.txt')
found = []

with open(script_path, 'r', encoding='utf-8') as f:
    lines = f.readlines()

for i, line in enumerate(lines):
    line_strip = line.strip()
    if not line_strip:
        continue
    parts = line_strip.split()
    if len(parts) < 2:
        continue
    # 첫 번째 줄 형식: F0004_XXXXXX [감정] #태그
    if parts[0].startswith('F0004_'):
        emotion = parts[1]
        if 'urry' in emotion.lower() or 'hurry' in emotion.lower():
            found.append(repr(line_strip))

print(f"HURRY 관련 라인 수: {len(found)}개")
print("\n처음 10개:")
for l in found[:10]:
    print(f"  {l}")

# F0004 전체 감정 라벨 (첫 번째 줄만 파싱)
print("\n" + "=" * 60)
print("F0004 첫 번째 줄만 파싱한 전체 감정 라벨")
print("=" * 60)
emotion_count = {}
with open(script_path, 'r', encoding='utf-8') as f:
    for line in f:
        line_strip = line.strip()
        if not line_strip:
            continue
        parts = line_strip.split()
        if len(parts) < 2:
            continue
        if parts[0].startswith('F0004_'):
            emotion = parts[1]
            emotion_count[emotion] = emotion_count.get(emotion, 0) + 1

for emotion, count in sorted(emotion_count.items()):
    print(f"  '{emotion}': {count}개")

# M0004도 동일하게 확인
print("\n" + "=" * 60)
print("M0004 첫 번째 줄만 파싱한 전체 감정 라벨")
print("=" * 60)
script_path_m = os.path.join(DATA_PATH, 'M0004', 'script.txt')
emotion_count_m = {}
with open(script_path_m, 'r', encoding='utf-8') as f:
    for line in f:
        line_strip = line.strip()
        if not line_strip:
            continue
        parts = line_strip.split()
        if len(parts) < 2:
            continue
        if parts[0].startswith('M0004_'):
            emotion = parts[1]
            emotion_count_m[emotion] = emotion_count_m.get(emotion, 0) + 1

for emotion, count in sorted(emotion_count_m.items()):
    print(f"  '{emotion}': {count}개")