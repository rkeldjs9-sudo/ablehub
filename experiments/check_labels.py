import os

DATA_PATH = r"E:\sktdata\extracted\large"

# F0004 NEUTRA, urry 확인
print("=" * 50)
print("F0004 script.txt에서 NEUTRA 라벨 확인")
print("=" * 50)
script_path = os.path.join(DATA_PATH, 'F0004', 'script.txt')
neutra_lines = []
urry_lines = []
all_emotions = {}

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
        all_emotions[emotion] = all_emotions.get(emotion, 0) + 1
        if 'NEUTRA' in emotion:
            neutra_lines.append(line)
        if 'urry' in emotion or 'URRY' in emotion:
            urry_lines.append(line)

print(f"\nNEUTRA 포함 라인 (최대 5개):")
for l in neutra_lines[:5]:
    print(f"  {l}")

print(f"\nurry/URRY 포함 라인 (최대 5개):")
for l in urry_lines[:5]:
    print(f"  {l}")

print(f"\nF0004 전체 감정 라벨 종류:")
for emotion, count in sorted(all_emotions.items()):
    print(f"  '{emotion}': {count}개")

# F0001과 비교
print("\n" + "=" * 50)
print("F0001 script.txt 감정 라벨 종류 비교")
print("=" * 50)
script_path_f0001 = os.path.join(DATA_PATH, 'F0001', 'script.txt')
f0001_emotions = {}
with open(script_path_f0001, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        emotion = parts[1]
        f0001_emotions[emotion] = f0001_emotions.get(emotion, 0) + 1

print(f"\nF0001 전체 감정 라벨 종류:")
for emotion, count in sorted(f0001_emotions.items()):
    print(f"  '{emotion}': {count}개")

# M0004도 확인
print("\n" + "=" * 50)
print("M0004 script.txt 감정 라벨 종류")
print("=" * 50)
script_path_m0004 = os.path.join(DATA_PATH, 'M0004', 'script.txt')
m0004_emotions = {}
with open(script_path_m0004, 'r', encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        emotion = parts[1]
        m0004_emotions[emotion] = m0004_emotions.get(emotion, 0) + 1

print(f"\nM0004 전체 감정 라벨 종류:")
for emotion, count in sorted(m0004_emotions.items()):
    print(f"  '{emotion}': {count}개")