import os

DATA_PATH = r"E:\sktdata\extracted\large"

# F0001 앞부분 30줄 원문 출력
print("=" * 60)
print("F0001/script.txt 앞부분 30줄 원문")
print("=" * 60)
with open(os.path.join(DATA_PATH, 'F0001', 'script.txt'), 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 30:
            break
        print(f"{i+1:3d}: {repr(line.rstrip())}")

# F0004 앞부분 30줄 원문 출력
print("\n" + "=" * 60)
print("F0004/script.txt 앞부분 30줄 원문")
print("=" * 60)
with open(os.path.join(DATA_PATH, 'F0004', 'script.txt'), 'r', encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i >= 30:
            break
        print(f"{i+1:3d}: {repr(line.rstrip())}")