import os
import sys
import random
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
import config
from inference_cnn import predict_emotion

TEST_CSV = r"C:\Users\PC_1\Desktop\ablehub-model\test.csv"
N_PER_CLASS = 2  # 클래스당 2개씩 = 20개

df = pd.read_csv(TEST_CSV)

# 각 감정에서 골고루 샘플링
samples = []
for emotion in config.EMOTIONS:
    subset = df[df['emotion'] == emotion]
    n = min(N_PER_CLASS, len(subset))
    if n > 0:
        samples.append(subset.sample(n=n, random_state=42))

samples_df = pd.concat(samples).reset_index(drop=True)
print(f"테스트 샘플: {len(samples_df)}개")
print("=" * 80)
print(f"{'파일명':<30} {'실제 감정':<12} {'예측 감정':<12} {'Confidence':<10} {'정답'}")
print("=" * 80)

correct = 0
results = []

for _, row in samples_df.iterrows():
    audio_path = row['audio_path']
    true_emotion = row['emotion']
    fname = os.path.basename(audio_path)

    if not os.path.exists(audio_path):
        print(f"  [SKIP] 파일 없음: {fname}")
        continue

    try:
        result = predict_emotion(audio_path)
        pred_emotion = result['predicted_emotion']
        confidence = result['confidence']
        is_correct = "O" if pred_emotion == true_emotion else "X"
        if pred_emotion == true_emotion:
            correct += 1

        print(f"{fname:<30} {true_emotion:<12} {pred_emotion:<12} {confidence:<10.4f} {is_correct}")
        results.append({
            'file': fname,
            'true_emotion': true_emotion,
            'predicted_emotion': pred_emotion,
            'confidence': confidence,
            'correct': pred_emotion == true_emotion
        })
    except Exception as e:
        print(f"  [ERROR] {fname}: {e}")

print("=" * 80)
total = len(results)
print(f"정확도: {correct}/{total} = {correct/total:.4f}")

results_df = pd.DataFrame(results)
out_path = r"C:\Users\PC_1\Desktop\ablehub-model\inference_test_results.csv"
results_df.to_csv(out_path, index=False, encoding='utf-8')
print(f"결과 저장: {out_path}")