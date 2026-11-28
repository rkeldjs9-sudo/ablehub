import os
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# RAVDESS 데이터 경로 (압축 해제한 경로)
DATA_PATH = r"D:\ravdess\Audio_Speech_Actors_01-24"
# 감정 라벨 매핑
EMOTION_MAP = {
    '01': 'neutral',
    '02': 'calm', 
    '03': 'happy',
    '04': 'sad',
    '05': 'angry',
    '06': 'fearful',
    '07': 'disgust',
    '08': 'surprised'
}

def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, duration=3, offset=0.5)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        mfcc_mean = np.mean(mfcc.T, axis=0)
        
        pitch = librosa.yin(audio, fmin=50, fmax=300)
        pitch_mean = np.mean(pitch)
        pitch_std = np.std(pitch)
        
        energy = np.mean(librosa.feature.rms(y=audio))
        zcr = np.mean(librosa.feature.zero_crossing_rate(audio))
        
        features = np.append(mfcc_mean, [pitch_mean, pitch_std, energy, zcr])
        return features
    except Exception as e:
        print(f"오류: {file_path} - {e}")
        return None

print("데이터 로딩 중...")
X, y = [], []

for actor_folder in os.listdir(DATA_PATH):
    actor_path = os.path.join(DATA_PATH, actor_folder)
    if not os.path.isdir(actor_path):
        continue
    
    for file_name in os.listdir(actor_path):
        if not file_name.endswith('.wav'):
            continue
        
        parts = file_name.split('-')
        if len(parts) < 3:
            continue
            
        emotion_code = parts[2]
        if emotion_code not in EMOTION_MAP:
            continue
        
        file_path = os.path.join(actor_path, file_name)
        features = extract_features(file_path)
        
        if features is not None:
            X.append(features)
            y.append(EMOTION_MAP[emotion_code])
            print(f"처리 완료: {file_name} - {EMOTION_MAP[emotion_code]}")

print(f"\n총 {len(X)}개 샘플 로딩 완료!")

X = np.array(X)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

print("모델 학습 중...")
model = MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=300, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n정확도: {accuracy:.3f}")
print(classification_report(y_test, y_pred, target_names=le.classes_))

with open('emotion_model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("모델 저장 완료!")