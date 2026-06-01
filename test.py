import pickle
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
import neurokit2 as nk
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score, classification_report
from sklearn.utils import resample
import warnings
warnings.filterwarnings('ignore')

# ==================== 설정 ====================
BASE_PATH = r'D:\wesad\WESAD'
SUBJECTS = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]
WINDOW = 60

# ==================== 함수 정의 ====================
def to_1hz(signal, orig_hz):
    return resample_poly(signal, 1, orig_hz)

def process_subject(subject_id):
    path = f'{BASE_PATH}\\S{subject_id}\\S{subject_id}.pkl'
    try:
        with open(path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
    except FileNotFoundError:
        print(f"  S{subject_id} 파일 없음 - 스킵")
        return None

    wrist = data['signal']['wrist']
    label = np.array(data['label'])

    acc = np.array(wrist['ACC'])
    bvp = np.array(wrist['BVP']).flatten()
    temp = np.array(wrist['TEMP']).flatten()

    try:
        signals, _ = nk.ppg_process(bvp, sampling_rate=64)
        hr_64hz = signals['PPG_Rate'].values
    except:
        print(f"  S{subject_id} BVP 처리 실패 - 스킵")
        return None

    acc_x = to_1hz(acc[:, 0], 32) / 64
    acc_y = to_1hz(acc[:, 1], 32) / 64
    acc_z = to_1hz(acc[:, 2], 32) / 64
    hr_1hz = to_1hz(hr_64hz, 64)
    temp_1hz = to_1hz(temp, 4)
    label_1hz = label[::700]

    min_len = min(len(acc_x), len(hr_1hz), len(temp_1hz), len(label_1hz))
    acc_x = acc_x[:min_len]
    acc_y = acc_y[:min_len]
    acc_z = acc_z[:min_len]
    hr_1hz = hr_1hz[:min_len]
    temp_1hz = temp_1hz[:min_len]
    label_1hz = label_1hz[:min_len]

    df = pd.DataFrame({
        'acc_x': acc_x, 'acc_y': acc_y, 'acc_z': acc_z,
        'hr': hr_1hz, 'temp': temp_1hz,
        'label': label_1hz
    })
    df = df[df['label'].isin([1, 2])].reset_index(drop=True)

    rows = []
    for i in range(WINDOW, len(df)):
        window = df.iloc[i-WINDOW:i]

        abs_acc = np.abs(window['acc_x']) + np.abs(window['acc_y']) + np.abs(window['acc_z'])
        sma = abs_acc.mean()
        acc_var = window['acc_x'].var() + window['acc_y'].var() + window['acc_z'].var()
        acc_max = abs_acc.max()
        acc_range = abs_acc.max() - abs_acc.min()

        hr_mean = window['hr'].mean()
        hr_std = window['hr'].std()
        hr_min = window['hr'].min()
        hr_max = window['hr'].max()
        hr_range = hr_max - hr_min

        hr_diff = np.diff(window['hr'].values)
        hrv_rmssd = np.sqrt(np.mean(hr_diff**2)) if len(hr_diff) > 0 else 0
        pnn50 = np.sum(np.abs(hr_diff) > 50) / len(hr_diff) if len(hr_diff) > 0 else 0

        temp_mean = window['temp'].mean()
        temp_std = window['temp'].std()
        temp_min = window['temp'].min()
        temp_max = window['temp'].max()
        temp_slope = np.polyfit(range(WINDOW), window['temp'].values, 1)[0]

        rows.append({
            'sma': sma, 'acc_var': acc_var,
            'acc_max': acc_max, 'acc_range': acc_range,
            'hr_mean': hr_mean, 'hr_std': hr_std,
            'hr_min': hr_min, 'hr_max': hr_max, 'hr_range': hr_range,
            'hrv_rmssd': hrv_rmssd, 'pnn50': pnn50,
            'temp_mean': temp_mean, 'temp_std': temp_std,
            'temp_min': temp_min, 'temp_max': temp_max, 'temp_slope': temp_slope,
            'label': int(df.iloc[i]['label']),
            'subject': subject_id
        })

    return pd.DataFrame(rows)

# ==================== 전체 피험자 처리 ====================
print("전체 피험자 데이터 처리 중...")
all_dfs = []

for sid in SUBJECTS:
    print(f"  S{sid} 처리 중...")
    result = process_subject(sid)
    if result is not None:
        all_dfs.append(result)
        print(f"  S{sid} 완료 - {len(result)}개 윈도우")

master_df = pd.concat(all_dfs, ignore_index=True)
print(f"\n마스터 데이터셋 shape: {master_df.shape}")

# ==================== 최종 모델 학습 ====================
print("\n최종 모델 학습 중...")

df_maj = master_df[master_df['label'] == 1]
df_min = master_df[master_df['label'] == 2]
df_maj_down = resample(df_maj, n_samples=len(df_min), random_state=42)
df_balanced = pd.concat([df_maj_down, df_min])

X = df_balanced.drop(['label', 'subject'], axis=1)
y = df_balanced['label']

final_model = LGBMClassifier(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
final_model.fit(X, y)

# ==================== 모델 저장 ====================
print("\n모델 저장 중...")

# 모델 저장
with open(r'D:\wesad\wesad_model.pkl', 'wb') as f:
    pickle.dump(final_model, f)

# 피처 컬럼 순서 저장 (나중에 갤럭시 워치 연동 시 필요)
feature_cols = list(X.columns)
with open(r'D:\wesad\wesad_features.pkl', 'wb') as f:
    pickle.dump(feature_cols, f)

print("저장 완료!")
print(f"모델: D:\\wesad\\wesad_model.pkl")
print(f"피처: D:\\wesad\\wesad_features.pkl")
print(f"\n피처 목록 ({len(feature_cols)}개):")
print(feature_cols)