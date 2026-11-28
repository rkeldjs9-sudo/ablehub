# config.py
# 전처리 파라미터 설정

# 오디오
SAMPLE_RATE = 16000       # Hz - 음성 감정 인식 표준
MAX_DURATION = 3.0        # 초 - 최대 음성 길이
MIN_DURATION = 0.5        # 초 - 최소 음성 길이 (이하 제외)

# Mel Spectrogram
N_MELS = 128              # Mel 필터 개수
N_FFT = 1024              # FFT 크기
HOP_LENGTH = 512          # Hop 크기
FMIN = 0                  # 최소 주파수 (Hz)
FMAX = 8000               # 최대 주파수 (Hz)

# 계산
MAX_FRAMES = int(MAX_DURATION * SAMPLE_RATE / HOP_LENGTH) + 1  # 최대 프레임 수

# 감정 클래스
EMOTIONS = [
    'ANGRY', 'ANXIOUS', 'DOUBT', 'DRY',
    'FEAR', 'HURRY', 'JOY', 'NEUTRAL',
    'SAD', 'SURPRISE'
]
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
IDX_TO_EMOTION = {i: e for e, i in EMOTION_TO_IDX.items()}
NUM_CLASSES = len(EMOTIONS)

# 파일 경로
TRAIN_CSV = r"C:\Users\PC_1\Desktop\ablehub-model\train.csv"
VAL_CSV = r"C:\Users\PC_1\Desktop\ablehub-model\validation.csv"
TEST_CSV = r"C:\Users\PC_1\Desktop\ablehub-model\test.csv"
WEIGHTS_JSON = r"C:\Users\PC_1\Desktop\ablehub-model\class_weights.json"