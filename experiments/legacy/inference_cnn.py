import os
import sys
import torch
import librosa
import numpy as np
import torchaudio.transforms as T

sys.stdout.reconfigure(encoding='utf-8')
import config
from cnn_model import EmotionCNN

MODEL_PATH = r"C:\Users\PC_1\Desktop\ablehub-model\best_cnn_model.pt"

# 모델 로딩 (전역)
_model = None
_device = None

def load_model():
    global _model, _device
    if _model is not None:
        return _model, _device
    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _model = EmotionCNN(num_classes=config.NUM_CLASSES, dropout=0.3)
    _model.load_state_dict(torch.load(MODEL_PATH, map_location=_device))
    _model.to(_device)
    _model.eval()
    return _model, _device

def preprocess_audio(audio_path):
    # 1. 로딩
    audio_np, sr = librosa.load(audio_path, sr=None, mono=False)
    waveform = torch.from_numpy(audio_np).float()
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)

    # 2. Mono 변환
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # 3. Resample
    if sr != config.SAMPLE_RATE:
        resampler = T.Resample(orig_freq=sr, new_freq=config.SAMPLE_RATE)
        waveform = resampler(waveform)

    # 4. 길이 정규화
    max_samples = int(config.MAX_DURATION * config.SAMPLE_RATE)
    min_samples = int(config.MIN_DURATION * config.SAMPLE_RATE)
    if waveform.shape[1] < min_samples:
        waveform = torch.nn.functional.pad(waveform, (0, min_samples - waveform.shape[1]))
    if waveform.shape[1] > max_samples:
        waveform = waveform[:, :max_samples]
    if waveform.shape[1] < max_samples:
        waveform = torch.nn.functional.pad(waveform, (0, max_samples - waveform.shape[1]))

    # 5. Mel Spectrogram
    mel_transform = T.MelSpectrogram(
        sample_rate=config.SAMPLE_RATE,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH,
        n_mels=config.N_MELS,
        f_min=config.FMIN,
        f_max=config.FMAX,
    )
    amplitude_to_db = T.AmplitudeToDB()
    mel_spec = mel_transform(waveform)
    log_mel = amplitude_to_db(mel_spec)

    # 6. 정규화
    mean = log_mel.mean()
    std = log_mel.std()
    log_mel = (log_mel - mean) / (std + 1e-9)

    return log_mel.unsqueeze(0)  # [1, 1, 128, 94]

def predict_emotion(audio_path):
    model, device = load_model()

    # 전처리
    input_tensor = preprocess_audio(audio_path).to(device)

    # 추론
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    # 결과
    pred_idx = probabilities.argmax().item()
    predicted_emotion = config.IDX_TO_EMOTION[pred_idx]
    confidence = probabilities[pred_idx].item()

    prob_dict = {
        config.IDX_TO_EMOTION[i]: round(probabilities[i].item(), 4)
        for i in range(config.NUM_CLASSES)
    }

    return {
        'predicted_emotion': predicted_emotion,
        'confidence': round(confidence, 4),
        'probabilities': prob_dict
    }

if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("사용법: py inference_cnn.py <wav_path>")
        sys.exit(1)
    wav_path = sys.argv[1]
    if not os.path.exists(wav_path):
        print(f"파일 없음: {wav_path}")
        sys.exit(1)
    result = predict_emotion(wav_path)
    print(f"예측 감정: {result['predicted_emotion']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"\n감정별 확률:")
    for emotion, prob in sorted(result['probabilities'].items(), key=lambda x: -x[1]):
        print(f"  {emotion}: {prob:.4f}")