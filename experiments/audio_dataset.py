import os
import sys
import torch
import librosa
import numpy as np
import torchaudio.transforms as T
import pandas as pd
from torch.utils.data import Dataset, DataLoader

sys.stdout.reconfigure(encoding='utf-8')
import config


class AudioEmotionDataset(Dataset):
    def __init__(self, csv_path, augment=False):
        self.df = pd.read_csv(csv_path)
        self.augment = augment

        # 유효한 파일만 필터링
        valid_mask = self.df['audio_path'].apply(os.path.exists)
        invalid = (~valid_mask).sum()
        if invalid > 0:
            print(f"[WARNING] 존재하지 않는 파일 {invalid}개 제외")
        self.df = self.df[valid_mask].reset_index(drop=True)

        # Mel Spectrogram 변환기
        self.mel_transform = T.MelSpectrogram(
            sample_rate=config.SAMPLE_RATE,
            n_fft=config.N_FFT,
            hop_length=config.HOP_LENGTH,
            n_mels=config.N_MELS,
            f_min=config.FMIN,
            f_max=config.FMAX,
        )
        self.amplitude_to_db = T.AmplitudeToDB()

        print(f"Dataset 로딩 완료: {len(self.df)}개 (augment={augment})")

    def __len__(self):
        return len(self.df)

    def load_audio(self, audio_path):
        # torchaudio 대신 librosa 사용
        try:
            audio_np, sr = librosa.load(audio_path, sr=None, mono=False)
        except Exception as e:
            print(f"[ERROR] librosa.load 실패: {audio_path} | {e}")
            return None, None

        # numpy -> torch
        waveform = torch.from_numpy(audio_np).float()
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)

        # Mono 변환
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample
        if sr != config.SAMPLE_RATE:
            resampler = T.Resample(orig_freq=sr, new_freq=config.SAMPLE_RATE)
            waveform = resampler(waveform)

        return waveform, config.SAMPLE_RATE

    def normalize_length(self, waveform):
        max_samples = int(config.MAX_DURATION * config.SAMPLE_RATE)
        min_samples = int(config.MIN_DURATION * config.SAMPLE_RATE)
        length = waveform.shape[1]

        if length < min_samples:
            pad = min_samples - length
            waveform = torch.nn.functional.pad(waveform, (0, pad))

        if waveform.shape[1] > max_samples:
            waveform = waveform[:, :max_samples]

        if waveform.shape[1] < max_samples:
            pad = max_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad))

        return waveform

    def augment_audio(self, waveform):
        if np.random.random() < 0.5:
            shift = np.random.randint(-1600, 1600)
            waveform = torch.roll(waveform, shift, dims=1)
        if np.random.random() < 0.3:
            noise = torch.randn_like(waveform) * 0.005
            waveform = waveform + noise
        return waveform

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        audio_path = row['audio_path']
        emotion = row['emotion']
        label = config.EMOTION_TO_IDX[emotion]

        # 1. 오디오 로딩
        waveform, sr = self.load_audio(audio_path)
        if waveform is None:
            print(f"[ERROR] 로딩 실패, zero tensor 반환: {audio_path}")
            max_samples = int(config.MAX_DURATION * config.SAMPLE_RATE)
            waveform = torch.zeros(1, max_samples)

        # 2. 길이 정규화
        waveform = self.normalize_length(waveform)

        # 3. 데이터 증강 (Train만)
        if self.augment:
            waveform = self.augment_audio(waveform)

        # 4. Log-Mel Spectrogram
        mel_spec = self.mel_transform(waveform)
        log_mel = self.amplitude_to_db(mel_spec)

        # 5. 표준화
        mean = log_mel.mean()
        std = log_mel.std()
        log_mel = (log_mel - mean) / (std + 1e-9)

        return log_mel, label


def get_dataloaders(batch_size=32, num_workers=0):
    train_dataset = AudioEmotionDataset(config.TRAIN_CSV, augment=True)
    val_dataset = AudioEmotionDataset(config.VAL_CSV, augment=False)
    test_dataset = AudioEmotionDataset(config.TEST_CSV, augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader, test_loader