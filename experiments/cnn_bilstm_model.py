import torch
import torch.nn as nn


class CNNBiLSTMEmotionModel(nn.Module):
    """
    CNN(baseline conv block 1~4, GAP 제거)으로 시간-주파수 특징을 추출한 뒤,
    시간축(T)을 시퀀스로 유지한 채 BiLSTM에 통과시켜 시간적 패턴을 추가로 학습한다.

    [B,1,128,T]
      -> conv_block1~4 (baseline과 동일 구조, GAP/Dropout/FC 없음)
      -> [B, C, F, T]  (C=256, F=16, T는 입력 길이에 따라 결정)
      -> Frequency 방향 AdaptiveAvgPool -> [B, C, 1, T]
      -> squeeze + transpose -> [B, T, C]
      -> BiLSTM(input_size=C, hidden_size, num_layers, bidirectional)
      -> [B, T, hidden_size*2]
      -> temporal mean pooling -> [B, hidden_size*2]
      -> Dropout -> Linear -> [B, num_classes]
    """
    def __init__(self, num_classes=10, hidden_size=128, num_layers=2, dropout=0.3,
                 sanity_input_freq=128, sanity_input_time=94):
        super(CNNBiLSTMEmotionModel, self).__init__()

        # ---- CNN feature extractor: baseline EmotionCNN의 conv_block 1~4와 동일 구조 ----
        # (cnn_model.py의 EmotionCNN을 직접 재사용하지 않는 이유: 그 클래스는 GAP+FC까지
        #  포함된 완결된 분류기라 중간 feature map을 뽑을 수 없음. 기존 파일은 손대지 않고,
        #  동일한 conv block 정의만 이 파일 안에 복제해서 feature extractor로 사용)
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv_block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.conv_block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )  # baseline과 동일하게 마지막 블록엔 pooling 없음. GAP는 여기서 적용하지 않음(시간축 보존).

        # Frequency(H) 방향만 1로 축소하고 Time(W) 방향은 입력 그대로 유지.
        # AdaptiveAvgPool2d의 output_size에 None을 주면 해당 축은 크기를 바꾸지 않는다.
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))

        # ---- CNN 출력 채널 수를 더미 입력으로 자동 감지 -> BiLSTM input_size로 사용 ----
        with torch.no_grad():
            dummy = torch.zeros(1, 1, sanity_input_freq, sanity_input_time)
            dummy_out = self._extract_cnn_features(dummy)  # [1, C, 1, T]
            cnn_out_channels = dummy_out.shape[1]
        self.cnn_out_channels = cnn_out_channels

        self.lstm = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)

        self.verbose = False  # sanity check 때만 True로 켜서 중간 shape을 출력

    def _extract_cnn_features(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = self.conv_block4(x)      # [B, C, F, T]
        x = self.freq_pool(x)        # [B, C, 1, T]
        return x

    def forward(self, x):
        cnn_out = self._extract_cnn_features(x)          # [B, C, 1, T]
        if self.verbose:
            print(f"  CNN output (freq-pooled): {cnn_out.shape}")

        seq = cnn_out.squeeze(2)                          # [B, C, T]
        seq = seq.transpose(1, 2)                         # [B, T, C]
        if self.verbose:
            print(f"  Sequence (BiLSTM input): {seq.shape}")

        lstm_out, _ = self.lstm(seq)                       # [B, T, hidden*2]
        if self.verbose:
            print(f"  BiLSTM output: {lstm_out.shape}")

        pooled = lstm_out.mean(dim=1)                       # temporal mean pooling -> [B, hidden*2]
        pooled = self.dropout(pooled)
        logits = self.fc(pooled)                             # [B, num_classes]
        return logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # 단독 실행 시 sanity check: [32,1,128,94] -> [32,10] 확인 + 중간 shape 출력
    model = CNNBiLSTMEmotionModel(num_classes=10, hidden_size=128, num_layers=2, dropout=0.3)
    model.verbose = True
    x = torch.randn(32, 1, 128, 94)
    print(f"Input: {x.shape}")
    out = model(x)
    print(f"Output: {out.shape}")
    print(f"CNN-BiLSTM 파라미터 수: {count_parameters(model):,}")
    assert out.shape == (32, 10), "출력 shape 불일치!"
    print("Sanity check 통과")
