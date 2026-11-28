import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """표준 sinusoidal positional encoding. 학습 파라미터 없음(buffer로 등록)."""
    def __init__(self, d_model, max_len=200):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                              (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x):
        # x: [B, T, d_model]
        T = x.size(1)
        return x + self.pe[:, :T, :]


class CNNTransformerEmotionModel(nn.Module):
    """
    CNN(baseline conv block 1~4, GAP 제거)으로 시간-주파수 특징을 추출한 뒤,
    시간축(T)을 시퀀스로 유지한 채 Transformer Encoder에 통과시켜 시간적 관계를 모델링한다.

    [B,1,128,T]
      -> conv_block1~4 (cnn_bilstm_model.py와 동일 구조, GAP/Dropout/FC 없음)
      -> [B, C, F, T]  (C=256)
      -> Frequency 방향 AdaptiveAvgPool -> [B, C, 1, T]
      -> squeeze + transpose -> [B, T, C]   (d_model=C=256)
      -> Positional Encoding
      -> TransformerEncoder(num_layers, nhead, dim_feedforward)
      -> [B, T, C]
      -> temporal mean pooling -> [B, C]
      -> Dropout -> Linear -> [B, num_classes]
    """
    def __init__(self, num_classes=10, d_model=256, nhead=4, num_layers=2,
                 dim_feedforward=512, dropout=0.3,
                 sanity_input_freq=128, sanity_input_time=94):
        super(CNNTransformerEmotionModel, self).__init__()

        # ---- CNN feature extractor: cnn_bilstm_model.py와 동일한 conv block 정의 복제 ----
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
        )  # baseline과 동일하게 마지막 블록엔 pooling 없음. GAP 없음(시간축 보존).

        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))  # frequency만 1로, time은 유지

        # ---- CNN 출력 채널 수를 더미 입력으로 자동 감지 -> d_model 일치 여부 확인 ----
        with torch.no_grad():
            dummy = torch.zeros(1, 1, sanity_input_freq, sanity_input_time)
            dummy_out = self._extract_cnn_features(dummy)  # [1, C, 1, T]
            cnn_out_channels = dummy_out.shape[1]
        self.cnn_out_channels = cnn_out_channels
        assert cnn_out_channels == d_model, (
            f"CNN 출력 채널({cnn_out_channels})과 d_model({d_model})이 다릅니다. "
            f"conv_block4의 출력 채널 수를 확인하세요."
        )

        self.pos_encoding = PositionalEncoding(d_model, max_len=200)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, num_classes)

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
            print(f"  CNN output: {cnn_out.shape}")

        seq = cnn_out.squeeze(2)                          # [B, C, T]
        seq = seq.transpose(1, 2)                         # [B, T, C]
        if self.verbose:
            print(f"  Sequence: {seq.shape}")

        seq = self.pos_encoding(seq)
        trans_out = self.transformer_encoder(seq)          # [B, T, C]
        if self.verbose:
            print(f"  Transformer output: {trans_out.shape}")

        pooled = trans_out.mean(dim=1)                       # temporal mean pooling -> [B, C]
        pooled = self.dropout(pooled)
        logits = self.fc(pooled)                              # [B, num_classes]
        if self.verbose:
            print(f"  Final: {logits.shape}")
        return logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == '__main__':
    # 단독 실행 시 sanity check: [32,1,128,94] -> [32,10] 확인 + 중간 shape 출력
    model = CNNTransformerEmotionModel(
        num_classes=10, d_model=256, nhead=4, num_layers=2,
        dim_feedforward=512, dropout=0.3,
    )
    model.verbose = True
    x = torch.randn(32, 1, 128, 94)
    print(f"Input: {x.shape}")
    out = model(x)
    assert out.shape == (32, 10), "출력 shape 불일치!"

    criterion = nn.CrossEntropyLoss()
    dummy_labels = torch.randint(0, 10, (32,))
    loss = criterion(out, dummy_labels)
    print(f"loss: {loss.item():.4f}")

    print(f"CNN-Transformer 파라미터 수: {count_parameters(model):,}")
    print("Sanity check 통과")
