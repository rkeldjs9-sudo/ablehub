import torch
import torch.nn as nn


class BiLSTMEmotionModel(nn.Module):
    """
    Log-Mel Spectrogram [B, 1, 128, T] 을 시간 순서가 있는 시퀀스로 취급하는 BiLSTM 모델.

    입력 [B, 1, 128, T]
      -> squeeze/transpose로 [B, T, 128] (T개 시간 프레임, 각 프레임은 128차원 Mel 벡터)
      -> Linear projection (128 -> input_size)
      -> BiLSTM (num_layers층, bidirectional)
      -> mean pooling over time
      -> Dropout
      -> Fully Connected -> num_classes
    """
    def __init__(self, num_classes=10, input_size=128, hidden_size=128,
                 num_layers=2, dropout=0.3):
        super(BiLSTMEmotionModel, self).__init__()

        # 입력 feature projection (128 -> input_size). input_size=128이면 사실상
        # 표현력을 보강하는 비선형 투영 역할만 함. 이후 CNN-BiLSTM 등에서
        # 입력 차원이 달라져도 이 층만 바꾸면 되도록 분리해둠.
        self.input_proj = nn.Linear(128, input_size)
        self.proj_relu = nn.ReLU()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, num_classes)  # bidirectional -> *2

    def forward(self, x):
        # x: [B, 1, 128, T]
        x = x.squeeze(1)          # [B, 128, T]
        x = x.transpose(1, 2)     # [B, T, 128]

        x = self.input_proj(x)    # [B, T, input_size]
        x = self.proj_relu(x)

        out, _ = self.lstm(x)     # out: [B, T, hidden_size*2]

        pooled = out.mean(dim=1)  # mean pooling over time -> [B, hidden_size*2]

        pooled = self.dropout(pooled)
        logits = self.fc(pooled)  # [B, num_classes]
        return logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)