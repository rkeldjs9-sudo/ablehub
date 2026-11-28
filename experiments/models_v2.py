import torch
import torch.nn as nn


# ============================================================
# exp5: Squeeze-and-Excitation CNN
# ============================================================

class SEBlock(nn.Module):
    """Squeeze-and-Excitation block: 채널별 중요도를 학습해서 재가중"""
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        reduced = max(channels // reduction, 4)  # 채널이 작을 때 0이 되는 것 방지
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        y = self.avg_pool(x).view(b, c)      # squeeze: [B, C]
        y = self.fc(y).view(b, c, 1, 1)       # excitation: [B, C, 1, 1]
        return x * y                           # 채널별 재가중


class SEEmotionCNN(nn.Module):
    """기존 EmotionCNN + conv_block2~4에 SE block 추가"""
    def __init__(self, num_classes=10, dropout=0.3, se_reduction=16):
        super(SEEmotionCNN, self).__init__()

        # block1: 기존과 동일, SE 없음
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        # block2: conv-bn-relu -> SE -> maxpool
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.se2 = SEBlock(64, reduction=se_reduction)
        self.pool2 = nn.MaxPool2d(2, 2)

        # block3
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.se3 = SEBlock(128, reduction=se_reduction)
        self.pool3 = nn.MaxPool2d(2, 2)

        # block4: pooling 없음 (기존과 동일)
        self.conv4 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.se4 = SEBlock(256, reduction=se_reduction)

        self.relu = nn.ReLU()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.conv_block1(x)

        x = self.relu(self.bn2(self.conv2(x)))
        x = self.se2(x)
        x = self.pool2(x)

        x = self.relu(self.bn3(self.conv3(x)))
        x = self.se3(x)
        x = self.pool3(x)

        x = self.relu(self.bn4(self.conv4(x)))
        x = self.se4(x)

        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ============================================================
# exp6: Residual (Skip Connection) CNN
# ============================================================

class ResidualBlock2D(nn.Module):
    """Conv3x3(main) + Conv1x1(shortcut) 결합. MaxPool은 블록 밖에서 별도 적용"""
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock2D, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(out_channels)

        self.shortcut_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.shortcut_bn = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU()

    def forward(self, x):
        main = self.bn(self.conv(x))
        shortcut = self.shortcut_bn(self.shortcut_conv(x))
        out = self.relu(main + shortcut)
        return out


class ResidualEmotionCNN(nn.Module):
    """기존 EmotionCNN + block2~4에 residual(skip) connection 추가"""
    def __init__(self, num_classes=10, dropout=0.3):
        super(ResidualEmotionCNN, self).__init__()

        # block1: 기존과 동일, residual 없음
        self.conv_block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.res_block2 = ResidualBlock2D(32, 64)
        self.pool2 = nn.MaxPool2d(2, 2)

        self.res_block3 = ResidualBlock2D(64, 128)
        self.pool3 = nn.MaxPool2d(2, 2)

        self.res_block4 = ResidualBlock2D(128, 256)
        # block4는 baseline과 동일하게 pooling 없음

        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.conv_block1(x)

        x = self.res_block2(x)
        x = self.pool2(x)

        x = self.res_block3(x)
        x = self.pool3(x)

        x = self.res_block4(x)

        x = self.global_avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x


# ============================================================
# 공통 유틸
# ============================================================

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)