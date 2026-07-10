import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleCNNv2(nn.Module):
    """
    Final Test Accuracy on unseen subjects: 79.20%

    After augmentation and Otsu's thresholding
        Final Test Accuracy on unseen subjects: 90.62%
    """
    def __init__(self, in_channels=1, num_classes=10):
        super(SimpleCNNv2, self).__init__()

        # Block 1: Input (1, 64, 64) -> Conv (32, 62, 62) -> BatchNorm -> Pool (32, 31, 31)
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 2: Input (32, 31, 31) -> Conv (64, 29, 29) -> BatchNorm -> Pool (64, 14, 14)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 3: Input (64, 14, 14) -> Conv (64, 12, 12) -> BatchNorm -> Pool (64, 6, 6)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully Connected Layers
        # Flattened size calculation: 64 channels * 6 * 6 spatial size = 2304
        self.fc1 = nn.Linear(64 * 6 * 6, 128)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Convolutional Feature Extraction with Batch Norm applied BEFORE ReLU
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))

        # Flatten (batch_size, 2304)
        x = x.view(x.size(0), -1)

        # Classification Head
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        # Returns raw logits
        return x