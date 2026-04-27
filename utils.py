import os
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torchvision import models
from PIL import Image


class Connect4VisionModel(nn.Module):
    def __init__(self, num_classes=7):
        super(Connect4VisionModel, self).__init__()
        # CNN Backbone: ResNet18
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        self.embedding_dim = 512

        # GRANDMASTER ARCHITECTURE: 6 Layers, 8 Heads
        # This provides the depth needed for WeakC4 strategic reasoning
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.embedding_dim,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=6)

        # Policy Head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(self.embedding_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.backbone(x)
        b, c, h, w = features.shape
        # Flatten spatial grid into sequence: [Batch, 49, 512]
        x_trans = features.view(b, c, h * w).permute(0, 2, 1)
        x_trans = self.transformer(x_trans)
        # Restore spatial dimensions for pooling
        x_trans = x_trans.permute(0, 2, 1).view(b, c, h, w)
        return self.classifier(x_trans)


class Connect4Dataset(Dataset):
    def __init__(self, data_source, img_dir, transform=None):
        if isinstance(data_source, pd.DataFrame):
            self.data = data_source
        else:
            self.data = pd.read_csv(data_source)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        img_filename = str(self.data.iloc[idx, 0])
        img_name = os.path.join(self.img_dir, img_filename)
        try:
            image = Image.open(img_name).convert("RGB")
        except:
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        label = int(self.data.iloc[idx, 1])
        if self.transform:
            image = self.transform(image)
        return image, label