import torch
import torch.nn as nn

from ml.datasets.labels import NUM_CLASSES

class PianoNoteCNN(nn.Module):
    def __init__(self, num_classes = NUM_CLASSES):
        super().__init__()
        self.encoder = nn.Sequential(
            #Blok 1
            nn.Conv2d(in_channels=1, out_channels=16,kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d((3,2)),

            #Blok 2
            nn.Conv2d(in_channels=16, out_channels=32,kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d((2,2)),
            nn.Dropout2d(0.2),

            #Blok 3
            nn.Conv2d(in_channels=32, out_channels=64,kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d((2,2)),
            nn.Dropout2d(0.2)  
        )
        self.classifier = nn.Sequential(
            nn.Linear(in_features=2304, out_features=128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(in_features=128,out_features=NUM_CLASSES)
        )
    def forward(self, x):
        x = self.encoder(x)
        x_avg = x.mean(dim = -1)
        x_max = x.amax(dim = -1)
        x = torch.cat([x_avg, x_max], dim=1)
        x = x.flatten(start_dim=1)
        return self.classifier(x)
