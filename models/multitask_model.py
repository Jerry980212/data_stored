import torch
import torch.nn as nn
import torchvision.models as models

class MultiTaskModel(nn.Module):
    def __init__(self):
        super(MultiTaskModel, self).__init__()
        # U-Net style decoder for rain segmentation
        self.encoder = models.resnet34(pretrained=True)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 1, kernel_size=1)  # Output for rain segmentation
        )
        # Classifiers for additional tasks
        self.classifier_light = nn.Linear(512, 2)  # Left/right light intensity
        self.classifier_illumination = nn.Linear(512, 2)  # Front/top illumination
        self.classifier_scene = nn.Linear(512, 4)  # Driving scene classification

    def forward(self, x):
        # Encoder output
        features = self.encoder(x)
        segmentation_output = self.decoder(features)
        # Classification outputs
        light_output = self.classifier_light(features.view(features.size(0), -1))
        illumination_output = self.classifier_illumination(features.view(features.size(0), -1))
        scene_output = self.classifier_scene(features.view(features.size(0), -1))
        return segmentation_output, light_output, illumination_output, scene_output
