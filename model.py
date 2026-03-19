import torch
import torch.nn as nn
from torchvision.models.segmentation.deeplabv3 import ASPP

class BranchedDeepLab(nn.Module):
    def __init__(self, backbone, num_classes, early_exit_channel):
        super().__init__()
        self.backbone = backbone # e.g., ResNet from torchvision
        
        # Early Exit ASPP (attached to an intermediate layer, e.g., layer2)
        self.early_aspp = ASPP(early_exit_channel, [6, 12, 18])
        self.early_classifier = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, num_classes, 1)
        )
        
        # Final Exit ASPP (attached to the final layer)
        self.final_aspp = ASPP(2048, [6, 12, 18]) # Assuming ResNet-50/101
        self.final_classifier = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, num_classes, 1)
        )

    def forward(self, x):
        # Forward pass through backbone (simplified)
        features = self.backbone.conv1(x)
        features = self.backbone.bn1(features)
        features = self.backbone.relu(features)
        features = self.backbone.maxpool(features)
        
        layer1 = self.backbone.layer1(features)
        layer2 = self.backbone.layer2(layer1) # Intermediate features
        
        # Early Exit Branch
        early_features = self.early_aspp(layer2)
        early_out = self.early_classifier(early_features)
        early_out = torch.nn.functional.interpolate(early_out, size=x.shape[-2:], mode='bilinear', align_corners=False)
        
        # Final Exit Branch
        layer3 = self.backbone.layer3(layer2)
        layer4 = self.backbone.layer4(layer3)
        final_features = self.final_aspp(layer4)
        final_out = self.final_classifier(final_features)
        final_out = torch.nn.functional.interpolate(final_out, size=x.shape[-2:], mode='bilinear', align_corners=False)
        
        return early_out, final_out, final_features # Return features for Coreset