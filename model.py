import torch
import torch.nn as nn
import torch.nn.functional as F

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        modules = [
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        ]
        super().__init__(*modules)

class LightweightASPP(nn.Module):
    """
    Implements the 64-channel reduced ASPP from the 'Early-Exit Criteria' paper 
    to heavily reduce FLOPs in the side branches.
    """
    def __init__(self, in_channels, out_channels=64):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.conv2 = ASPPConv(in_channels, out_channels, 6)
        self.conv3 = ASPPConv(in_channels, out_channels, 12)
        self.conv4 = ASPPConv(in_channels, out_channels, 18)
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )
        self.project = nn.Sequential(
            nn.Conv2d(5 * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        res = [self.conv1(x), self.conv2(x), self.conv3(x), self.conv4(x)]
        res.append(self.pool(x).expand_as(res[1]))
        res = torch.cat(res, dim=1)
        return self.project(res)

class EarlyExitBranch(nn.Module):
    def __init__(self, in_channels, num_classes):
        super().__init__()
        self.aspp = LightweightASPP(in_channels, out_channels=64)
        self.classifier = nn.Conv2d(64, num_classes, 1)

    def forward(self, x, target_size):
        x = self.aspp(x)
        x = self.classifier(x)
        return F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)

class MultiBranchDeepLab(nn.Module):
    def __init__(self, backbone, num_classes):
        super().__init__()
        # Backbone Stem
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        
        # ResNet Blocks
        self.layer1 = backbone.layer1 # 3 blocks
        self.layer2 = backbone.layer2 # 4 blocks
        self.layer3 = backbone.layer3 # 6 blocks
        self.layer4 = backbone.layer4 # 3 blocks

        # 5 Early Exits (EE) strategically placed across the blocks
        self.exit1 = EarlyExitBranch(in_channels=256, num_classes=num_classes)  # End of Layer 1
        self.exit2 = EarlyExitBranch(in_channels=512, num_classes=num_classes)  # Mid of Layer 2
        self.exit3 = EarlyExitBranch(in_channels=512, num_classes=num_classes)  # End of Layer 2
        self.exit4 = EarlyExitBranch(in_channels=1024, num_classes=num_classes) # Mid of Layer 3
        self.exit5 = EarlyExitBranch(in_channels=1024, num_classes=num_classes) # End of Layer 3

        # Final Exit (Standard 256-channel ASPP)
        self.final_aspp = LightweightASPP(in_channels=2048, out_channels=256)
        self.final_classifier = nn.Conv2d(256, num_classes, 1)

    def forward(self, x):
        input_shape = x.shape[-2:]
        early_logits = []

        x = self.stem(x)

        # --- Layer 1 ---
        x = self.layer1(x)
        early_logits.append(self.exit1(x, input_shape))

        # --- Layer 2 ---
        for i, block in enumerate(self.layer2):
            x = block(x)
            if i == 1: early_logits.append(self.exit2(x, input_shape)) # Mid
        early_logits.append(self.exit3(x, input_shape))                # End

        # --- Layer 3 ---
        for i, block in enumerate(self.layer3):
            x = block(x)
            if i == 2: early_logits.append(self.exit4(x, input_shape)) # Mid
        early_logits.append(self.exit5(x, input_shape))                # End

        # --- Layer 4 (Final) ---
        x = self.layer4(x)
        final_feats = self.final_aspp(x)
        final_out = self.final_classifier(final_feats)
        final_logits = F.interpolate(final_out, size=input_shape, mode='bilinear', align_corners=False)

        # Returns a LIST of early_logits, the final_logits, and the features for AL diversity
        return early_logits, final_logits, final_feats