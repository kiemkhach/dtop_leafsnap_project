
import torch, torch.nn as nn
import timm
from ..utils.nn_helpers import GeM2d

class ResNetGlobal(nn.Module):
    def __init__(self, backbone_name='resnet50', embed_dim=1536, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, features_only=True, out_indices=[-1])
        ch = self.backbone.feature_info[-1]['num_chs']
        self.pool = GeM2d()
        self.fc   = nn.Linear(ch, embed_dim, bias=False)
        self.bn   = nn.BatchNorm1d(embed_dim)
    def forward(self, x):
        feats = self.backbone(x)[0]        # [B, C, H, W]
        g = self.pool(feats)               # [B, C]
        z = self.fc(g)                     # [B, E]
        z = self.bn(z)
        z = torch.nn.functional.normalize(z, dim=-1)
        return z

def build_resnet(embed_dim=1536):
    return ResNetGlobal(embed_dim=embed_dim)
