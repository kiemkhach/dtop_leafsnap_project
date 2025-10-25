# losses/proxy_anchor.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class ProxyAnchorLoss(nn.Module):
    def __init__(self, num_classes, feat_dim, alpha=32, margin=0.1):
        super().__init__()
        self.alpha = alpha
        self.margin = margin
        self.proxies = nn.Parameter(torch.randn(num_classes, feat_dim))
        nn.init.kaiming_normal_(self.proxies, nonlinearity='linear')

    def forward(self, emb, labels):
        # chuẩn hóa & đồng bộ device/dtype
        emb = F.normalize(emb, dim=1)
        P = self.proxies
        if P.device != emb.device or P.dtype != emb.dtype:
            P = P.to(device=emb.device, dtype=emb.dtype)
        P = F.normalize(P, dim=1)

        # sim score: [B, C]
        S = F.linear(emb, P)  # tương đương emb @ P.t()

        # one-hot theo device của emb
        B, C = S.shape
        y = labels.view(-1, 1)
        one_hot = torch.zeros(B, C, device=emb.device, dtype=emb.dtype)
        one_hot.scatter_(1, y, 1)

        # Proxy-Anchor (dạng phổ biến)
        pos = torch.log1p(torch.sum(torch.exp(-self.alpha*(S - self.margin)) * one_hot, dim=1))
        neg = torch.log1p(torch.sum(torch.exp( self.alpha*(S + self.margin)) * (1 - one_hot), dim=1))
        loss = (pos + neg).mean()
        return loss
