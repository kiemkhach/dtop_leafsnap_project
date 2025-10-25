
import torch, torch.nn as nn, torch.nn.functional as F

def l2n(x, eps=1e-12):
    return x / (x.norm(p=2, dim=-1, keepdim=True) + eps)

class GeM2d(nn.Module):
    def __init__(self, p=3.0, eps=1e-6, learn_p=True):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1)*p) if learn_p else torch.tensor([p], requires_grad=False)
        self.eps = eps
    def forward(self, x):
        x = x.clamp(min=self.eps).pow(self.p)
        x = F.adaptive_avg_pool2d(x, 1).pow(1.0/self.p)
        return x.squeeze(-1).squeeze(-1)
