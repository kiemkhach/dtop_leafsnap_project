
import torch, torch.nn as nn

def pairwise_dist(x):
    x_norm = (x**2).sum(dim=1, keepdim=True)
    d = x_norm + x_norm.t() - 2 * x @ x.t()
    return d.clamp(min=0)

class BatchHardTriplet(nn.Module):
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin
    def forward(self, emb, labels):
        d = pairwise_dist(emb)
        labels = labels.view(-1,1)
        mask_pos = (labels == labels.t())
        mask_neg = ~mask_pos
        d_pos = d.clone(); d_pos[~mask_pos] = -1e9; d_pos.fill_diagonal_(-1e9)
        hardest_pos, _ = d_pos.max(dim=1)
        d_neg = d.clone(); d_neg[~mask_neg] = 1e9
        hardest_neg, _ = d_neg.min(dim=1)
        loss = torch.relu(hardest_pos - hardest_neg + self.margin).mean()
        return loss
