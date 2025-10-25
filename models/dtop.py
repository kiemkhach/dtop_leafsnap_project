
import torch, torch.nn as nn, torch.nn.functional as F
import timm, math
from ._elm_blocks import IRB, ASPP, WaveBlock
from ..utils.nn_helpers import GeM2d

class HookGrabber:
    def __init__(self, modules):
        self.outputs = []
        self.hooks = [m.register_forward_hook(self._hook) for m in modules]
    def _hook(self, module, inp, out):
        self.outputs.append(out)
    def remove(self):
        for h in self.hooks: h.remove()

class DToP(nn.Module):
    def __init__(self, embed_dim=1536, k_last=6, local_pool='gap', dpe=True):
        super().__init__()
        self.k_last = k_last
        self.embed_dim = embed_dim
        self.local_pool = local_pool
        self.dpe = dpe

        self.backbone = timm.create_model('vit_base_r50_s16_224', pretrained=True)
        self.hidden_dim = self.backbone.num_features
        blocks = list(self.backbone.blocks)
        self.target_blocks = blocks[-k_last:]

        self.conv_reduce = nn.Conv2d(self.hidden_dim*k_last, self.hidden_dim, 1, 1, 0, bias=False)
        self.bn_reduce = nn.BatchNorm2d(self.hidden_dim)
        self.wave1 = WaveBlock()
        self.irb = IRB(self.hidden_dim, expand_ratio=4)
        self.wave2 = WaveBlock()
        self.aspp = ASPP(self.hidden_dim, out_ch=self.hidden_dim, dilations=(6,12,18))

        self.fc_global = nn.Linear(self.hidden_dim*k_last, embed_dim, bias=True)
        self.fc_local  = nn.Linear(self.hidden_dim, embed_dim, bias=True)
        self.fuse_fc = nn.Linear(embed_dim*2, embed_dim, bias=False)
        self.fuse_bn = nn.BatchNorm1d(embed_dim)
        self.dropout = nn.Dropout(0.2)

        if self.local_pool == 'gem':
            self.gem = GeM2d(p=3.0, learn_p=True)

    def forward(self, x):
        # timm will handle pos_embed interpolation if size != 224
        hooker = HookGrabber(self.target_blocks)
        y = self.backbone.forward_features(x)
        hidden = hooker.outputs
        hooker.remove()
        assert len(hidden) == self.k_last
        B = x.size(0)

        # Global
        cls_list = [h[:,0,:] for h in hidden]
        cls_cat = torch.cat(cls_list, dim=-1)                 # [B, kD]
        u_c = self.fc_global(cls_cat)                         # [B, E]

        # Local
        patch_seq = [h[:,1:,:] for h in hidden]               # [B, Np, D]
        Np = patch_seq[-1].size(1)
        HW = int(math.isqrt(Np))
        assert HW*HW == Np, f"Use square input sizes; got Np={Np}"
        patches_4d = [p.view(B, HW, HW, self.hidden_dim).permute(0,3,1,2) for p in patch_seq]  # [B,D,H,W]*k
        y_cat = torch.cat(patches_4d, dim=1)                  # [B, kD, H, W]
        y_red = self.bn_reduce(self.conv_reduce(y_cat))       # [B, D, H, W]
        y_loc = self.wave2(self.irb(self.wave1(y_red)))
        y_loc = self.aspp(y_loc)                              # [B, D, H, W]

        if self.local_pool == 'gem':
            y_pool = self.gem(y_loc)
        else:
            y_pool = torch.nn.functional.adaptive_avg_pool2d(y_loc, 1).flatten(1)  # GAP

        u_p = self.fc_local(y_pool)                           # [B, E]

        u = torch.cat([u_c, u_p], dim=-1)                     # [B, 2E]
        u = self.dropout(u)
        u = self.fuse_fc(u)
        u = self.fuse_bn(u)
        u = torch.nn.functional.normalize(u, dim=-1)
        return u

def build_dtop(embed_dim=1536, k_last=6, local_pool='gap', dpe=True):
    return DToP(embed_dim=embed_dim, k_last=k_last, local_pool=local_pool, dpe=dpe)
