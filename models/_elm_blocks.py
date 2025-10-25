
import torch, torch.nn as nn

class ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, k=1, s=1, p=0, g=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=g, bias=False)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.SiLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class IRB(nn.Module):
    def __init__(self, ch, expand_ratio=4):
        super().__init__()
        hid = ch * expand_ratio
        self.pw1 = ConvBNAct(ch, hid, 1, 1, 0)
        self.dw  = ConvBNAct(hid, hid, 3, 1, 1, g=hid)
        self.pw2 = nn.Conv2d(hid, ch, 1, 1, 0, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
    def forward(self, x):
        out = self.bn2(self.pw2(self.dw(self.pw1(x))))
        return x + out

class ASPP(nn.Module):
    def __init__(self, in_ch, out_ch, dilations=(6,12,18)):
        super().__init__()
        self.b0 = ConvBNAct(in_ch, out_ch//4, 1, 1, 0)
        self.b1 = ConvBNAct(in_ch, out_ch//4, 3, 1, dilations[0])
        self.b1.conv.dilation = (dilations[0], dilations[0])
        self.b1.conv.padding  = (dilations[0], dilations[0])
        self.b2 = ConvBNAct(in_ch, out_ch//4, 3, 1, dilations[1])
        self.b2.conv.dilation = (dilations[1], dilations[1])
        self.b2.conv.padding  = (dilations[1], dilations[1])
        self.b3 = ConvBNAct(in_ch, out_ch//4, 3, 1, dilations[2])
        self.b3.conv.dilation = (dilations[2], dilations[2])
        self.b3.conv.padding  = (dilations[2], dilations[2])
        self.proj = ConvBNAct(out_ch, out_ch, 1, 1, 0)
    def forward(self, x):
        import torch
        y = torch.cat([self.b0(x), self.b1(x), self.b2(x), self.b3(x)], dim=1)
        return self.proj(y)

class WaveBlock(nn.Module):
    def __init__(self, drop=0.1):
        super().__init__()
        self.drop = drop
    def forward(self, x):
        if not self.training or self.drop <= 0:
            return x
        B,C,H,W = x.shape
        mask = x.new_ones(B,1,H,1)
        stride = max(2, H//16)
        import random
        for b in range(B):
            for h in range(0, H, stride*2):
                if random.random() < self.drop:
                    mask[b,0,h:h+stride,:] = 0.0
        return x * mask
