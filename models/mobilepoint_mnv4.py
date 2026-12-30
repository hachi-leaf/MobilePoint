"""MobilePointV4: exact active stride-8 prefix of the MNv4 Conv-Large checkpoint.
Pure PyTorch inference, without the unused later stages or external downloads.
"""
from collections import OrderedDict
import torch
from torch import nn
import torch.nn.functional as F


def _conv(cin, cout, k, stride=1, groups=1):
    return nn.Conv2d(cin, cout, k, stride, k//2, groups=groups, bias=False)


def _unit(cin, cout, k, stride=1, depthwise=False, relu=True):
    return nn.Sequential(OrderedDict([
        ('conv', _conv(cin,cout,k,stride,cin if depthwise else 1)),
        ('bn', nn.BatchNorm2d(cout)),
        ('activation',nn.ReLU() if relu else nn.Identity()),
    ]))


class Edge(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_exp=_conv(24,96,3,2)
        self.bn1=nn.BatchNorm2d(96)
        self.conv_pwl=_conv(96,48,1)
        self.bn2=nn.BatchNorm2d(48)

    def forward(self,x):
        return self.bn2(self.conv_pwl(F.relu(self.bn1(self.conv_exp(x)))))


class UniversalBlock(nn.Module):
    def __init__(self,cin,k,stride):
        super().__init__()
        self.dw_start=_unit(cin,cin,3,depthwise=True,relu=False)
        self.pw_exp=_unit(cin,4*cin,1)
        self.dw_mid=_unit(4*cin,4*cin,k,stride,depthwise=True)
        self.pw_proj=_unit(4*cin,96,1,relu=False)
        self.skip=(stride==1 and cin==96)

    def forward(self,x):
        r=self.pw_proj(self.dw_mid(self.pw_exp(self.dw_start(x))))
        return x+r if self.skip else r


class ConvLarge8(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_stem=_conv(1,24,3,2)
        self.bn1=nn.BatchNorm2d(24)
        self.blocks=nn.Sequential(nn.Sequential(Edge()),nn.Sequential(UniversalBlock(48,5,2),UniversalBlock(96,3,1)))
    def forward(self,x):
        return self.blocks(F.relu(self.bn1(self.conv_stem(x))))


class MobilePointV4(nn.Module):
    def __init__(self):
        super().__init__()
        self.grid_size=8
        self.backbone=ConvLarge8()
        self.adapt=nn.Sequential(nn.Conv2d(96,128,3,padding=1),nn.ReLU())
        def head(n):return nn.Sequential(nn.Conv2d(128,256,3,padding=1),nn.ReLU(),nn.Conv2d(256,n,1))
        self.det_head=head(65)
        self.desc_head=head(256)

    def features(self,x):return self.adapt(self.backbone(x))
    def detector_logits(self,x):return self.det_head(self.features(x))
    def prob_map(self,x):return F.pixel_shuffle(self.detector_logits(x).softmax(1)[:,:64],8)[:,0]
    def forward(self,x):
        f=self.features(x);raw=self.desc_head(f)
        return self.det_head(f),F.normalize(raw,p=2,dim=1,eps=1.e-12),raw
