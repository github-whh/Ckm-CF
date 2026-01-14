r""" Improved CLNet with Adaptive Compression and Mask-Guided Decoder
Key: 
1. Separate encoders and decoders for high/low importance regions
2. Decoder explicitly uses mask for region-aware reconstruction
"""
from numpy import negative
import torchvision
import torch
import torch.nn as nn
from collections import OrderedDict
import torch.nn.functional as F

from utils import logger

__all__ = ["clnet"]

class FeatureMaskFusion(nn.Module):
    def __init__(self):
        super(FeatureMaskFusion, self).__init__()

        self.feature_branch = nn.Sequential(
            ConvBN(2, 4, 3),
            nn.LeakyReLU(negative_slope=0.3, inplace=True),
            ConvBN(4, 2, 3)
        )
        self.mask_branch = nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1),
            nn.LeakyReLU(negative_slope=0.3, inplace=True),
            nn.Conv2d(4, 2, 1)
        )
        self.attention = nn.Sequential(
            nn.Conv2d(2, 2, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """x: [B, 3, H, W]"""
        features = x[:, :2, :, :]  # [B, 2, H, W]
        mask = x[:, 2:3, :, :]     # [B, 1, H, W]
        feat_out = self.feature_branch(features)  # [B, 2, H, W]
        mask_out = self.mask_branch(mask)         # [B, 2, H, W]
        attention = self.attention(mask_out)  # [B, 2, H, W]
        out = feat_out * attention + mask_out * (1 - attention)
        return out

class hsigmoid(nn.Module):
    def forward(self, x):
        out = F.relu6(x + 3, inplace=True) / 6
        return out

class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.bn = nn.BatchNorm2d(out_planes,eps=1e-5, momentum=0.01, affine=True) if bn else None
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu is not None:
            x = self.relu(x)
        return x

def generate_soft_mask(angle_prior, delay_prior, shape, temperature=10.0, threshold=0.01):
    n, c, h, w = shape
    if angle_prior.dim() == 2:
        angle_prior_2d = angle_prior.unsqueeze(1).unsqueeze(2).expand(n, 1, h, w)
    if delay_prior.dim() == 2:
        delay_prior_2d = delay_prior.unsqueeze(1).unsqueeze(3).expand(n, 1, h, w)
    combined_prior = angle_prior_2d * delay_prior_2d
    soft_mask = torch.sigmoid(temperature * (combined_prior - threshold))
    return soft_mask, combined_prior

class ConvBN(nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, groups=1):
        if not isinstance(kernel_size, int):
            padding = [(i - 1) // 2 for i in kernel_size]
        else:
            padding = (kernel_size - 1) // 2
        super(ConvBN, self).__init__(OrderedDict([
            ('conv', nn.Conv2d(in_planes, out_planes, kernel_size, stride,
                               padding=padding, groups=groups, bias=False)),
            ('bn', nn.BatchNorm2d(out_planes))
        ]))

class CRBlock(nn.Module):
    def __init__(self):
        super(CRBlock, self).__init__()
        self.path1 = nn.Sequential(OrderedDict([
            ('conv3x3', ConvBN(2, 7, 3)),
            ('relu1', nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ('conv1x9', ConvBN(7, 7, [1, 3])),
            ('relu2', nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ('conv9x1', ConvBN(7, 7, [3, 1])),
        ]))
        self.path2 = nn.Sequential(OrderedDict([
            ('conv1x5', ConvBN(2, 7, [1, 5])),
            ('relu', nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ('conv5x1', ConvBN(7, 7, [5, 1])),
        ]))
        self.conv1x1 = ConvBN(7 * 2, 2, 1)
        self.identity = nn.Identity()
        self.relu = nn.LeakyReLU(negative_slope=0.3, inplace=True)

    def forward(self, x):
        identity = self.identity(x)
        out1 = self.path1(x)
        out2 = self.path2(x)
        out = torch.cat((out1, out2), dim=1)
        out = self.relu(out)
        out = self.conv1x1(out)
        out = self.relu(out + identity)
        return out

class ChannelPool(nn.Module):
    def forward(self, x):
        return torch.cat( (torch.max(x,1)[0].unsqueeze(1), torch.mean(x,1).unsqueeze(1)), dim=1 )

class SpatialGate(nn.Module):
    def __init__(self):
        super(SpatialGate, self).__init__()
        kernel_size = 3
        self.compress = ChannelPool()
        self.spatial = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size-1) // 2, relu=False)
    def forward(self, x):
        x_compress = self.compress(x)
        x_out = self.spatial(x_compress)
        scale = torch.sigmoid(x_out) # broadcasting
        return x * scale

class SELayer(nn.Module):
    def __init__(self, channel, reduction=16):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class CLNet(nn.Module):
    def __init__(self, reduction=4):
        super(CLNet, self).__init__()
        total_size, in_channel, w, h = 2048, 2, 32, 32
        logger.info(f'reduction={reduction}')
        self.encoder1 = nn.Sequential(OrderedDict([
            ("conv3x3_bn", ConvBN(in_channel, 2, 3)),
            ("relu1", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ("conv1x9_bn", ConvBN(2, 2, [1, 9])),
            ("relu2", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ("conv9x1_bn", ConvBN(2, 2, [9, 1])),
        ]))
        self.encoder2 = ConvBN(in_channel, 32, 1)
        self.encoder_conv = nn.Sequential(OrderedDict([
            ("relu1", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ("conv1x1_bn", ConvBN(34, 2, 1)),
            ("relu2", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
        ]))
        self.sa = SpatialGate()
        self.se = SELayer(32)
        self.replace_efc = nn.Conv1d(total_size,total_size // reduction,1)

        self.replace_dfc = nn.ConvTranspose1d(total_size // reduction,total_size,1)
        if reduction > 64:
            decoder = OrderedDict([
                ("fusion", FeatureMaskFusion()),
                ("conv5x5_bn", ConvBN(2, 2, 5)),
                ("relu", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
                ("CRBlock1", CRBlock()),
                ("CRBlock2", CRBlock())
            ])
        else:
            decoder = OrderedDict([
                ("conv5x5_bn", ConvBN(3, 2, 5)),
                ("relu", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
                ("CRBlock1", CRBlock()),
                ("CRBlock2", CRBlock())
            ])
        self.decoder_feature = nn.Sequential(decoder)
        self.sigmoid = nn.Sigmoid()
        self.hsig= hsigmoid()

        self.mask_refine = nn.Sequential(
                nn.Conv2d(1, 4, 3, padding=1),
                nn.LeakyReLU(negative_slope=0.3, inplace=True),
                nn.Conv2d(4, 1, 1),
                nn.Sigmoid()
            )
        
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x, angle_prior, delay_prior):
        n, c, h, w = x.detach().size()

        encode1 = self.encoder1(x)
        encode1 = self.sa(encode1)
        encode2 = self.encoder2(x)
        encode2 = self.se(encode2)
        out = torch.cat((encode1, encode2), dim=1)
        out = self.encoder_conv(out)
        
        out = out.view(n, -1)
        out = out.unsqueeze(2) 
        out = self.replace_efc(out)

        out = self.replace_dfc(out).view(n, c, h, w)
        
        soft_mask, _ = generate_soft_mask(
            angle_prior, delay_prior, x.shape,
            temperature=10.0, threshold=0.01
        )
        refined_mask = self.mask_refine(soft_mask)
        out = torch.cat((out, refined_mask), dim=1)
        out = self.decoder_feature(out)
        out = self.hsig(out)

        return out

def clnet(reduction=256):
    model = CLNet(reduction=reduction)
    return model
