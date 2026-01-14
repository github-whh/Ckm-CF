r""" Improved CRNet with Adaptive Compression and Mask-Guided Decoder
Key: 
1. Separate encoders and decoders for high/low importance regions
2. Decoder explicitly uses mask for region-aware reconstruction
"""
from numpy import negative
import torchvision
import torch
import torch.nn as nn
from collections import OrderedDict

from utils import logger

__all__ = ["crnet"]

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
            ('conv1x9', ConvBN(7, 7, [1, 9])),
            ('relu2', nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ('conv9x1', ConvBN(7, 7, [9, 1])),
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

class CRNet(nn.Module):
    def __init__(self, reduction=4):
        super(CRNet, self).__init__()
        total_size, in_channel, w, h = 2048, 2, 32, 32
        logger.info(f'reduction={reduction}')
        self.encoder1 = nn.Sequential(OrderedDict([
            ("conv3x3_bn", ConvBN(in_channel, 2, 3)),
            ("relu1", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ("conv1x9_bn", ConvBN(2, 2, [1, 9])),
            ("relu2", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ("conv9x1_bn", ConvBN(2, 2, [9, 1])),
        ]))
        self.encoder2 = ConvBN(in_channel, 2, 3)
        self.encoder_conv = nn.Sequential(OrderedDict([
            ("relu1", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
            ("conv1x1_bn", ConvBN(4, 2, 1)),
            ("relu2", nn.LeakyReLU(negative_slope=0.3, inplace=True)),
        ]))
        self.encoder_fc = nn.Linear(total_size, total_size // reduction)

        self.decoder_fc = nn.Linear(total_size // reduction, total_size)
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
        encode2 = self.encoder2(x)
        out = torch.cat((encode1, encode2), dim=1)
        out = self.encoder_conv(out)
        out = self.encoder_fc(out.view(n, -1))

        out = self.decoder_fc(out).view(n, c, h, w)
        soft_mask, _ = generate_soft_mask(
            angle_prior, delay_prior, x.shape, 
            temperature=10.0, threshold=0.01
        )
        refined_mask = self.mask_refine(soft_mask)  # (B, 1, H, W)
        out = torch.cat([out, refined_mask], dim=1)  # Concatenate mask as an additional channel
        out = self.decoder_feature(out)
        out = self.sigmoid(out)
        return out


def crnet(reduction=4):
    model = CRNet(reduction=reduction)
    return model
