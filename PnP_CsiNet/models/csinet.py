from numpy import negative
import torchvision
import torch
import torch.nn as nn
from collections import OrderedDict
import torch.nn.functional as F
from utils import logger

__all__ = ["csinet"]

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


class CSiNet(nn.Module):
    def __init__(self, residual_num=2, reduction=4):
        super(CSiNet, self).__init__()
        self.encoded_dim = 2048 // reduction
        super(CSiNet, self).__init__()
        self.initial_conv = nn.Sequential(
            nn.Conv2d(2, 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(2),
            nn.LeakyReLU()
        )
        
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2048, self.encoded_dim)
        )
        
        self.decoder_fc = nn.Linear(self.encoded_dim, 2048)
        if reduction > 64:
            self.c_conv = FeatureMaskFusion()
        else:
            self.c_conv = ConvBN(3, 2, 5)
        self.residual_blocks = nn.ModuleList([
            self.make_residual_block() for _ in range(residual_num)
        ])

        self.final_conv = nn.Conv2d(2, 2, kernel_size=3, padding=1)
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
                
    def make_residual_block(self):
        return nn.Sequential(
            nn.Conv2d(2, 8, kernel_size=3, padding=1),
            nn.BatchNorm2d(8),
            nn.LeakyReLU(),
            
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(),
            
            nn.Conv2d(16, 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(2)
        )
        
    def forward(self, x, angle_prior, delay_prior):
        n, c, h, w = x.detach().size()

        x = self.initial_conv(x)
        out = self.encoder(x)

        out = self.decoder_fc(out).view(n, c, h, w)
        soft_mask, _ = generate_soft_mask(
            angle_prior, delay_prior, x.shape, 
            temperature=10.0, threshold=0.01
        )
        refined_mask = self.mask_refine(soft_mask)  # (B, 1, H, W)
        out = torch.cat([out, refined_mask], dim=1)  # Concatenate mask as an additional channel
        out = self.c_conv(out)
        shortcut = out
        for residual_block in self.residual_blocks:
            residual = residual_block(out)
            out = shortcut + residual
            out = F.leaky_relu(out)
            shortcut = out
        out = self.final_conv(out)
        out = self.sigmoid(out)
        return out


def csinet(reduction=4):
    model = CSiNet(reduction=reduction)
    return model
