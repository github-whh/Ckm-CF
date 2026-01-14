r""" The proposed CRNet
"""

import torch
import torch.nn as nn
from collections import OrderedDict
import torch.nn.functional as F
from utils import logger

__all__ = ["csinet"]


class CSiNet(nn.Module):
    def __init__(self, residual_num=2, reduction=4):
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
        self.residual_blocks = nn.ModuleList([
            self.make_residual_block() for _ in range(residual_num)
        ])

        self.final_conv = nn.Conv2d(2, 2, kernel_size=3, padding=1)
        self.sigmoid = nn.Sigmoid()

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

    def forward(self, x, prior1, prior2):
        x = self.initial_conv(x)
        encoded = self.encoder(x)
        x = self.decoder_fc(encoded)
        x = x.view(-1, 2, 32, 32)
        shortcut = x
        for residual_block in self.residual_blocks:
            residual = residual_block(x)
            x = shortcut + residual
            x = F.leaky_relu(x)
            shortcut = x
        x = self.final_conv(x)
        x = self.sigmoid(x)
        return x


def csinet(reduction=4):
    r""" Create a proposed CRNet.

    :param reduction: the reciprocal of compression ratio
    :return: an instance of CRNet
    """

    model = CSiNet(reduction=reduction)
    return model
