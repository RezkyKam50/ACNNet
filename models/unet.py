import math
import torch
import torch.nn as nn

import torch
import torch.nn as nn

class Block(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Block, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn2(x)
        x = self.relu(x)

        return x
    
class DownBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownBlock, self).__init__()
        self.block = Block(in_channels, in_channels)
        self.downscale = nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.block(x)
        x = self.downscale(x)
        x = self.bn(x)
        x = self.relu(x)
        return x
    
class UpBlockWithSkip(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpBlockWithSkip, self).__init__()
        self.block = Block(in_channels, in_channels)
        self.up_conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        
    def forward(self, x, skip):
        x = torch.cat([x, skip], dim=1)
        x = self.block(x)
        x = self.up_conv(x)
        x = self.batch_norm(x)
        x = self.relu(x)
        return x
    
class UpBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(UpBlock, self).__init__()
        self.block = Block(in_channels, in_channels)
        self.up_conv = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.batch_norm = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.block(x)
        x = self.up_conv(x)
        x = self.batch_norm(x)
        x = self.relu(x)
        return x


class UNet(nn.Module):
    def __init__(self, in_channels, out_channels, unet_encoder_size=None):
        super(UNet, self).__init__()

        if unet_encoder_size is None:
            unet_encoder_size = in_channels * 128

        # Encoder
        self.down1 = DownBlock(in_channels, in_channels*4) # 6 -> 24, 224 -> 112
        self.down2 = DownBlock(in_channels*4, in_channels*16) # 24 -> 96, 112 -> 56
        self.down3 = DownBlock(in_channels*16, in_channels*64) # 96 -> 384, 56 -> 28
        self.down4 = DownBlock(in_channels*64, unet_encoder_size) # 384 -> 768, 28 -> 14
        
        # Bottleneck
        self.bottleneck = Block(unet_encoder_size, unet_encoder_size)
        
        # Decoder
        self.up1 = UpBlockWithSkip(2*unet_encoder_size, in_channels*64) # 768 -> 384, 14 -> 28
        self.up2 = UpBlockWithSkip(2*in_channels*64, in_channels*16) # 384 -> 96, 28 -> 56
        self.up3 = UpBlockWithSkip(2*in_channels*16, in_channels*4) # 96 -> 24, 56 -> 112
        self.up4 = UpBlockWithSkip(2*in_channels*4, in_channels) # 24 -> 6, 112 -> 224
        
        self.out = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)

    def get_water_feats(self, optical):
        blue        = optical[:, 1:2]    # B2
        green       = optical[:, 2:3]    # B3
        red_edge1   = optical[:, 4:5]    # B5
        red_edge2   = optical[:, 5:6]    # B6
        broad_nir   = optical[:, 7:8]    # B8
        swir1       = optical[:, 11:12]  # SWIR1
        swir2       = optical[:, 12:13]  # B12
        red         = optical[:, 3:4]    # Red

        # Classical RM
        ndvi        = (broad_nir - red) / (broad_nir + red + 1e-6) # flooded veggies
        mndwi1      = (green - swir1) / (green + swir1 + 1e-6)
        mndwi2      = (green - swir2) / (green + swir2 + 1e-6)

        return torch.cat([ndvi, mndwi1, mndwi2], dim=1)
        
    def forward(self, sar, optical, dem, pw):
        # x = self.get_water_feats(optical)
        # note: were not using sar, dem and pw since the gt annotation is covered by cloud.
        SIXB_IDX    = [1, 2, 3, 7, 11, 12]  # Blue, Green, Red, Broad NIR, SWIR-1, SWIR-2
        EXT_IDX     =      [0, 4, 5, 6, 8]  # Coastal, RedEdge-1, RedEdge-2, RedEdge-3, Narrow-NIR
        CLOUD_IDX   =              [9, 10]  # Water Vapor, Cirrus
        # ext somewhat unreliable

        # opt         = self.get_water_feats(optical)
        x = optical[:, SIXB_IDX, :, :]
        # Encoder
        x1 = self.down1(x)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        
        # Bottleneck
        x = self.bottleneck(x4)
        
        # Decoder
        x = self.up1(x, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        
        x = self.out(x)
        return x