import torch.nn.functional as F
import torch
import torch.nn as nn
from torch import Tensor
import numpy as np
from typing import Tuple
from models.prtihvi_mae import PrithviViT

from models.ac_mixer import MLPMixer
from extra.golu import GoLUTriton
import random, math
 
from loguru import logger
 

class PrithviFeature(nn.Module):
    def __init__(self,
                 ckpt_path="./pretrained/Prithvi-EO-2.0-tiny-TL/Prithvi_EO_V2_tiny_TL.pt"):
        super().__init__()
        self.encoder = PrithviViT(
            img_size=224,
            patch_size=(1,16,16),
            num_frames=1,
            in_chans=6,
            embed_dim=192,
            depth=12,
            num_heads=3,
        )
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        if "model" in checkpoint:
            state_dict = checkpoint["model"]
        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint
        encoder_state = {}
        for k, v in state_dict.items():
            if k.startswith("encoder."):
                encoder_state[k[len("encoder."):]] = v
        for k in ["pos_embed"]:
            if k in encoder_state:
                if encoder_state[k].shape != self.encoder.state_dict()[k].shape:
                    print(f"Removing incompatible key: {k}")
                    del encoder_state[k]

        msg = self.encoder.load_state_dict(
            encoder_state,
            strict=False
        )
        print(msg)

    def forward(self, x):
        feats = self.encoder.forward_features(x)
        feats = self.encoder.prepare_features_for_image_model(feats) # returns 12 features
        return feats

class RandomHalfDropoutLayer(nn.Module):
    def __init__(self, dropout_prob=2/3):
        self.dropout_prob = dropout_prob
        super(RandomHalfDropoutLayer, self).__init__()
    def forward(self, x):
        if not self.training or self.dropout_prob == 0:
            return x   
        batch_size, num_channels, _, _ = x.size()
        half_channels = num_channels // 2
        strategies = torch.empty(batch_size, 1, 1, 1, device=x.device).uniform_(0, 1)
        mask_prob = self.dropout_prob / 2
        strategies = torch.where(strategies < mask_prob, torch.tensor(0, device=x.device), strategies)
        strategies = torch.where((strategies >= mask_prob) & (strategies < 2 * mask_prob), torch.tensor(1, device=x.device), strategies)
        strategies = torch.where(strategies >= 2 * mask_prob, torch.tensor(2, device=x.device), strategies)
        upper_mask = torch.ones_like(x)
        lower_mask = torch.ones_like(x)
        upper_mask[:, :half_channels, :, :] = 0
        lower_mask[:, half_channels:, :, :] = 0
        x = torch.where(strategies == 0, x * lower_mask * 2, x)
        x = torch.where(strategies == 1, x * upper_mask * 2, x)
         
        return x

class GradualHypernetProjection(nn.Module):
    def __init__(self, in_channels, out_channels, hidden_factor=2, reduction_steps=2, use_hypernet=True):
        super().__init__()
        self.use_hypernet = use_hypernet
        self.stages = nn.ModuleList()
        self.to_out = nn.ModuleList()
        hyper_dim = in_channels * reduction_steps
        channels = in_channels

        for _ in range(reduction_steps):
            next_channels = max(out_channels * hidden_factor, channels // 2)
            self.stages.append(nn.Conv2d(channels, next_channels, 1))
            self.to_out.append(nn.Conv2d(next_channels, out_channels, 1))
            channels = next_channels

        self.final = nn.Conv2d(channels, out_channels, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)

        if use_hypernet:
            self.hyper = nn.Sequential(
                nn.Linear(in_channels, hyper_dim),
                nn.ReLU(inplace=True),
                nn.Linear(hyper_dim, len(self.stages) + 1),
            )

    def forward(self, x):
        b, c, _, _ = x.shape
        if self.use_hypernet:
            context = self.pool(x).view(b, c)
            gates = torch.sigmoid(self.hyper(context))
        feats = []
        out = x
        for i, stage in enumerate(self.stages):
            out = stage(out)
            feats.append(out)
        output = self.final(out)
        if self.use_hypernet:
            output = output * gates[:, -1].view(b, 1, 1, 1)
        for i, (feat, proj) in enumerate(zip(feats, self.to_out)):
            feat_out = proj(feat)
            if feat_out.shape[-2:] != output.shape[-2:]:
                feat_out = F.interpolate(feat_out, size=output.shape[-2:], mode="bilinear", align_corners=False)
            weight = gates[:, i].view(b, 1, 1, 1) if self.use_hypernet else 1.0
            output = output + weight * feat_out
        return output

class GhostModule(nn.Module):
    def __init__(self, inp, oup, kernel_size=1, ratio=2, dw_size=3, stride=1):
        super(GhostModule, self).__init__()
        self.oup = oup
        init_channels = math.ceil(oup / ratio)
        new_channels = init_channels*(ratio-1)

        self.primary_conv = nn.Sequential(
            nn.Conv2d(inp, init_channels, kernel_size, stride, kernel_size//2, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True)
        )
        self.cheap_operation = nn.Sequential(
            nn.Conv2d(init_channels, new_channels, dw_size, 1, dw_size//2, groups=init_channels, bias=False),
            nn.BatchNorm2d(new_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x1 = self.primary_conv(x)
        x2 = self.cheap_operation(x1)
        out = torch.cat([x1,x2], dim=1)
        return out[:,:self.oup,:,:]

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, hft=True):
        super().__init__()
        self.conv = nn.Sequential(
            GhostModule(in_channels, out_channels, kernel_size, 2),
            nn.InstanceNorm2d(out_channels)
        )
        self.hft = hft
        if hft:
            self.register_buffer("perm1", torch.randperm(out_channels))
            self.register_buffer("perm2", torch.randperm(out_channels))
            self.nl = GoLUTriton(1,1,1)

    def forward(self, x):
        x = self.conv(x)
        if self.hft:
            x1 = x[:, self.perm1, :, :]
            x2 = x[:, self.perm2, :, :]
            x = self.nl(x1) + self.nl(x2)
        return x

class PrithviGroupFusion(nn.Module):
    def __init__(self, num_layers=3, embed_dim=192):
        super().__init__()
        self.num_layers = num_layers
        self.embed_dim = embed_dim
        combined = embed_dim * num_layers  # 576

        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(combined, combined // 4),
            nn.ReLU(inplace=True),
            nn.Linear(combined // 4, combined),
            nn.Sigmoid(),
        )

    def forward(self, feats, indices):
        # stack selected layers
        stack = torch.stack([feats[i] for i in indices], dim=0)  # (3, B, 192, 14, 14)
        b = stack.shape[1]
        # build context: flatten layers into channel dim
        context = stack.permute(1, 0, 2, 3, 4).reshape(b, -1, stack.shape[3], stack.shape[4])  # (B, 576, 14, 14)
        # channel-wise gates: (B, 576) → reshape to (B, 3, 192, 1, 1)
        w = self.channel_gate(context)                                    # (B, 576)
        w = w.view(b, self.num_layers, self.embed_dim, 1, 1)              # (B, 3, 192, 1, 1)
        # weighted sum across layers
        stack_b = stack.permute(1, 0, 2, 3, 4)                           # (B, 3, 192, 14, 14)
        group = (stack_b * w).sum(dim=1)                                  # (B, 192, 14, 14)
        return group


class CrosslayerAttention(nn.Module):
    def __init__(self, base_channels, heads, dropout):
        super().__init__()
        self.scale_attn = nn.MultiheadAttention(
            embed_dim=base_channels,
            num_heads=heads,
            batch_first=True
        )
        self.scale_query = nn.Parameter(torch.zeros(1, 1, base_channels))
        self.dropout = nn.Dropout2d(dropout)
        nn.init.trunc_normal_(self.scale_query, std=0.02)
    
    def forward(self, feats: list):
        B, C, H, W = feats[0].shape
        tokens = torch.stack(feats, dim=1)                           
        tokens = tokens.permute(0, 3, 4, 1, 2).reshape(B*H*W, len(feats), C)  
        query = self.scale_query.expand(B*H*W, -1, -1)               
        attn_out, _ = self.scale_attn(query=query, key=tokens, value=tokens)
        attn_out = attn_out.squeeze(1)                             
        attn_out = attn_out.reshape(B, H, W, C).permute(0, 3, 1, 2)  

        return self.dropout(attn_out)


class Projection(nn.Module):
    def __init__(self, 
                in_channels,
                out_channels,
                GradNet,
                gated
        ):
        super().__init__()
        if GradNet:
            self.conv = GradualHypernetProjection(in_channels=in_channels, out_channels=out_channels, use_hypernet=gated)
        else: 
            self.conv = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x):
        return self.conv(x)

class ACNSegmenter(nn.Module):
    def __init__(self, 
                in_channels, 
                num_classes, 
                stages=[2, 4, 8, 16, 32],
                base_channels=32, 
                vit_dropout=0.33, 
                mha_dropout=0.25, 
                mha_heads=4, 
                prithvi_enc_dim=192,
                hft=True,
                GradNet=True,
                HN_GatedGN=True,
                CLMHA_Enc=True,
                CLMHA_Dec=True,
                PrototypeAttnLoss=False,
                UltradeepSupervise=False,
                Prithvi=True,
                Prithvi_GF=True,
                Prithvi_Refine_Feat=True
        ):
        super().__init__()

        assert not Prithvi_GF or Prithvi, \
            "Prithvi_GF=True requires Prithvi=True"
        assert not Prithvi_Refine_Feat or Prithvi, \
            "Prithvi_Refine_Feat=True requires Prithvi=True"
        assert base_channels % mha_heads == 0, \
            f"mha_heads={mha_heads} must divide base_channels={base_channels} evenly"
        assert 0.0 <= vit_dropout <= 1.0, \
            f"vit_dropout must be in [0, 1], got {vit_dropout}"
        assert 0.0 <= mha_dropout <= 1.0, \
            f"mha_dropout must be in [0, 1], got {mha_dropout}"
        
        for idx, num in enumerate(stages):
            logger.info(f"Stage E|D {idx}: {num*base_channels}")

        self.base_channels = base_channels
        self.num_classes = num_classes
        self.UDS = UltradeepSupervise
        
        # Define channel dimensions using stages for consistency
        # enc1: base_channels
        # enc2: base_channels * stages[0]
        # enc3: base_channels * stages[1]
        # enc4: base_channels * stages[2]
        # enc5: base_channels * stages[3]
        # bottleneck: base_channels * stages[4]

        # Encoder blocks
        self.enc_block1 = ConvBlock(in_channels, base_channels, hft=hft)      
        self.enc_block2 = ConvBlock(base_channels, base_channels * stages[0], hft=hft)  
        self.enc_block3 = ConvBlock(base_channels * stages[0], base_channels * stages[1], hft=hft)  
        self.enc_block4 = ConvBlock(base_channels * stages[1], base_channels * stages[2], hft=hft)  
        self.enc_block5 = ConvBlock(base_channels * stages[2], base_channels * stages[3], hft=hft) 
        self.pool = nn.MaxPool2d(2)
        
        # Bottleneck
        self.bottleneck = nn.Sequential(
            ConvBlock(base_channels * stages[3], base_channels * stages[4], hft=hft),
            ConvBlock(base_channels * stages[4], base_channels * stages[4], hft=hft)
        )

        # Decoder blocks  
        # dec1: base_channels * stages[3] (combines bottleneck + enc5)
        # dec2: base_channels * stages[2] (combines dec1 + enc4)
        # dec3: base_channels * stages[1] (combines dec2 + enc3)
        # dec4: base_channels * stages[0] (combines dec3 + enc2)
        # dec5: base_channels (combines dec4 + enc1)
        self.dec_block1 = ConvBlock(base_channels * stages[4] + base_channels * stages[3], 
                                     base_channels * stages[3], hft=hft)
        self.dec_block2 = ConvBlock(base_channels * stages[3] + base_channels * stages[2], 
                                     base_channels * stages[2], hft=hft)
        self.dec_block3 = ConvBlock(base_channels * stages[2] + base_channels * stages[1], 
                                     base_channels * stages[1], hft=hft)
        self.dec_block4 = ConvBlock(base_channels * stages[1] + base_channels * stages[0], 
                                     base_channels * stages[0], hft=hft)
        self.dec_block5 = ConvBlock(base_channels * stages[0] + base_channels, 
                                     base_channels, hft=hft)

        # ACN-style output projections
        self.output_proj_enc1 = Projection(base_channels, num_classes, GradNet, HN_GatedGN)         
        self.output_proj_enc2 = Projection(base_channels * stages[0], num_classes, GradNet, HN_GatedGN)    
        self.output_proj_enc3 = Projection(base_channels * stages[1], num_classes, GradNet, HN_GatedGN)  
        self.output_proj_enc4 = Projection(base_channels * stages[2], num_classes, GradNet, HN_GatedGN)  
        self.output_proj_enc5 = Projection(base_channels * stages[3], num_classes, GradNet, HN_GatedGN)  
        self.output_proj_bottleneck = Projection(base_channels * stages[4], num_classes, GradNet, HN_GatedGN)  
        self.output_proj_dec1 = Projection(base_channels * stages[3], num_classes, GradNet, HN_GatedGN)  
        self.output_proj_dec2 = Projection(base_channels * stages[2], num_classes, GradNet, HN_GatedGN)   
        self.output_proj_dec3 = Projection(base_channels * stages[1], num_classes, GradNet, HN_GatedGN)    
        self.output_proj_dec4 = Projection(base_channels * stages[0], num_classes, GradNet, HN_GatedGN)      
        self.output_proj_dec5 = Projection(base_channels, num_classes, GradNet, HN_GatedGN)          
  
        # Intermediate Proj. for MHA
        self.intermediate_proj_enc1 = nn.Conv2d(base_channels, base_channels, kernel_size=1)
        self.intermediate_proj_enc2 = nn.Conv2d(base_channels * stages[0], base_channels, kernel_size=1)
        self.intermediate_proj_enc3 = nn.Conv2d(base_channels * stages[1], base_channels, kernel_size=1)
        self.intermediate_proj_enc4 = nn.Conv2d(base_channels * stages[2], base_channels, kernel_size=1)
        self.intermediate_proj_enc5 = nn.Conv2d(base_channels * stages[3], base_channels, kernel_size=1)
        self.intermediate_proj_bottleneck = nn.Conv2d(base_channels * stages[4], base_channels, kernel_size=1)
        self.intermediate_proj_dec1 = nn.Conv2d(base_channels * stages[3], base_channels, kernel_size=1)
        self.intermediate_proj_dec2 = nn.Conv2d(base_channels * stages[2], base_channels, kernel_size=1)
        self.intermediate_proj_dec3 = nn.Conv2d(base_channels * stages[1], base_channels, kernel_size=1)
        self.intermediate_proj_dec4 = nn.Conv2d(base_channels * stages[0], base_channels, kernel_size=1)
        self.intermediate_proj_dec5 = nn.Conv2d(base_channels, base_channels, kernel_size=1)
        
        # Prithvi
        self.Use_Prithvi = Prithvi
        self.Prithvi_GF = Prithvi_GF
        self.Prithvi_Refine_Feat = Prithvi_Refine_Feat
        if Prithvi:
            self.prithvi = PrithviFeature()
            self.change_prithvi_trainability(False)
            # Per-group projections: 12 features split into 4 groups of 3
            # group 0 (layers 0-2)  -> inject at dec3 / enc3 level (base_channels * stages[1])
            # group 1 (layers 3-5)  -> inject at dec2 / enc4 level (base_channels * stages[2])
            # group 2 (layers 6-8)  -> inject at dec1 / enc5 level (base_channels * stages[3])
            # group 3 (layers 9-11) -> inject at bottleneck        (base_channels * stages[4])
            self.prithvi_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(prithvi_enc_dim, base_channels * stages[1],  1),
                    nn.BatchNorm2d(base_channels * stages[1]),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(prithvi_enc_dim, base_channels * stages[2],  1),
                    nn.BatchNorm2d(base_channels * stages[2]),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(prithvi_enc_dim, base_channels * stages[3], 1),
                    nn.BatchNorm2d(base_channels * stages[3]),
                    nn.ReLU(inplace=True),
                ),
                nn.Sequential(
                    nn.Conv2d(prithvi_enc_dim, base_channels * stages[4], 1),
                    nn.BatchNorm2d(base_channels * stages[4]),
                    nn.ReLU(inplace=True),
                ),
            ])
            if Prithvi_Refine_Feat:
                self.prithvi_refine = nn.ModuleList([
                    nn.Sequential(
                        nn.Conv2d(base_channels * stages[1], base_channels * stages[1], 
                                 3, padding=1, groups=base_channels * stages[1], bias=False),
                        nn.BatchNorm2d(base_channels * stages[1]),
                        nn.ReLU(inplace=True),
                    ),
                    nn.Sequential(
                        nn.Conv2d(base_channels * stages[2], base_channels * stages[2], 
                                 3, padding=1, groups=base_channels * stages[2], bias=False),
                        nn.BatchNorm2d(base_channels * stages[2]),
                        nn.ReLU(inplace=True),
                    ),
                    nn.Sequential(
                        nn.Conv2d(base_channels * stages[3], base_channels * stages[3], 
                                 3, padding=1, groups=base_channels * stages[3], bias=False),
                        nn.BatchNorm2d(base_channels * stages[3]),
                        nn.ReLU(inplace=True),
                    ),
                    nn.Sequential(
                        nn.Conv2d(base_channels * stages[4], base_channels * stages[4], 
                                 3, padding=1, groups=base_channels * stages[4], bias=False),
                        nn.BatchNorm2d(base_channels * stages[4]),
                        nn.ReLU(inplace=True),
                    ),
                ])
            self.prithvi_fusion = nn.ModuleList([
                PrithviGroupFusion(num_layers=3, embed_dim=192) for _ in range(4)
            ])
            self.prithvi_fuse_bottleneck = nn.Sequential(
                nn.Conv2d(base_channels * stages[4] * 2, base_channels * stages[4], 3, padding=1),
                nn.BatchNorm2d(base_channels * stages[4]),
                nn.ReLU(inplace=True),
            )
            self.p3_dp = RandomHalfDropoutLayer(vit_dropout)
            self.p2_dp = RandomHalfDropoutLayer(vit_dropout)
            self.p1_dp = RandomHalfDropoutLayer(vit_dropout)
            self.p0_dp = RandomHalfDropoutLayer(vit_dropout)

        self.CLMHA_Enc = CLMHA_Enc
        self.CLMHA_Dec = CLMHA_Dec
        if CLMHA_Enc:
            self.enc_cla = CrosslayerAttention(base_channels, mha_heads, mha_dropout)
            # Prototype output: Return raw feature maps instead of logits for CLMHA
            if PrototypeAttnLoss:
                self.enc_cla_op = nn.Conv2d(base_channels, base_channels, 3, 1, 1)
            else:
                self.enc_cla_op = nn.Conv2d(base_channels, num_classes, 1)
        if CLMHA_Dec:
            self.dec_cla = CrosslayerAttention(base_channels, mha_heads, mha_dropout)
            if PrototypeAttnLoss:
                self.dec_cla_op = nn.Conv2d(base_channels, base_channels, 3, 1, 1)
            else:
                self.dec_cla_op = nn.Conv2d(base_channels, num_classes, 1)
 

    def change_prithvi_trainability(self, trainable):
        "for freeze / unfreeze fine tuning"
        for param in self.prithvi.parameters():
            param.requires_grad = trainable

    def _fuse_prithvi_group(self, feats, indices, proj, refine, target_size, group_idx):
        group = self.prithvi_fusion[group_idx](feats, indices)
        group = proj(group)
        group = F.interpolate(group, size=target_size, mode='bilinear', align_corners=False)
        group = refine(group) if self.Prithvi_Refine_Feat else group
        return group

    def forward(self, sar, optical, dem, pw):
        x = optical

        # Encoder path
        enc1 = self.enc_block1(x)                       # [B, C,   H,    W   ]
        enc2 = self.enc_block2(self.pool(enc1))          # [B, 2C,  H/2,  W/2 ]
        enc3 = self.enc_block3(self.pool(enc2))          # [B, 4C,  H/4,  W/4 ]
        enc4 = self.enc_block4(self.pool(enc3))          # [B, 8C,  H/8,  W/8 ]
        enc5 = self.enc_block5(self.pool(enc4))          # [B, 16C, H/16, W/16]

        if self.Use_Prithvi:
            prithvi_feats = self.prithvi(optical)            # 12 x (B, 192, 14, 14)
            if self.Prithvi_GF:
                p0 = self._fuse_prithvi_group(prithvi_feats, [0, 1, 2],   self.prithvi_proj[0], self.prithvi_refine[0], target_size=(enc3.shape[2], enc3.shape[3]), group_idx=0)
                p1 = self._fuse_prithvi_group(prithvi_feats, [3, 4, 5],   self.prithvi_proj[1], self.prithvi_refine[1], target_size=(enc4.shape[2], enc4.shape[3]), group_idx=1)
                p2 = self._fuse_prithvi_group(prithvi_feats, [6, 7, 8],   self.prithvi_proj[2], self.prithvi_refine[2], target_size=(enc5.shape[2], enc5.shape[3]), group_idx=2)
                p3 = self._fuse_prithvi_group(prithvi_feats, [9, 10, 11], self.prithvi_proj[3], self.prithvi_refine[3], target_size=(enc5.shape[2] // 2, enc5.shape[3] // 2), group_idx=3)
            else:
                p0 = self.prithvi_proj[0](
                    torch.stack([prithvi_feats[i] for i in [0, 1, 2]], dim=0).mean(0)
                )
                p0 = F.interpolate(p0, size=(enc3.shape[2], enc3.shape[3]), mode='bilinear', align_corners=False)
                p0 = self.prithvi_refine[0](p0) if self.Prithvi_Refine_Feat else p0
                p1 = self.prithvi_proj[1](
                    torch.stack([prithvi_feats[i] for i in [3, 4, 5]], dim=0).mean(0)
                )
                p1 = F.interpolate(p1, size=(enc4.shape[2], enc4.shape[3]), mode='bilinear', align_corners=False)
                p1 = self.prithvi_refine[1](p1) if self.Prithvi_Refine_Feat else p1
                p2 = self.prithvi_proj[2](
                    torch.stack([prithvi_feats[i] for i in [6, 7, 8]], dim=0).mean(0)
                )
                p2 = F.interpolate(p2, size=(enc5.shape[2], enc5.shape[3]), mode='bilinear', align_corners=False)
                p2 = self.prithvi_refine[2](p2) if self.Prithvi_Refine_Feat else p2
                p3 = self.prithvi_proj[3](
                    torch.stack([prithvi_feats[i] for i in [9, 10, 11]], dim=0).mean(0)
                )
                p3 = F.interpolate(p3, size=(enc5.shape[2] // 2, enc5.shape[3] // 2), mode='bilinear', align_corners=False)
                p3 = self.prithvi_refine[3](p3) if self.Prithvi_Refine_Feat else p3

            # Bottleneck: concat CNN + prithvi group 3, fuse
            cnn_bottleneck = self.bottleneck(self.pool(enc5))           # [B, 32C, H/32, W/32]
            bottleneck = self.prithvi_fuse_bottleneck(
                self.p3_dp(torch.cat([cnn_bottleneck, p3], dim=1))                 # [B, 64C, H/32, W/32]
            )                                                            # [B, 32C, H/32, W/32]
            # Decoder path
            # dec1: prithvi group 2 added to enc5 skip connection
            bn_up = F.interpolate(bottleneck, scale_factor=2, mode='bilinear', align_corners=False)
            dec1 = self.dec_block1(self.p2_dp(torch.cat([bn_up, enc5 + p2], dim=1)))   # [B, 16C, H/16, W/16]
            # dec2: prithvi group 1 added to enc4 skip connection
            d1_up = F.interpolate(dec1, scale_factor=2, mode='bilinear', align_corners=False)
            dec2 = self.dec_block2(self.p1_dp(torch.cat([d1_up, enc4 + p1], dim=1)))   # [B, 8C,  H/8,  W/8 ]
            # dec3: prithvi group 0 added to enc3 skip connection
            d2_up = F.interpolate(dec2, scale_factor=2, mode='bilinear', align_corners=False)
            dec3 = self.dec_block3(self.p0_dp(torch.cat([d2_up, enc3 + p0], dim=1)))   # [B, 4C,  H/4,  W/4 ]
            # dec4 and dec5: no prithvi injection (shallow enough)
            d3_up = F.interpolate(dec3, scale_factor=2, mode='bilinear', align_corners=False)
            dec4 = self.dec_block4(torch.cat([d3_up, enc2], dim=1))         # [B, 2C,  H/2,  W/2 ]
            d4_up = F.interpolate(dec4, scale_factor=2, mode='bilinear', align_corners=False)
            dec5 = self.dec_block5(torch.cat([d4_up, enc1], dim=1))         # [B, C,   H,    W   ]
        else:
            bottleneck = self.bottleneck(self.pool(enc5))
            bn_up = F.interpolate(bottleneck, scale_factor=2, mode='bilinear', align_corners=False)
            dec1 = self.dec_block1(torch.cat([bn_up, enc5], dim=1))   
            d1_up = F.interpolate(dec1, scale_factor=2, mode='bilinear', align_corners=False)
            dec2 = self.dec_block2(torch.cat([d1_up, enc4], dim=1))
            d2_up = F.interpolate(dec2, scale_factor=2, mode='bilinear', align_corners=False)
            dec3 = self.dec_block3(torch.cat([d2_up, enc3], dim=1))
            d3_up = F.interpolate(dec3, scale_factor=2, mode='bilinear', align_corners=False)
            dec4 = self.dec_block4(torch.cat([d3_up, enc2], dim=1))         
            d4_up = F.interpolate(dec4, scale_factor=2, mode='bilinear', align_corners=False)
            dec5 = self.dec_block5(torch.cat([d4_up, enc1], dim=1))      

        # ACN aggregation: sum all projections at full resolution
        target_size = x.shape[2:]
        enc1_feat        = self.output_proj_enc1(enc1)
        enc2_feat        = F.interpolate(self.output_proj_enc2(enc2),            size=target_size, mode='bilinear', align_corners=False)
        enc3_feat        = F.interpolate(self.output_proj_enc3(enc3),            size=target_size, mode='bilinear', align_corners=False)
        enc4_feat        = F.interpolate(self.output_proj_enc4(enc4),            size=target_size, mode='bilinear', align_corners=False)
        enc5_feat        = F.interpolate(self.output_proj_enc5(enc5),            size=target_size, mode='bilinear', align_corners=False)
        dec1_feat        = F.interpolate(self.output_proj_dec1(dec1),            size=target_size, mode='bilinear', align_corners=False)
        dec2_feat        = F.interpolate(self.output_proj_dec2(dec2),            size=target_size, mode='bilinear', align_corners=False)
        dec3_feat        = F.interpolate(self.output_proj_dec3(dec3),            size=target_size, mode='bilinear', align_corners=False)
        dec4_feat        = F.interpolate(self.output_proj_dec4(dec4),            size=target_size, mode='bilinear', align_corners=False)
        dec5_feat        = self.output_proj_dec5(dec5)

        if self.UDS: # return tuple, each depth gets their loss!
            enc_skips = (\
                enc1_feat , \
                enc2_feat , \
                enc3_feat , \
                enc4_feat , \
                enc5_feat , 
            )
            dec_skips = (\
                dec1_feat , \
                dec2_feat , \
                dec3_feat , \
                dec4_feat , \
                dec5_feat 
            ) 
        else:
            enc_skips = \
                enc1_feat + \
                enc2_feat + \
                enc3_feat + \
                enc4_feat + \
                enc5_feat 
            dec_skips = \
                dec1_feat + \
                dec2_feat + \
                dec3_feat + \
                dec4_feat + \
                dec5_feat 

        # Convention: attn loss always at last and second-last index.
        if self.CLMHA_Enc and self.CLMHA_Dec:
            enc_ls = [
                F.interpolate(self.intermediate_proj_enc1(enc1), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_enc2(enc2), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_enc3(enc3), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_enc4(enc4), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_enc5(enc5), size=target_size, mode="bilinear")
            ]
            enc_attn = self.enc_cla_op(self.enc_cla(enc_ls))
            dec_ls = [
                F.interpolate(self.intermediate_proj_dec1(dec1), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_dec2(dec2), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_dec3(dec3), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_dec4(dec4), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_dec5(dec5), size=target_size, mode="bilinear")
            ]
            dec_attn = self.dec_cla_op(self.dec_cla(dec_ls))
            out = ()
            if self.UDS: out = out + enc_skips + dec_skips + (enc_attn,) + (dec_attn,)
            else:
                out = (
                    dec5_feat, 
                    enc_skips, 
                    enc_attn, 
                    dec_skips, 
                    dec_attn
                )
            return out

        elif self.CLMHA_Enc:
            enc_ls = [
                F.interpolate(self.intermediate_proj_enc1(enc1), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_enc2(enc2), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_enc3(enc3), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_enc4(enc4), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_enc5(enc5), size=target_size, mode="bilinear")
            ]
            enc_attn = self.enc_cla_op(self.enc_cla(enc_ls))
            out = ()
            if self.UDS: out = out + enc_skips + dec_skips + (enc_attn,)
            else:
                out = (
                    dec5_feat, 
                    enc_skips, 
                    dec_skips, 
                    enc_attn
                )
            return out # Include decoder skips.
        elif self.CLMHA_Dec:
            dec_ls = [
                F.interpolate(self.intermediate_proj_dec1(dec1), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_dec2(dec2), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_dec3(dec3), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_dec4(dec4), size=target_size, mode="bilinear"),
                F.interpolate(self.intermediate_proj_dec5(dec5), size=target_size, mode="bilinear")
            ]
            dec_attn = self.dec_cla_op(self.dec_cla(dec_ls))
            out = ()
            if self.UDS: out = out + dec_skips + (dec_attn,)
            else:
                out = (
                    dec5_feat, 
                    dec_skips, 
                    dec_attn
                )
            return out
        else:
            return dec5_feat

        # output = output + \
        #     enc1_feat + \
        #     enc2_feat + \
        #     enc3_feat + \
        #     enc4_feat + \
        #     enc5_feat + \
        #     bottleneck_feat + \
        #     dec1_feat + \
        #     dec2_feat + \
        #     dec3_feat + \
        #     dec4_feat + \
        #     dec5_feat
  

        # else:
        #     out = self.norm(output)
        
        # if self.OutProj:
        #     return self.out_c(out) # [B, BC, 224, 224] > [B, NC, 224, 224]
        # else:
        #     return out # [B, BC, 224, 224]




