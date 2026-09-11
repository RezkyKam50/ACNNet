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

class PrithviFeature(nn.Module):
    def __init__(self, ckpt_path="./pretrained/Prithvi-EO-2.0-tiny-TL/Prithvi_EO_V2_tiny_TL.pt"):
        super().__init__()

        self.encoder = PrithviViT(
            img_size=224,
            patch_size=(1,16,16),
            num_frames=1,
            in_chans=6,
            embed_dim=192,
            depth=12,
            num_heads=3,
            coords_encoding=None,
            coords_scale_learn=True,
        )

        if ckpt_path is not None:
            checkpoint = torch.load(ckpt_path, map_location="cpu")

            if "model" in checkpoint:
                state_dict = checkpoint["model"]
            elif "state_dict" in checkpoint:
                state_dict = checkpoint["state_dict"]
            else:
                state_dict = checkpoint

            msg = self.encoder.load_state_dict(
                state_dict,
                strict=False
            )
            print(msg)

    def forward(self, x):
        feats = self.encoder.forward_features(x)
        feats = self.encoder.prepare_features_for_image_model(feats)
        print(feats.shape)
        return feats
    
