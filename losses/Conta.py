import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeLoss(nn.Module):
    def __init__(self, num_classes: int, temperature: float = 0.1, loss_type: str = "cosine"):
        """
        Args:
            num_classes:  number of semantic classes
            temperature:  scaling factor for contrastive variant
            loss_type:    'mse' | 'cosine' | 'contrastive'
        """
        super().__init__()
        self.num_classes = num_classes
        self.temperature = temperature
        self.loss_type   = loss_type

    def compute_prototypes(
        self,
        features: torch.Tensor,   # (B, C, H, W)
        labels:   torch.Tensor,   # (B, H, W)  long
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            prototypes  : (num_classes, C)   mean embedding per class
            valid_mask  : (num_classes,) bool  which classes appear in this batch
        """
        B, C, H, W = features.shape

        # flatten → (B*H*W, C) and (B*H*W,)
        flat_feats  = features.permute(0, 2, 3, 1).reshape(-1, C)
        flat_labels = labels.reshape(-1)                              # (B*H*W,)

        prototypes = torch.zeros(self.num_classes, C, device=features.device)
        valid_mask = torch.zeros(self.num_classes, dtype=torch.bool,  device=features.device)

        for cls in range(self.num_classes):
            mask = flat_labels == cls          # (B*H*W,)
            if mask.sum() > 0:
                prototypes[cls] = flat_feats[mask].mean(dim=0)
                valid_mask[cls] = True

        return prototypes, valid_mask

    # ------------------------------------------------------------------
    def forward(
        self,
        raw_features: torch.Tensor,   # (B, 32, H, W)
        label_mask:   torch.Tensor,   # (B, H, W)   long, values in [0, num_classes)
    ) -> torch.Tensor:

        B, C, H, W = raw_features.shape

        # optionally L2-normalise for cosine / contrastive modes
        if self.loss_type in ("cosine", "contrastive"):
            features = F.normalize(raw_features, dim=1)   # (B, C, H, W)
        else:
            features = raw_features

        prototypes, valid_mask = self.compute_prototypes(features, label_mask)

        flat_feats  = features.permute(0, 2, 3, 1).reshape(-1, C)   # (N, C)
        flat_labels = label_mask.reshape(-1)                          # (N,)

        # keep only pixels whose class actually appears in this batch
        valid_classes   = valid_mask.nonzero(as_tuple=True)[0]        # (K,)
        valid_pixel_mask = torch.isin(flat_labels, valid_classes)     # (N,)
        flat_feats  = flat_feats[valid_pixel_mask]                    # (N', C)
        flat_labels = flat_labels[valid_pixel_mask]                   # (N',)

        if self.loss_type == "mse":
            loss = self._mse_loss(flat_feats, flat_labels, prototypes)

        elif self.loss_type == "cosine":
            loss = self._cosine_loss(flat_feats, flat_labels, prototypes, valid_mask)

        elif self.loss_type == "contrastive":
            loss = self._contrastive_loss(flat_feats, flat_labels, prototypes, valid_mask)

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type!r}")

        return loss

    # ------------------------------------------------------------------  internal losses

    def _mse_loss(self, feats, labels, prototypes):
        """Pull each pixel toward its class prototype (L2)."""
        target = prototypes[labels]                    # (N', C)
        return F.mse_loss(feats, target.detach())

    def _cosine_loss(self, feats, labels, prototypes, valid_mask):
        """1 - cosine_similarity to assigned prototype."""
        target = prototypes[labels]                    # (N', C)  already L2-normed
        cos_sim = (feats * target.detach()).sum(dim=-1)   # (N',)
        return (1.0 - cos_sim).mean()

    def _contrastive_loss(self, feats, labels, prototypes, valid_mask):
        """
        Prototype-contrastive: for each pixel maximise similarity to its own
        prototype, minimise similarity to all other valid prototypes.
        Equivalent to cross-entropy over prototype similarities.
        """
        valid_protos  = prototypes[valid_mask]                  # (K, C)
        valid_cls_ids = valid_mask.nonzero(as_tuple=True)[0]    # (K,)

        # remap original class ids → indices into valid_protos
        remap = torch.full((self.num_classes,), -1, device=feats.device)
        remap[valid_cls_ids] = torch.arange(len(valid_cls_ids), device=feats.device)
        remapped_labels = remap[labels]                          # (N',)

        # (N', K) cosine similarity matrix, scaled by temperature
        logits = feats @ valid_protos.detach().T / self.temperature

        return F.cross_entropy(logits, remapped_labels)
