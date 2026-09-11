import torch
import torch.nn.functional as F
import torch.nn as nn
import segmentation_models_pytorch as smp


def one_hot(labels, num_classes):
    return torch.nn.functional.one_hot(labels, num_classes).permute(0, 3, 1, 2).float()

class BoundaryLoss(nn.Module):
    def __init__(self, theta0=3, theta=5, ignore_index=255):
        super().__init__()
        self.theta0 = theta0
        self.theta = theta
        self.ignore_index = ignore_index
        
    def forward(self, pred, gt):
        n, c, h, w = pred.shape # B, 24, 224 224
        pred = torch.softmax(pred, dim=1)
         
        valid_mask = (gt != self.ignore_index)
         
        gt_temp = gt.clone()
        gt_temp[~valid_mask] = 0
        
        # one-hot
        one_hot_gt = one_hot(gt_temp, c)
        
        # expand valid mask to channels
        valid_mask = valid_mask.unsqueeze(1).float()
        
        # remove ignored regions
        one_hot_gt = one_hot_gt * valid_mask
        pred = pred * valid_mask
        
        # boundary maps
        gt_b = F.max_pool2d(
            1 - one_hot_gt,
            kernel_size=self.theta0,
            stride=1,
            padding=(self.theta0 - 1) // 2
        )
        gt_b -= (1 - one_hot_gt)
        
        pred_b = F.max_pool2d(
            1 - pred,
            kernel_size=self.theta0,
            stride=1,
            padding=(self.theta0 - 1) // 2
        )
        pred_b -= (1 - pred)
        
        # extended boundary maps
        gt_b_ext = F.max_pool2d(
            gt_b,
            kernel_size=self.theta,
            stride=1,
            padding=(self.theta - 1) // 2
        )
        
        pred_b_ext = F.max_pool2d(
            pred_b,
            kernel_size=self.theta,
            stride=1,
            padding=(self.theta - 1) // 2
        )
        
        # flatten
        gt_b = gt_b.view(n, c, -1)
        pred_b = pred_b.view(n, c, -1)
        gt_b_ext = gt_b_ext.view(n, c, -1)
        pred_b_ext = pred_b_ext.view(n, c, -1)
        
        # Precision / Recall
        P = torch.sum(pred_b * gt_b_ext, dim=2) / (
            torch.sum(pred_b, dim=2) + 1e-7
        )
        R = torch.sum(pred_b_ext * gt_b, dim=2) / (
            torch.sum(gt_b, dim=2) + 1e-7
        )
        BF1 = 2 * P * R / (P + R + 1e-7)
         
        loss = torch.mean(1 - BF1)
        return loss


class TVCEB(nn.Module):
    def __init__(self, ignore_index=255, mode='multiclass'):
        super().__init__()
        self.bloss = BoundaryLoss(ignore_index=ignore_index)
        self.tversky = smp.losses.TverskyLoss(
            mode=mode, 
            from_logits=True, 
            ignore_index=ignore_index, 
            alpha=0.3, 
            beta=0.7,
            gamma=1.0
        )
        self.ignore_index = ignore_index
        
    def forward(self, pred, truth):
        bloss = self.bloss(pred, truth)
        tversky = self.tversky(pred, truth)
        return (0.9 * tversky) + (0.1 * bloss)