import torch
import torch.nn as nn

import os
from tqdm import tqdm
from datetime import datetime
from loguru import logger
import random
import numpy as np
from enum import Enum
import argparse
import json
from collections import defaultdict
import multiprocessing

from torch.utils.tensorboard import SummaryWriter

from utils.sen1floods_test import (
    computeIOU, 
    computeAccuracy, 
    computeMetrics
)
 
from dataloader.sen1floods11 import get_loader_MM
from segmentation_models_pytorch.losses import FocalLoss, LovaszLoss, TverskyLoss
from losses.LS import TVCEB, BoundaryLoss
from losses.SPCL import SPCL
from torch.amp import autocast


from models.unet3plus import PAGeN
from models.attn_unet import Ghost_Unet
from models.ultralbm_unet import UltraLBM_UNet
from models.unet import UNet
from models.segman import SegMANEncoder_t, SegMANDecoder_s

 
from optimizers.sophia import SophiaG
from optimizers.lion import Lion

class DatasetType(Enum):
    TRAIN = 'train'
    VALID = 'valid'
    TEST = 'test'
    BOLIVIA = 'bolivia'

def parse_arguments():
    parser = argparse.ArgumentParser(description='Train Multimodal')
    parser.add_argument('--data_path', type=str, default='./datasets/sen1floods11_v1.1', help='Path to the data directory.')
    parser.add_argument('--version', type=str, default='Multimodal', help='Experiment version')
    parser.add_argument('--batch_size', type=int, default=6, help='Batch size for training.')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs.')
    parser.add_argument('--learning_rate', type=float, default=5e-4, help='Learning rate for the optimizer.')
    parser.add_argument('--test_interval', type=int, default=1, help='Test the model every n epochs')
    parser.add_argument('--loss_func', type=str, default='bce', help='Loss function to use: bce, dice, dice2, focal, lovasz, tversky')
    parser.add_argument('--finetune_ratio', type=float, default=1, help='Fine-tune ratio for Prithvi models')

    return parser.parse_args()

def get_number_of_trainable_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_total_parameters(model):
    return sum(p.numel() for p in model.parameters())


def is_boundary_conv(name):
    return any(k in name for k in ["inc.", "outc.", "out_conv.", "up_seq"])


def compute_gradnorm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


def log_per_layer_gradnorms(model, writer, global_step):
    for name, param in model.named_parameters():
        if param.grad is not None:
            layer_norm = param.grad.data.norm(2).item()
            tag = f"GradNormPerLayer/layer/{name.replace('.', '/')}"
            writer.add_scalar(tag, layer_norm, global_step)

def train_model(model, loader, optimizer, criterion, epoch, device, accumulation_steps=1, writer=None, dtype=torch.bfloat16):
    model.train()
    running_samples = 0
    running_grad_norm = 0.0 
    batch_losses = []
    batch_accuracies = []
    batch_ious = []

    # Per-head IoU tracking: populated once we know how many heads the model returns
    # key: head index, value: list of per-batch IoU scalars
    per_head_ious = None

    optimizer.zero_grad()
 
    effective_accum = accumulation_steps if accumulation_steps is not None else 1
    num_batches = len(loader)
    
    for batch_idx, batch_data in enumerate(tqdm(loader, desc=f"Training Epoch {epoch+1}"), 0):
        sar_imgs, optical_imgs, elevation_imgs, masks, water_occur = batch_data
 
        sar_imgs = sar_imgs.to(device, non_blocking=True)
        optical_imgs = optical_imgs.to(device, non_blocking=True)
        elevation_imgs = elevation_imgs.to(device, non_blocking=True)
        water_occur = water_occur.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
              
        # with autocast(device_type="cuda", dtype=dtype):
        #     outputs = model(sar_imgs, optical_imgs, elevation_imgs, water_occur)
        #     targets = masks.squeeze(1) if len(masks.shape) > 3 else masks
        #     if isinstance(outputs, (tuple, list)):
        #         loss = torch.tensor(0.0, device=outputs[0].device)
        #         for idx ,out in enumerate(outputs):
        #             loss = loss + criterion(out, targets.long())
        #         loss = loss / len(outputs)
        #     else:
        #         # if it returns y1 only
        #         loss = criterion(outputs, targets.long())

        with autocast(device_type="cuda", dtype=dtype):
            outputs = model(sar_imgs, optical_imgs, elevation_imgs, water_occur)
            # y1: (B, n_classes, H, W)  seg logits
            # y2–y5: (B, rc=32, H', W') -  feature maps at different scales
            targets = masks.squeeze(1) if len(masks.shape) > 3 else masks  # (B, H, W)
            if isinstance(outputs, (tuple, list)) and len(outputs) == 5:
                y1, y2, y3, y4, y5 = outputs
                # Main seg head
                # y1 : torch.Size([6, 2, 224, 224])
                # Prototype feats
                # y2 : torch.Size([6, 32, 224, 224])
                # y3 : torch.Size([6, 32, 224, 224])
                # y4 : torch.Size([6, 32, 224, 224])
                # y5 : torch.Size([6, 32, 224, 224])
                # targets : torch.Size([6, 224, 224])
                loss = criterion(y1, targets.long())
                # Higher weight for mid-level features, lower for extremes
                scale_weights = {
                    'y2': 0.269,   # finest detail
                    'y3': 0.192,   # local patterns
                    'y4': 0.115,   # regional patterns  
                    'y5': 0.077,   # coarsest semantic
                }
                for feat, name in zip([y2, y3, y4, y5], ['y2', 'y3', 'y4', 'y5']):
                    B, C, H, W = feat.shape          
                    loss = (loss * 0.346) + (
                        scale_weights[name] * \
                            criterion(feat, targets.long())
                    )


            elif isinstance(outputs, (tuple, list)):
                loss = torch.tensor(0.0, device=outputs[0].device)
                for out in outputs:
                    loss = loss + criterion(out, targets.long())
                loss = loss / len(outputs)
            else:
                loss = criterion(outputs, targets.long())

 
        main_output = outputs[0] if isinstance(outputs, (tuple, list)) else outputs

        loss.backward()
 
        step_grad_norm = compute_gradnorm(model)   
        running_grad_norm += step_grad_norm
 
        global_step = epoch * num_batches + batch_idx
        if writer is not None and (batch_idx + 1) % (effective_accum * 10) == 0:
            log_per_layer_gradnorms(model, writer, global_step)
 
        iou = computeIOU(main_output.float(), targets, device)
        accuracy = computeAccuracy(main_output.float(), targets, device)
 
        if isinstance(outputs, (tuple, list)):
            num_heads = len(outputs)
            if per_head_ious is None:
                per_head_ious = {i: [] for i in range(num_heads)}
            for i, head_out in enumerate(outputs):
                head_iou = computeIOU(head_out.float(), targets, device)
                per_head_ious[i].append(
                    head_iou.cpu().item() if torch.is_tensor(head_iou) else head_iou
                )
         
        if (batch_idx + 1) % effective_accum == 0:
            optimizer.step()
            optimizer.zero_grad()
             
            if (batch_idx + 1) % (effective_accum * 10) == 0:
                print(f"  Batch {batch_idx+1}/{num_batches}: Loss={loss.item()*effective_accum:.4f}, GradNorm={step_grad_norm:.4f}")
         
        running_samples += targets.size(0)
        batch_losses.append(loss.item() * effective_accum)
        batch_accuracies.append(accuracy.cpu().item() if torch.is_tensor(accuracy) else accuracy)
        batch_ious.append(iou.cpu().item() if torch.is_tensor(iou) else iou)
     
    if num_batches % effective_accum != 0:
        optimizer.step()
        optimizer.zero_grad()

    batch_losses = np.array(batch_losses)
    batch_accuracies = np.array(batch_accuracies)
    batch_ious = np.array(batch_ious)
    avg_loss = np.mean(batch_losses)
    avg_acc = np.mean(batch_accuracies)
    avg_iou = np.mean(batch_ious)
    std_loss = np.std(batch_losses)
    std_acc = np.std(batch_accuracies)
    std_iou = np.std(batch_ious)
 
    avg_grad_norm = running_grad_norm / num_batches
     
    if writer is not None:
        writer.add_scalar("GradNorm/train", avg_grad_norm, epoch)

    # Log per-head IoU to TensorBoard
    per_head_avg_ious = {}
    if per_head_ious is not None:
        for i, values in per_head_ious.items():
            avg = float(np.mean(values))
            per_head_avg_ious[i] = avg
            if writer is not None:
                writer.add_scalar(f"IoU_per_head/train/head_{i}", avg, epoch)
    
    return avg_loss, avg_acc, avg_iou, std_loss, std_acc, std_iou, per_head_avg_ious

def test(model, loader, criterion, device):
    model.eval()

    metricss = {
        'TP': 0,
        'FP': 0,
        'TN': 0,
        'FN': 0,
    }

    batch_losses = []
    batch_ious_floods = []
    batch_ious_non_floods = []
    batch_accs_floods = []
    batch_accs_non_floods = []

    # Per-head IoU tracking across batches: {head_idx: [batch_iou, ...]}
    per_head_ious = None

    with torch.no_grad():
        for batch_data in loader:

            sar_imgs, optical_imgs, elevation_imgs, masks, water_occur = batch_data
            sar_imgs = sar_imgs.to(device, non_blocking=True)
            optical_imgs = optical_imgs.to(device, non_blocking=True)
            elevation_imgs = elevation_imgs.to(device, non_blocking=True)
            water_occur = water_occur.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            outputs = model(sar_imgs, optical_imgs, elevation_imgs, water_occur)
            targets = masks.squeeze(1).long() if len(masks.shape) > 3 else masks.long()

            # Main head only for loss + metrics (inference-fair)
            predictions = outputs[0] if isinstance(outputs, (tuple, list)) else outputs
            loss = criterion(predictions, targets)
            batch_losses.append(loss.item())

            # Per-head IoU on this batch
            if isinstance(outputs, (tuple, list)):
                num_heads = len(outputs)
                if per_head_ious is None:
                    per_head_ious = {i: [] for i in range(num_heads)}
                for i, head_out in enumerate(outputs):
                    head_iou = computeIOU(head_out.float(), targets, device)
                    per_head_ious[i].append(
                        head_iou.cpu().item() if torch.is_tensor(head_iou) else head_iou
                    )
 
            metrics = computeMetrics(predictions, masks, device, criterion)

            for k in metricss:
                metricss[k] += metrics[k].item()

            TP = metrics['TP'].item()
            FP = metrics['FP'].item()
            TN = metrics['TN'].item()
            FN = metrics['FN'].item()

            iou_floods = TP / (TP + FN + FP) if (TP + FN + FP) > 0 else 0
            iou_non_floods = TN / (TN + FP + FN) if (TN + FP + FN) > 0 else 0
            acc_floods = TP / (TP + FN) if (TP + FN) > 0 else 0
            acc_non_floods = TN / (TN + FP) if (TN + FP) > 0 else 0

            batch_ious_floods.append(iou_floods)
            batch_ious_non_floods.append(iou_non_floods)
            batch_accs_floods.append(acc_floods)
            batch_accs_non_floods.append(acc_non_floods)

    TP = metricss['TP']
    FP = metricss['FP']
    TN = metricss['TN']
    FN = metricss['FN']

    IOU_floods = TP / (TP + FN + FP) if (TP + FN + FP) > 0 else 0
    IOU_non_floods = TN / (TN + FP + FN) if (TN + FP + FN) > 0 else 0
    Avg_IOU = (IOU_floods + IOU_non_floods) / 2

    ACC_floods = TP / (TP + FN) if (TP + FN) > 0 else 0
    ACC_non_floods = TN / (TN + FP) if (TN + FP) > 0 else 0
    Avg_ACC = (ACC_floods + ACC_non_floods) / 2

    batch_avg_iou = (np.array(batch_ious_floods) + np.array(batch_ious_non_floods)) / 2
    batch_avg_acc = (np.array(batch_accs_floods) + np.array(batch_accs_non_floods)) / 2

    # Aggregate per-head IoU means + stds
    per_head_metrics = {}
    if per_head_ious is not None:
        for i, values in per_head_ious.items():
            arr = np.array(values)
            per_head_metrics[f'head_{i}_Avg_IOU'] = float(np.mean(arr))
            per_head_metrics[f'head_{i}_std_IOU'] = float(np.std(arr))

    result = {
        'IOU_floods': IOU_floods,
        'IOU_non_floods': IOU_non_floods,
        'Avg_IOU': Avg_IOU,
        'ACC_floods': ACC_floods,
        'ACC_non_floods': ACC_non_floods,
        'Avg_ACC': Avg_ACC,
        'Loss': np.mean(batch_losses),
        'std_Loss': np.std(batch_losses),
        'std_IOU_floods': np.std(batch_ious_floods),
        'std_IOU_non_floods': np.std(batch_ious_non_floods),
        'std_Avg_IOU': np.std(batch_avg_iou),
        'std_ACC_floods': np.std(batch_accs_floods),
        'std_ACC_non_floods': np.std(batch_accs_non_floods),
        'std_Avg_ACC': np.std(batch_avg_acc),
        **per_head_metrics,  # head_0_Avg_IOU, head_1_Avg_IOU, ...
    }
    return result

def ph_loop(model, train_loader, valid_loader, criterion, device, writer, scheduler, optimizer, model_dir, args):
    
    num_params_phase_n = get_number_of_trainable_parameters(model)

    phase_metrics = {
        'train_losses': [], 'train_accs': [], 'train_ious': [],
        'std_losses': [], 'std_accs': [], 'std_ious': []
    }

    for epoch in range(args.epochs):
        logger.info(f"\nEpoch {epoch+1}/{args.epochs}")
        
        train_loss, train_acc, train_iou, std_loss, std_acc, std_iou, per_head_avg_ious = train_model(
            model, train_loader, optimizer, criterion, epoch, device, writer=writer
        )
        logger.info(f"Train - Loss: {train_loss:.4f} (±{std_loss:.4f}), Accuracy: {train_acc:.4f} (±{std_acc:.4f}), IoU: {train_iou:.4f} (±{std_iou:.4f})")

        # Log per-head IoU breakdown if available
        if per_head_avg_ious:
            head_str = ", ".join(f"head_{i}={v:.4f}" for i, v in per_head_avg_ious.items())
            logger.info(f"Train - Per-head IoU: [{head_str}]")
        
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("IoU/train", train_iou, epoch)

        writer.add_scalar("Loss_std/train", std_loss, epoch)
        writer.add_scalar("Accuracy_std/train", std_acc, epoch)
        writer.add_scalar("IoU_std/train", std_iou, epoch)

        phase_metrics['train_losses'].append(train_loss)
        phase_metrics['train_accs'].append(train_acc)
        phase_metrics['train_ious'].append(train_iou)
        phase_metrics['std_losses'].append(std_loss)
        phase_metrics['std_accs'].append(std_acc)
        phase_metrics['std_ious'].append(std_iou)
        
        scheduler.step()
        
        if (epoch + 1) % args.test_interval == 0:
            val_metrics = test(model, valid_loader, criterion, device)
            logger.info(f"Valid - Avg IOU: {val_metrics['Avg_IOU']:.4f} (±{val_metrics['std_Avg_IOU']:.4f}), "
                        f"Avg ACC: {val_metrics['Avg_ACC']:.4f} (±{val_metrics['std_Avg_ACC']:.4f}), "
                        f"Loss: {val_metrics['Loss']:.4f} (±{val_metrics['std_Loss']:.4f})")

            # Log per-head IoU from validation
            head_keys = [k for k in val_metrics if k.startswith('head_') and k.endswith('_Avg_IOU')]
            if head_keys:
                head_str = ", ".join(f"{k}={val_metrics[k]:.4f}" for k in sorted(head_keys))
                logger.info(f"Valid - Per-head IoU: [{head_str}]")
            
            for metric_name, metric_value in val_metrics.items():
                # Route per-head metrics to their own TensorBoard group
                if metric_name.startswith('head_'):
                    writer.add_scalar(f"IoU_per_head/valid/{metric_name}", metric_value, epoch)
                else:
                    writer.add_scalar(f"{metric_name}/valid", metric_value, epoch)

    phase_summary = {
        'mean_train_loss': float(np.mean(phase_metrics['train_losses'])),
        'mean_train_acc': float(np.mean(phase_metrics['train_accs'])),
        'mean_train_iou': float(np.mean(phase_metrics['train_ious'])),
        'mean_std_loss': float(np.mean(phase_metrics['std_losses'])),
        'mean_std_acc': float(np.mean(phase_metrics['std_accs'])),
        'mean_std_iou': float(np.mean(phase_metrics['std_ious']))
    }
    logger.info(f"Phase Summary - Mean Loss: {phase_summary['mean_train_loss']:.4f} (±{phase_summary['mean_std_loss']:.4f}), "
                f"Mean Acc: {phase_summary['mean_train_acc']:.4f} (±{phase_summary['mean_std_acc']:.4f}), "
                f"Mean IoU: {phase_summary['mean_train_iou']:.4f} (±{phase_summary['mean_std_iou']:.4f})")

    return num_params_phase_n

def ft_loop(model, model_name, train_loader, valid_loader, criterion, device, writer, scheduler, optimizer, args):
        logger.info(f"\nFine-tuning {model_name}")

        num_params_phase_ft = get_number_of_trainable_parameters(model)
        finetune_epochs = int(args.epochs * args.finetune_ratio)
        
        finetune_lr = args.learning_rate * 0.1
        optimizer = torch.optim.AdamW(model.parameters(), lr=finetune_lr)
        scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, finetune_epochs)

        ft_metrics = {
            'train_losses': [], 'train_accs': [], 'train_ious': [],
            'std_losses': [], 'std_accs': [], 'std_ious': []
        }
        
        for epoch in range(args.epochs, args.epochs + finetune_epochs):
            logger.info(f"\n{model_name} - Fine-tune Epoch {epoch+1}/{args.epochs + finetune_epochs}")
             
            train_loss, train_acc, train_iou, std_loss, std_acc, std_iou, per_head_avg_ious = train_model(
                model, train_loader, optimizer, criterion, epoch, device, writer=writer
            )
            logger.info(f"Train - Loss: {train_loss:.4f} (±{std_loss:.4f}), Accuracy: {train_acc:.4f} (±{std_acc:.4f}), IoU: {train_iou:.4f} (±{std_iou:.4f})")

            if per_head_avg_ious:
                head_str = ", ".join(f"head_{i}={v:.4f}" for i, v in per_head_avg_ious.items())
                logger.info(f"Train - Per-head IoU: [{head_str}]")
            
            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Accuracy/train", train_acc, epoch)
            writer.add_scalar("IoU/train", train_iou, epoch)

            writer.add_scalar("Loss_std/train", std_loss, epoch)
            writer.add_scalar("Accuracy_std/train", std_acc, epoch)
            writer.add_scalar("IoU_std/train", std_iou, epoch)

            ft_metrics['train_losses'].append(train_loss)
            ft_metrics['train_accs'].append(train_acc)
            ft_metrics['train_ious'].append(train_iou)
            ft_metrics['std_losses'].append(std_loss)
            ft_metrics['std_accs'].append(std_acc)
            ft_metrics['std_ious'].append(std_iou)
            
            scheduler.step()
            
            if (epoch + 1) % args.test_interval == 0:
                val_metrics = test(model, valid_loader, criterion, device)
                logger.info(f"Valid - Avg IOU: {val_metrics['Avg_IOU']:.4f} (±{val_metrics['std_Avg_IOU']:.4f}), "
                            f"Avg ACC: {val_metrics['Avg_ACC']:.4f} (±{val_metrics['std_Avg_ACC']:.4f}), "
                            f"Loss: {val_metrics['Loss']:.4f} (±{val_metrics['std_Loss']:.4f})")

                head_keys = [k for k in val_metrics if k.startswith('head_') and k.endswith('_Avg_IOU')]
                if head_keys:
                    head_str = ", ".join(f"{k}={val_metrics[k]:.4f}" for k in sorted(head_keys))
                    logger.info(f"Valid - Per-head IoU: [{head_str}]")
                
                for metric_name, metric_value in val_metrics.items():
                    if metric_name.startswith('head_'):
                        writer.add_scalar(f"IoU_per_head/valid/{metric_name}", metric_value, epoch)
                    else:
                        writer.add_scalar(f"{metric_name}/valid", metric_value, epoch)

        return num_params_phase_ft

def train(model, model_name, train_loader, valid_loader, test_loader, bolivia_loader, 
                                   args, device, base_log_dir):    
    model_log_dir = os.path.join(base_log_dir, model_name)
    os.makedirs(model_log_dir, exist_ok=True)
    model_dir = os.path.join(model_log_dir, 'models')
    os.makedirs(model_dir, exist_ok=True)

    num_params_phase_1 = "N/A"
    num_params_phase_2 = "N/A"
    num_params_phase_ft = "N/A"

    writer = SummaryWriter(model_log_dir)
    
    num_params = get_number_of_trainable_parameters(model)
    num_params_total = get_total_parameters(model)
    logger.info(f"{model_name}| Total Params: {num_params_total}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    if args.loss_func == 'wce':
        criterion = nn.CrossEntropyLoss(weight=torch.tensor([0.7,0.3], device=device),ignore_index=255)
    elif args.loss_func == 'tversky':
        criterion = TverskyLoss(mode='multiclass', alpha=0.3, beta=0.7, gamma=0.75, eps=1e-7, ignore_index=255, from_logits=True)
    elif args.loss_func == "tvceb":
        criterion = TVCEB(255, 'multiclass')
 
    scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, args.epochs)
    num_params_phase_1 = ph_loop(model, train_loader, valid_loader, criterion, device, writer, scheduler, optimizer, model_dir, args)
    # model.change_prithvi_trainability(True) # Unfreeze backbone
    # num_params_phase_ft = ft_loop(model, model_name, train_loader, valid_loader, criterion, device, writer, scheduler, optimizer, args)
    torch.cuda.empty_cache()
    
    logger.info(f"\nFinal Evaluation")
    
    test_metrics = test(model, test_loader, criterion, device)
    bolivia_metrics = test(model, bolivia_loader, criterion, device)
    
    logger.info(f"Test Set - Avg IOU: {test_metrics['Avg_IOU']:.4f} (±{test_metrics['std_Avg_IOU']:.4f}), Avg ACC: {test_metrics['Avg_ACC']:.4f} (±{test_metrics['std_Avg_ACC']:.4f}), Loss: {test_metrics['Loss']:.4f} (±{test_metrics['std_Loss']:.4f})")

    # Log per-head IoU breakdown for final test sets
    for split_name, split_metrics in [("Test", test_metrics), ("Bolivia", bolivia_metrics)]:
        head_keys = [k for k in split_metrics if k.startswith('head_') and k.endswith('_Avg_IOU')]
        if head_keys:
            head_str = ", ".join(f"{k}={split_metrics[k]:.4f} (±{split_metrics.get(k.replace('Avg_IOU','std_IOU'), 0):.4f})" for k in sorted(head_keys))
            logger.info(f"{split_name} Set - Per-head IoU: [{head_str}]")

    logger.info(f"Bolivia Set - Avg IOU: {bolivia_metrics['Avg_IOU']:.4f} (±{bolivia_metrics['std_Avg_IOU']:.4f}), Avg ACC: {bolivia_metrics['Avg_ACC']:.4f} (±{bolivia_metrics['std_Avg_ACC']:.4f}), Loss: {bolivia_metrics['Loss']:.4f} (±{bolivia_metrics['std_Loss']:.4f})")
    
    writer.close()
    
    torch.save(model.state_dict(), os.path.join(model_dir, f"model_final.pt"))
    
    return {
        'model_name': model_name,
        'num_trainable_params': num_params,
        'num_total_params': num_params_total,
        'params_phase_1': num_params_phase_1,
        'params_phase_2': num_params_phase_2,
        'params_pahse_ft': num_params_phase_ft,
        'test_metrics': test_metrics,
        'bolivia_metrics': bolivia_metrics
    }


def aggregate_seed_results(all_seed_results):
 
    model_metrics = defaultdict(lambda: defaultdict(list))
    model_meta   = {}   

    METRIC_SPLITS = ['test_metrics', 'bolivia_metrics']
    SKIP_PREFIX = 'std_'

    for seed_entry in all_seed_results:
        for result in seed_entry['results']:
            model_name = result['model_name']
 
            if model_name not in model_meta:
                model_meta[model_name] = {
                    'num_trainable_params': result.get('num_trainable_params'),
                    'num_total_params':     result.get('num_total_params'),
                    'params_phase_1':       result.get('params_phase_1'),
                    'params_phase_2':       result.get('params_phase_2'),
                    'params_phase_ft':      result.get('params_pahse_ft'),   
                }

            for split in METRIC_SPLITS:
                for metric, value in result[split].items():
                    if not metric.startswith(SKIP_PREFIX):
                        key = f"{split}/{metric}"
                        model_metrics[model_name][key].append(float(value))

    aggregated = []
    for model_name, metrics in model_metrics.items():
        entry = {
            'model_name': model_name,
            'num_seeds':  len(all_seed_results),
            **model_meta[model_name],
        }

        for key, values in metrics.items():
            arr = np.array(values)
            entry[f"{key}/mean"]   = float(np.mean(arr))
            entry[f"{key}/std"]    = float(np.std(arr))
            entry[f"{key}/values"] = values   

        aggregated.append(entry)

    return aggregated


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device('mps') if torch.backends.mps.is_available() else device
    logger.info(f'Using device: {device}')
    
    logger.info("Loading datasets...")

    seeds = [124, 12, 48, 4, 112]
    all_seed_results = []  

    for s in seeds:
        random.seed(s)
        torch.manual_seed(s)
        np.random.seed(s)
        
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
        args.version = f"{args.version}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        base_log_dir = f'./logs/Multimodal_{args.epochs}E_{args.loss_func.upper()}_{s}'
        os.makedirs(base_log_dir, exist_ok=True)

        train_loader   = get_loader_MM(args.data_path, DatasetType.TRAIN.value,   args)
        valid_loader   = get_loader_MM(args.data_path, DatasetType.VALID.value,   args)
        test_loader    = get_loader_MM(args.data_path, DatasetType.TEST.value,    args)
        bolivia_loader = get_loader_MM(args.data_path, DatasetType.BOLIVIA.value, args)
    
        models = {
            "PAGeN_R2_Maxpool": PAGeN(
                n_channels=6, 
                n_classes=2, 
                topology=[32, 64, 128, 256, 512],
                N_Rot=2,
                upsample="maxpool",
                return_prototype=False,
            ),
            "PAGeN_R4_Maxpool": PAGeN(
                n_channels=6, 
                n_classes=2, 
                topology=[32, 64, 128, 256, 512],
                N_Rot=4,
                upsample="maxpool",
                return_prototype=False,
            ),
            "PAGeN_R8_Maxpool": PAGeN(
                n_channels=6, 
                n_classes=2, 
                topology=[32, 64, 128, 256, 512],
                N_Rot=8,
                upsample="maxpool",
                return_prototype=False,
            ),
            "PAGeN_R16_Maxpool": PAGeN(
                n_channels=6, 
                n_classes=2, 
                topology=[32, 64, 128, 256, 512],
                N_Rot=16,
                upsample="maxpool",
                return_prototype=False,
            ),
            "PAGeN_R32_Maxpool": PAGeN(
                n_channels=6, 
                n_classes=2, 
                topology=[32, 64, 128, 256, 512],
                N_Rot=32,
                upsample="maxpool",
                return_prototype=False,
            ),
            "GhostUNet": Ghost_Unet(
                in_ch=6, out_ch=2
            ),
            "UltraLBMUNet": UltraLBM_UNet(
                input_channels=6, num_classes=2
            ),
            "UNet": UNet(in_channels=6, out_channels=2),
            "SegManTiny": SegMANEncoder_t(
                image_size=224, in_chans=6, num_classes=2),
                # 6.4M / 6.2 GFLOPS
            "SegManSmall": SegMANDecoder_s(
                image_size=224, in_chans=6, num_classes=2)
                # 29.4M / 25.3 GFLOPS
        }

# from models.attn_unet import Ghost_Unet
# from models.ultralbm_unet import UltraLBM_UNet
# from models.unet import UNet


        seed_results = []
        for model_name, model in models.items():
            model.to(device)
            result = train(
                model, model_name, train_loader, valid_loader, test_loader, bolivia_loader, 
                args, device, base_log_dir
            )
            torch.cuda.empty_cache()
            del model
            seed_results.append(result)
 
        results_file = os.path.join(base_log_dir, f'multimodal_e{args.epochs}_{args.loss_func}.json')
        with open(results_file, 'w') as f:
            json.dump(seed_results, f, indent=4, default=float)
        logger.info(f"Seed {s} results saved to: {results_file}")
 
        all_seed_results.append({'seed': s, 'results': seed_results})

    aggregated = aggregate_seed_results(all_seed_results)
 
    agg_dir  = './logs'
    agg_file = os.path.join(
        agg_dir,
        f'multimodal_e{args.epochs}_{args.loss_func}_all_seeds.json'
    )
    os.makedirs(agg_dir, exist_ok=True)
    with open(agg_file, 'w') as f:
        json.dump(aggregated, f, indent=4, default=float)
    logger.info(f"\nAggregated cross-seed results saved to: {agg_file}")
 
    for entry in aggregated:
        logger.info(f"\nModel: {entry['model_name']}  (n={entry['num_seeds']} seeds)")
        for split in ['test_metrics', 'bolivia_metrics']:
            logger.info(f"  [{split}]")
            for metric in ['Avg_IOU', 'Avg_ACC', 'Loss']:
                key = f"{split}/{metric}"
                if f"{key}/mean" in entry:
                    logger.info(
                        f"    {metric}: {entry[f'{key}/mean']:.4f} ± {entry[f'{key}/std']:.4f}  "
                        f"(values: {[round(v,4) for v in entry[f'{key}/values']]})"
                    )
            # Also print per-head IoU summary from aggregated results
            head_keys = sorted([
                k.replace(f"{split}/", "").replace("/mean", "")
                for k in entry
                if k.startswith(f"{split}/head_") and k.endswith("_Avg_IOU/mean")
            ])
            if head_keys:
                logger.info(f"  [{split}] Per-head IoU:")
                for hk in head_keys:
                    full_key = f"{split}/{hk}"
                    logger.info(
                        f"    {hk}: {entry[f'{full_key}/mean']:.4f} ± {entry[f'{full_key}/std']:.4f}  "
                        f"(values: {[round(v,4) for v in entry[f'{full_key}/values']]})"
                    )


if __name__ == '__main__':
    multiprocessing.set_start_method('fork')
    args = parse_arguments()
    main(args)