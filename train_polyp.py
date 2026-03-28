import os
import time
import logging
import argparse
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.optim.lr_scheduler import CosineAnnealingLR

# Project-specific imports
from lib.networks import EMCADNet
from utils.dataloader_polyp import get_loader as get_loader
from utils.utils import clip_gradient, adjust_lr, AvgMeter, cal_params_flops


# =============================================================================
# NOVELTY: Uncertainty-Weighted Loss for Deep Supervision
# =============================================================================
# Based on: Kendall et al., "Multi-Task Learning Using Uncertainty to Weigh
# Losses for Scene Geometry and Semantics", CVPR 2018.
#
# Motivation: EMCAD uses 5 loss heads (p1, p2, p3, p4, p1+p2+p3+p4) with
# fixed equal weights [1,1,1,1,1]. This is arbitrary — coarse heads (p4)
# may be more informative early in training while fine heads (p1) matter
# more later. Instead of hand-tuning weights, we learn them automatically.
#
# Each loss head i gets a learnable log-variance parameter log(σ_i²).
# The weighted loss for head i is:
#     L_i_weighted = exp(-log_var_i) * L_i + 0.5 * log_var_i
#
# Intuition:
#   - High uncertainty (large σ) → head contributes less to total loss
#   - Low uncertainty (small σ) → head contributes more
#   - Regularisation term (0.5 * log_var_i) prevents σ from growing to ∞
#   - All log_vars initialised to 0 → equal weights at the start of training
#
# Parameter overhead: exactly 5 scalar parameters (negligible)
# =============================================================================
class UncertaintyWeightedLoss(nn.Module):
    def __init__(self, num_losses=5):
        super(UncertaintyWeightedLoss, self).__init__()
        # Initialise log variances to 0 (σ=1, equal weights at start)
        self.log_vars = nn.Parameter(torch.zeros(num_losses))

    def forward(self, losses):
        total_loss = 0
        for i, loss in enumerate(losses):
            # precision = 1/σ² = exp(-log_var)
            precision = torch.exp(-self.log_vars[i])
            total_loss += precision * loss + 0.5 * self.log_vars[i]
        return total_loss

    def get_weights(self):
        """Returns effective precision weights for logging/inspection."""
        return [round(torch.exp(-lv).item(), 4) for lv in self.log_vars]

    def get_log_vars(self):
        """Returns raw log variances for logging."""
        return [round(lv.item(), 4) for lv in self.log_vars]


# =============================================================================
# Original EMCAD loss and metric functions (unchanged)
# =============================================================================
def structure_loss(pred, mask, w=1):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)
    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction='none')
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred = torch.sigmoid(pred)
    inter = ((pred * mask) * weit).sum(dim=(2, 3))
    union = ((pred + mask) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)

    return (w * (wbce + wiou)).mean()


def dice_coefficient(predicted, labels):
    if predicted.device != labels.device:
        labels = labels.to(predicted.device)
    smooth = 1e-6
    predicted_flat = predicted.contiguous().view(-1)
    labels_flat = labels.contiguous().view(-1)
    intersection = (predicted_flat * labels_flat).sum()
    total = predicted_flat.sum() + labels_flat.sum()
    return (2. * intersection + smooth) / (total + smooth)


def iou(predicted, labels):
    if predicted.device != labels.device:
        labels = labels.to(predicted.device)
    smooth = 1e-6
    predicted_flat = predicted.contiguous().view(-1)
    labels_flat = labels.contiguous().view(-1)
    intersection = (predicted_flat * labels_flat).sum()
    union = predicted_flat.sum() + labels_flat.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def test(model, path, dataset, opt):
    data_path = os.path.join(path, dataset)
    image_root = f'{data_path}/images/'
    gt_root = f'{data_path}/masks/'
    model.eval()

    test_loader = get_loader(
        image_root=image_root, gt_root=gt_root,
        batchsize=opt.test_batchsize, trainsize=opt.img_size,
        shuffle=False, split='test', color_image=opt.color_image
    )

    DSC, IOU, total_images = 0.0, 0.0, 0
    with torch.no_grad():
        for pack in test_loader:
            images, gts, original_shapes, _ = pack
            images = images.cuda()
            gts = gts.cuda().float()

            ress = model(images)
            if not isinstance(ress, list):
                ress = [ress]
            # Take the primary output (p1 — finest resolution head, same as original)
            predictions = ress[-1]

            for i in range(len(images)):
                h_orig, w_orig = int(original_shapes[0][i]), int(original_shapes[1][i])

                # 1. Prediction Resize
                p = predictions[i].unsqueeze(0)
                pred_resized = F.interpolate(p, size=(h_orig, w_orig), mode='bilinear', align_corners=False)
                pred_resized = pred_resized.sigmoid().squeeze()

                # 2. Local Normalization
                pred_resized = (pred_resized - pred_resized.min()) / (pred_resized.max() - pred_resized.min() + 1e-8)

                # 3. GT Resize
                g = gts[i].unsqueeze(0)
                gt_resized = F.interpolate(g, size=(h_orig, w_orig), mode='nearest').squeeze()

                # 4. Binary Thresholding
                input_binary = (pred_resized >= 0.5).float()
                target_binary = (gt_resized >= 0.2).float()

                DSC += dice_coefficient(input_binary, target_binary).item()
                IOU += iou(input_binary, target_binary).item()
                total_images += 1

    return DSC / total_images, IOU / total_images, total_images


def train(train_loader, model, optimizer, epoch, opt, model_name, loss_weighter):
    model.train()
    loss_weighter.train()  # ensure log_vars receive gradients
    global best, test_dice_at_best_val, total_train_time, dict_plot

    epoch_start = time.time()
    loss_record = AvgMeter()
    size_rates = [0.75, 1, 1.25]
    total_step = len(train_loader)

    for i, (images, gts) in enumerate(train_loader, start=1):
        for rate in size_rates:
            optimizer.zero_grad()
            images, gts = Variable(images).cuda(), Variable(gts).float().cuda()

            if rate != 1:
                trainsize = int(round(opt.img_size * rate / 32) * 32)
                images = F.interpolate(images, size=(trainsize, trainsize), mode='bilinear', align_corners=True)
                gts = F.interpolate(gts, size=(trainsize, trainsize), mode='nearest')

            P = model(images)
            if not isinstance(P, list):
                P = [P]

            # Compute individual head losses (identical to original EMCAD)
            loss_p1 = structure_loss(P[0], gts)
            loss_p2 = structure_loss(P[1], gts)
            loss_p3 = structure_loss(P[2], gts)
            loss_p4 = structure_loss(P[3], gts)
            loss_p1234 = structure_loss(P[0] + P[1] + P[2] + P[3], gts)

            # -----------------------------------------------------------------
            # NOVELTY: Replace fixed weights [1,1,1,1,1] with learned weights
            # The loss_weighter learns σ per head via backprop
            # -----------------------------------------------------------------
            loss = loss_weighter([loss_p1, loss_p2, loss_p3, loss_p4, loss_p1234])
            # -----------------------------------------------------------------

            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()

            if rate == 1:
                loss_record.update(loss.data, opt.batchsize)

        if i % 100 == 0 or i == total_step:
            weights = loss_weighter.get_weights()
            print(f'{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], '
                  f'Step [{i:04d}/{total_step:04d}], '
                  f'LR: {optimizer.param_groups[0]["lr"]:.6f}, '
                  f'Loss: {loss_record.show():.4f}, '
                  f'Weights(p1,p2,p3,p4,p1234): {weights}')

    total_train_time += (time.time() - epoch_start)

    # Log learned weights at end of each epoch
    weights = loss_weighter.get_weights()
    log_vars = loss_weighter.get_log_vars()
    logging.info(f'Epoch {epoch} | Learned weights: p1={weights[0]}, p2={weights[1]}, '
                 f'p3={weights[2]}, p4={weights[3]}, p1234={weights[4]} | '
                 f'log_vars: {log_vars}')

    # Save last checkpoint
    save_path = opt.train_save
    os.makedirs(save_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_path, f"{model_name}-last.pth"))

    # Validation and Testing
    epoch_results = {}
    for ds in ['test', 'val']:
        d_dice, d_iou, _ = test(model, opt.test_path, ds, opt)
        epoch_results[ds] = d_dice
        logging.info(f'Epoch: {epoch}, Dataset: {ds}, Dice: {d_dice:.4f}, IoU: {d_iou:.4f}')
        print(f'Epoch: {epoch}, Dataset: {ds}, Dice: {d_dice:.4f}, IoU: {d_iou:.4f}')
        dict_plot[ds].append(d_dice)

    # Save best model
    if epoch_results['val'] > best:
        logging.info(f"### Best Model Saved (Dice improved from {best:.4f} to {epoch_results['val']:.4f}) ###")
        print(f"### Best Model Saved (Dice improved from {best:.4f} to {epoch_results['val']:.4f}) ###")
        best = epoch_results['val']
        test_dice_at_best_val = epoch_results['test']
        torch.save(model.state_dict(), os.path.join(save_path, f"{model_name}-best.pth"))


if __name__ == '__main__':
    # Initial defaults — change this to switch datasets
    dataset_name = 'BKAI'  # Options: 'ClinicDB', 'Kvasir', 'CVC-ColonDB', 'ETIS-LaribPolypDB', 'BKAI'

    parser = argparse.ArgumentParser()
    # Network related parameters
    parser.add_argument('--encoder', type=str,
                        default='pvt_v2_b2', help='Name of encoder: pvt_v2_b2, pvt_v2_b0, resnet18, resnet34 ...')
    parser.add_argument('--expansion_factor', type=int,
                        default=2, help='expansion factor in MSCB block')
    parser.add_argument('--kernel_sizes', type=int, nargs='+',
                        default=[1, 3, 5], help='multi-scale kernel sizes in MSDC block')
    parser.add_argument('--lgag_ks', type=int,
                        default=3, help='Kernel size in LGAG')
    parser.add_argument('--activation_mscb', type=str,
                        default='relu6', help='activation used in MSCB: relu6 or relu')
    parser.add_argument('--no_dw_parallel', action='store_true',
                        default=False, help='use this flag to disable depth-wise parallel convolutions')
    parser.add_argument('--concatenation', action='store_true',
                        default=False, help='use this flag to concatenate feature maps in MSDC block')
    parser.add_argument('--no_pretrain', action='store_true',
                        default=False, help='use this flag to turn off loading pretrained encoder weights')
    parser.add_argument('--pretrained_dir', type=str,
                        default='./pretrained_pth/pvt/', help='path to pretrained encoder dir')
    parser.add_argument('--supervision', type=str,
                        default='mutation', help='loss supervision: mutation, deep_supervision or last_layer')
    parser.add_argument('--epoch', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.0005)
    parser.add_argument('--batchsize', type=int, default=8)
    parser.add_argument('--test_batchsize', type=int, default=8)
    parser.add_argument('--img_size', type=int, default=352)
    parser.add_argument('--clip', type=float, default=0.5)
    parser.add_argument('--decay_rate', type=float, default=0.1)
    parser.add_argument('--decay_epoch', type=int, default=300)
    parser.add_argument('--color_image', default=True)
    parser.add_argument('--augmentation', default=True)
    parser.add_argument('--train_path', type=str, default=f'./data/polyp/target/{dataset_name}/train/')
    parser.add_argument('--test_path', type=str, default=f'./data/polyp/target/{dataset_name}/')
    parser.add_argument('--train_save', type=str, default='')
    opt = parser.parse_args()

    for run in [1]:
        dict_plot = {'val': [], 'test': []}
        best = 0.0
        test_dice_at_best_val = 0.0
        total_train_time = 0

        if opt.concatenation:
            aggregation = 'concat'
        else:
            aggregation = 'add'

        if opt.no_dw_parallel:
            dw_mode = 'series'
        else:
            dw_mode = 'parallel'

        timestamp = time.strftime('%H%M%S')
        # UWL tag in run_id makes it easy to distinguish from baseline runs
        run_id = (f"{dataset_name}_{opt.encoder}_EMCAD_UWL_kernel_sizes_{opt.kernel_sizes}_dw_{dw_mode}_{aggregation}_"
                  f"lgag_ks_{opt.lgag_ks}_ef{opt.expansion_factor}_act_mscb_{opt.activation_mscb}_"
                  f"bs{opt.batchsize}_cas_lr{opt.lr}_e{opt.epoch}_aug{opt.augmentation}_run{run}_t{timestamp}")
        run_id = run_id.replace('[', '').replace(']', '').replace(', ', '_')
        opt.train_save = f'./model_pth/{run_id}/'

        os.makedirs('logs', exist_ok=True)
        os.makedirs(opt.train_save, exist_ok=True)

        logging.basicConfig(filename=f'logs/train_log_{run_id}.log', level=logging.INFO,
                            format='[%(asctime)s] %(message)s', force=True)

        # Build model (original EMCAD architecture — no changes)
        model = EMCADNet(num_classes=1, kernel_sizes=opt.kernel_sizes, expansion_factor=opt.expansion_factor,
                         dw_parallel=not opt.no_dw_parallel, add=not opt.concatenation, lgag_ks=opt.lgag_ks,
                         activation=opt.activation_mscb, encoder=opt.encoder, pretrain=not opt.no_pretrain,
                         pretrained_dir=opt.pretrained_dir)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        # Build uncertainty loss weighter — 5 heads, 5 learnable log-variances
        loss_weighter = UncertaintyWeightedLoss(num_losses=5).to(device)
        print(f"UncertaintyWeightedLoss initialised with {sum(p.numel() for p in loss_weighter.parameters())} parameters")
        logging.info(f"UncertaintyWeightedLoss initialised | num_losses=5")

        print(f"Encoder: {opt.encoder} | Decoder: EMCAD | Loss: UncertaintyWeighted")
        cal_params_flops(model, opt.img_size, logging)

        # Include loss_weighter parameters so σ values are learned via backprop
        optimizer = torch.optim.AdamW(
            list(model.parameters()) + list(loss_weighter.parameters()),
            opt.lr,
            weight_decay=1e-4
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=opt.epoch, eta_min=1e-6)

        train_loader = get_loader(
            image_root=f'{opt.train_path}/images/', gt_root=f'{opt.train_path}/masks/',
            batchsize=opt.batchsize, trainsize=opt.img_size,
            shuffle=True, augmentation=opt.augmentation, split='train', color_image=opt.color_image
        )

        for epoch in range(1, opt.epoch + 1):
            adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
            train(train_loader, model, optimizer, epoch, opt, run_id, loss_weighter)
            scheduler.step()

        # Final summary with learned weights
        final_weights = loss_weighter.get_weights()
        final_log_vars = loss_weighter.get_log_vars()
        summary = (f"\n{'='*40}\n"
                   f"FINAL RESULTS: {run_id}\n"
                   f"Best Val Dice: {best:.4f}\n"
                   f"Test Dice at Best Val: {test_dice_at_best_val:.4f}\n"
                   f"Total Train Time: {total_train_time:.2f}s\n"
                   f"Final Learned Weights (precision per head):\n"
                   f"  p1 (fine):     {final_weights[0]}\n"
                   f"  p2:            {final_weights[1]}\n"
                   f"  p3:            {final_weights[2]}\n"
                   f"  p4 (coarse):   {final_weights[3]}\n"
                   f"  p1+p2+p3+p4:   {final_weights[4]}\n"
                   f"Final log_vars:  {final_log_vars}\n"
                   f"{'='*40}")
        print(summary)
        logging.info(summary)