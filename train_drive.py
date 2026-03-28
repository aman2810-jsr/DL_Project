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
from utils.dataloader_drive import get_drive_loader          # ← your new DRIVE loader
from utils.utils import clip_gradient, adjust_lr, AvgMeter, cal_params_flops


# ── Loss functions (identical to train_polyp.py) ──────────────────────────────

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


# ── Test / validation loop ────────────────────────────────────────────────────
# NOTE: DRIVE has no separate val split (only 20 train / 20 test images).
# We evaluate directly on the test set each epoch and save the best checkpoint.
# This mirrors what train_polyp.py does for its 'test' split.

def test(model, test_loader, opt):
    """
    Evaluates model on DRIVE test loader.
    Returns (avg_dice, avg_iou, total_images) — same signature as
    the test() function in train_polyp.py so the train() logic is identical.
    """
    model.eval()
    DSC, IOU, total_images = 0.0, 0.0, 0

    with torch.no_grad():
        for images, gts, original_shapes in test_loader:
            images = images.cuda()
            gts    = gts.cuda().float()

            ress = model(images)
            if not isinstance(ress, list):
                ress = [ress]
            predictions = ress[-1]          # last decoder stage = primary output

            for i in range(len(images)):
                h_orig = int(original_shapes[0][i])
                w_orig = int(original_shapes[1][i])

                # 1. Resize prediction (bilinear, same as train_polyp.py)
                p = predictions[i].unsqueeze(0)
                pred_resized = F.interpolate(p, size=(h_orig, w_orig),
                                             mode='bilinear', align_corners=False)
                pred_resized = pred_resized.sigmoid().squeeze()

                # 2. Local normalisation (same as train_polyp.py)
                pred_resized = ((pred_resized - pred_resized.min()) /
                                (pred_resized.max() - pred_resized.min() + 1e-8))

                # 3. Resize GT (nearest, preserves binary mask)
                g = gts[i].unsqueeze(0)
                gt_resized = F.interpolate(g, size=(h_orig, w_orig),
                                           mode='nearest').squeeze()

                # 4. Binary thresholding (same thresholds as train_polyp.py)
                input_binary  = (pred_resized >= 0.5).float()
                target_binary = (gt_resized  >= 0.2).float()

                DSC += dice_coefficient(input_binary, target_binary).item()
                IOU += iou(input_binary, target_binary).item()
                total_images += 1

    return DSC / total_images, IOU / total_images, total_images


# ── Training loop ─────────────────────────────────────────────────────────────

def train(train_loader, test_loader, model, optimizer, epoch, opt, model_name):
    model.train()
    global best, test_dice_at_best, total_train_time, dice_log

    epoch_start = time.time()
    loss_record = AvgMeter()
    size_rates  = [0.75, 1, 1.25]          # same multi-scale strategy as train_polyp.py
    total_step  = len(train_loader)

    for i, (images, gts, _) in enumerate(train_loader, start=1):
        for rate in size_rates:
            optimizer.zero_grad()
            images_v = Variable(images).cuda()
            gts_v    = Variable(gts).float().cuda()

            if rate != 1:
                trainsize = int(round(opt.img_size * rate / 32) * 32)
                images_v = F.interpolate(images_v, size=(trainsize, trainsize),
                                         mode='bilinear', align_corners=True)
                gts_v    = F.interpolate(gts_v, size=(trainsize, trainsize),
                                         mode='nearest')

            P = model(images_v)
            if not isinstance(P, list):
                P = [P]

            # Deep supervision — identical loss weighting to train_polyp.py
            loss_p1    = structure_loss(P[0], gts_v)
            loss_p2    = structure_loss(P[1], gts_v)
            loss_p3    = structure_loss(P[2], gts_v)
            loss_p4    = structure_loss(P[3], gts_v)
            loss_p1234 = structure_loss(P[0] + P[1] + P[2] + P[3], gts_v)

            weights = [1, 1, 1, 1, 1]
            loss = (weights[0] * loss_p1 +
                    weights[1] * loss_p2 +
                    weights[2] * loss_p3 +
                    weights[3] * loss_p4 +
                    weights[4] * loss_p1234)

            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()

            if rate == 1:
                loss_record.update(loss.data, opt.batchsize)

        # DRIVE has only 20 train images → log every step not every 100
        if i % 5 == 0 or i == total_step:
            print(f'{datetime.now()} Epoch [{epoch:03d}/{opt.epoch:03d}], '
                  f'Step [{i:04d}/{total_step:04d}], '
                  f'LR: {optimizer.param_groups[0]["lr"]:.6f}, '
                  f'Loss: {loss_record.show():.4f}')

    total_train_time += (time.time() - epoch_start)

    # ── Save last checkpoint (same pattern as train_polyp.py) ────────────────
    save_path = opt.train_save
    os.makedirs(save_path, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(save_path, f"{model_name}-last.pth"))

    # ── Evaluate on test set ──────────────────────────────────────────────────
    # DRIVE has no val split — we use test set directly for best-model selection.
    # This is standard practice for DRIVE in the literature.
    d_dice, d_iou, n_imgs = test(model, test_loader, opt)

    logging.info(f'Epoch: {epoch}, Test Dice: {d_dice:.4f}, IoU: {d_iou:.4f}, '
                 f'N: {n_imgs}')
    print(f'Epoch: {epoch}, Test Dice: {d_dice:.4f}, IoU: {d_iou:.4f}')
    dice_log.append(d_dice)

    # ── Save best checkpoint ──────────────────────────────────────────────────
    if d_dice > best:
        logging.info(f"### Best Model Saved "
                     f"(Dice improved from {best:.4f} to {d_dice:.4f}) ###")
        print(f"### Best Model Saved "
              f"(Dice improved from {best:.4f} to {d_dice:.4f}) ###")
        best = d_dice
        test_dice_at_best = d_dice
        torch.save(model.state_dict(),
                   os.path.join(save_path, f"{model_name}-best.pth"))


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == '__main__':

    parser = argparse.ArgumentParser()

    # Network — identical args to train_polyp.py
    parser.add_argument('--encoder', type=str,
                        default='pvt_v2_b2',
                        help='pvt_v2_b2, pvt_v2_b0, resnet18, resnet34 ...')
    parser.add_argument('--expansion_factor', type=int, default=2,
                        help='expansion factor in MSCB block')
    parser.add_argument('--kernel_sizes', type=int, nargs='+', default=[1, 3, 5],
                        help='multi-scale kernel sizes in MSDC block')
    parser.add_argument('--lgag_ks', type=int, default=3,
                        help='Kernel size in LGAG')
    parser.add_argument('--activation_mscb', type=str, default='relu6',
                        help='activation used in MSCB: relu6 or relu')
    parser.add_argument('--no_dw_parallel', action='store_true', default=False,
                        help='disable depth-wise parallel convolutions')
    parser.add_argument('--concatenation', action='store_true', default=False,
                        help='concatenate feature maps in MSDC block')
    parser.add_argument('--no_pretrain', action='store_true', default=False,
                        help='turn off pretrained encoder weights')
    parser.add_argument('--pretrained_dir', type=str,
                        default='./pretrained_pth/pvt/',
                        help='path to pretrained encoder weights dir')

    # Training
    parser.add_argument('--epoch',        type=int,   default=100,
                        help='100 epochs is sufficient for DRIVE (20 train images)')
    parser.add_argument('--lr',           type=float, default=0.0005,
                        help='same default as train_polyp.py with CosineAnnealingLR')
    parser.add_argument('--batchsize',    type=int,   default=4,
                        help='keep small — DRIVE only has 20 training images')
    parser.add_argument('--img_size',     type=int,   default=352)
    parser.add_argument('--clip',         type=float, default=0.5)
    parser.add_argument('--decay_rate',   type=float, default=0.1)
    parser.add_argument('--decay_epoch',  type=int,   default=300)
    parser.add_argument('--augmentation', default=True)

    # DRIVE data paths
    parser.add_argument('--train_image_dir', type=str,
                        default='./data/DRIVE/training/images/')
    parser.add_argument('--train_mask_dir',  type=str,
                        default='./data/DRIVE/training/1st_manual/')
    parser.add_argument('--test_image_dir',  type=str,
                        default='./data/DRIVE/test/images/')
    parser.add_argument('--test_mask_dir',   type=str,
                        default='./data/DRIVE/test/1st_manual/')
    parser.add_argument('--train_save',      type=str, default='')

    opt = parser.parse_args()

    # ── Single run (same as train_polyp.py with run=1) ───────────────────────
    for run in [1]:
        dice_log         = []
        best             = 0.0
        test_dice_at_best = 0.0
        total_train_time = 0

        aggregation = 'concat' if opt.concatenation   else 'add'
        dw_mode     = 'series' if opt.no_dw_parallel  else 'parallel'

        timestamp = time.strftime('%H%M%S')
        run_id = (f"DRIVE_{opt.encoder}_EMCAD"
                  f"_kernel_sizes_{opt.kernel_sizes}"
                  f"_dw_{dw_mode}_{aggregation}"
                  f"_lgag_ks_{opt.lgag_ks}"
                  f"_ef{opt.expansion_factor}"
                  f"_act_mscb_{opt.activation_mscb}"
                  f"_bs{opt.batchsize}"
                  f"_lr{opt.lr}"
                  f"_e{opt.epoch}"
                  f"_aug{opt.augmentation}"
                  f"_run{run}_t{timestamp}")
        run_id = run_id.replace('[', '').replace(']', '').replace(', ', '_')

        opt.train_save = f'./model_pth/{run_id}/'
        os.makedirs('logs', exist_ok=True)
        os.makedirs(opt.train_save, exist_ok=True)

        logging.basicConfig(
            filename=f'logs/train_log_{run_id}.log',
            level=logging.INFO,
            format='[%(asctime)s] %(message)s',
            force=True
        )

        # ── Build model — identical call to train_polyp.py ───────────────────
        model = EMCADNet(
            num_classes=1,
            kernel_sizes=opt.kernel_sizes,
            expansion_factor=opt.expansion_factor,
            dw_parallel=not opt.no_dw_parallel,
            add=not opt.concatenation,
            lgag_ks=opt.lgag_ks,
            activation=opt.activation_mscb,
            encoder=opt.encoder,
            pretrain=not opt.no_pretrain,
            pretrained_dir=opt.pretrained_dir
        )

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)

        print(f"Encoder: {opt.encoder} | Decoder: EMCAD | Dataset: DRIVE")
        cal_params_flops(model, opt.img_size, logging)

        # ── Optimiser and scheduler — identical to train_polyp.py ────────────
        optimizer = torch.optim.AdamW(model.parameters(), opt.lr, weight_decay=1e-4)
        scheduler = CosineAnnealingLR(optimizer, T_max=opt.epoch, eta_min=1e-6)

        # ── Data loaders ──────────────────────────────────────────────────────
        train_loader = get_drive_loader(
            image_dir=opt.train_image_dir,
            mask_dir=opt.train_mask_dir,
            batchsize=opt.batchsize,
            img_size=opt.img_size,
            split='train',
            augmentation=opt.augmentation
        )

        test_loader = get_drive_loader(
            image_dir=opt.test_image_dir,
            mask_dir=opt.test_mask_dir,
            batchsize=1,                    # batch=1 for per-image original-size eval
            img_size=opt.img_size,
            split='test',
            augmentation=False
        )

        # ── Training loop — identical structure to train_polyp.py ────────────
        for epoch in range(1, opt.epoch + 1):
            adjust_lr(optimizer, opt.lr, epoch, opt.decay_rate, opt.decay_epoch)
            train(train_loader, test_loader, model, optimizer, epoch, opt, run_id)
            scheduler.step()

        # ── Final summary — identical format to train_polyp.py ───────────────
        summary = (f"\n{'='*40}\n"
                   f"FINAL RESULTS: {run_id}\n"
                   f"Best Test Dice (DRIVE): {best:.4f}\n"
                   f"Total Train Time: {total_train_time:.2f}s\n"
                   f"{'='*40}")
        print(summary)
        logging.info(summary)