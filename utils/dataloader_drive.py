# utils/dataloader_drive.py

import os
import glob
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF
import random


class DRIVEDataset(Dataset):
    """
    DRIVE retinal vessel segmentation dataset loader.
    Compatible with EMCAD's expected input format.
    
    Returns: (image tensor [3,H,W], mask tensor [1,H,W])
    """

    def __init__(self, image_dir, mask_dir, fov_dir=None,
                 img_size=352, split='train', augmentation=True):
        self.img_size = img_size
        self.split = split
        self.augmentation = augmentation and (split == 'train')

        # Collect image paths — DRIVE uses .tif format
        self.image_paths = sorted(glob.glob(os.path.join(image_dir, '*.tif')))
        self.mask_paths  = sorted(glob.glob(os.path.join(mask_dir,  '*.gif'))
                                  + glob.glob(os.path.join(mask_dir, '*.png')))
        self.fov_paths   = sorted(glob.glob(os.path.join(fov_dir, '*.gif'))
                                  + glob.glob(os.path.join(fov_dir, '*.png'))) \
                           if fov_dir else [None] * len(self.image_paths)

        assert len(self.image_paths) == len(self.mask_paths), \
            f"Image/mask count mismatch: {len(self.image_paths)} vs {len(self.mask_paths)}"

        # ImageNet normalisation — same as original EMCAD
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # ── Load ──────────────────────────────────────────────────
        image = Image.open(self.image_paths[idx]).convert('RGB')
        mask  = Image.open(self.mask_paths[idx]).convert('L')

        # ── Resize to EMCAD's expected input size ─────────────────
        image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        mask  = mask.resize((self.img_size, self.img_size),  Image.NEAREST)

        # ── Augmentation (train only) ──────────────────────────────
        if self.augmentation:
            # Random horizontal flip
            if random.random() > 0.5:
                image = TF.hflip(image)
                mask  = TF.hflip(mask)

            # Random vertical flip
            if random.random() > 0.5:
                image = TF.vflip(image)
                mask  = TF.vflip(mask)

            # Random rotation ±30 degrees
            angle = random.uniform(-30, 30)
            image = TF.rotate(image, angle)
            mask  = TF.rotate(mask,  angle)

        # ── To tensor ─────────────────────────────────────────────
        image = transforms.ToTensor()(image)   # [3, H, W], float [0,1]
        mask  = transforms.ToTensor()(mask)    # [1, H, W], float [0,1]

        # ── Normalise image (ImageNet stats, same as EMCAD) ───────
        image = self.normalize(image)

        # ── Binarise mask ─────────────────────────────────────────
        mask = (mask > 0.5).float()

        return image, mask


def get_drive_loader(image_dir, mask_dir, fov_dir=None,
                     batchsize=4, img_size=352,
                     split='train', augmentation=True):
    dataset = DRIVEDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        fov_dir=fov_dir,
        img_size=img_size,
        split=split,
        augmentation=augmentation
    )
    loader = DataLoader(
        dataset,
        batch_size=batchsize,
        shuffle=(split == 'train'),
        num_workers=2,
        pin_memory=True,
        drop_last=(split == 'train')
    )
    print(f"DRIVE {split} loader: {len(dataset)} images, "
          f"{len(loader)} batches of size {batchsize}")
    return loader