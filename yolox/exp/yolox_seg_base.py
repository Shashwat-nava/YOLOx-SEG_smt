#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Experiment base class for YOLOX-Seg (instance segmentation)."""
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from .yolox_base import Exp

__all__ = ["SegExp"]


class SegExp(Exp):
    def __init__(self):
        super().__init__()
        # ---------------- segmentation config ---------------- #
        # number of prototype masks / mask coefficients per anchor
        self.num_protos = 32
        # downsampling of the GT instance maps w.r.t. the input. 1 (full res) gives soft,
        # area-pooled mask targets and the sharpest masks; 4 (= prototype stride) saves
        # dataloader memory at the cost of coarser boundaries.
        self.mask_ratio = 1
        # weight of the mask loss in the total loss
        self.mask_loss_weight = 2.5
        # max foreground anchors per image used by the mask loss (bounds GPU memory);
        # None uses all of them
        self.mask_loss_max_fg = 256
        # max detections per image kept for mask evaluation
        self.test_max_det = 100
        # names of the image folders under data_dir
        self.train_name = "train2017"
        self.val_name = "val2017"

    def get_model(self):
        from yolox.models import YOLOPAFPN, YOLOXSeg, YOLOXSegHead

        def init_yolo(M):
            for m in M.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eps = 1e-3
                    m.momentum = 0.03

        if getattr(self, "model", None) is None:
            in_channels = [256, 512, 1024]
            backbone = YOLOPAFPN(self.depth, self.width, in_channels=in_channels, act=self.act)
            head = YOLOXSegHead(
                self.num_classes,
                self.width,
                in_channels=in_channels,
                act=self.act,
                num_protos=self.num_protos,
                mask_loss_weight=self.mask_loss_weight,
                mask_loss_max_fg=self.mask_loss_max_fg,
            )
            self.model = YOLOXSeg(backbone, head)

        self.model.apply(init_yolo)
        self.model.head.initialize_biases(1e-2)
        self.model.train()
        return self.model

    def get_dataset(self, cache: bool = False, cache_type: str = "ram"):
        from yolox.data import COCOSegDataset, TrainTransformSeg

        return COCOSegDataset(
            data_dir=self.data_dir,
            json_file=self.train_ann,
            name=self.train_name,
            img_size=self.input_size,
            preproc=TrainTransformSeg(
                max_labels=50, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob,
                mask_ratio=self.mask_ratio,
            ),
            cache=cache,
            cache_type=cache_type,
        )

    def get_data_loader(self, batch_size, is_distributed, no_aug=False, cache_img: str = None):
        from yolox.data import (
            DataLoader,
            InfiniteSampler,
            MosaicSegDataset,
            TrainTransformSeg,
            YoloBatchSampler,
            worker_init_reset_seed
        )
        from yolox.utils import wait_for_the_master

        if self.dataset is None:
            with wait_for_the_master():
                assert cache_img is None, \
                    "cache_img must be None if you didn't create self.dataset before launch"
                self.dataset = self.get_dataset(cache=False, cache_type=cache_img)

        self.dataset = MosaicSegDataset(
            dataset=self.dataset,
            mosaic=not no_aug,
            img_size=self.input_size,
            preproc=TrainTransformSeg(
                max_labels=120, flip_prob=self.flip_prob, hsv_prob=self.hsv_prob,
                mask_ratio=self.mask_ratio,
            ),
            degrees=self.degrees,
            translate=self.translate,
            mosaic_scale=self.mosaic_scale,
            mixup_scale=self.mixup_scale,
            shear=self.shear,
            enable_mixup=self.enable_mixup,
            mosaic_prob=self.mosaic_prob,
            mixup_prob=self.mixup_prob,
        )

        if is_distributed:
            batch_size = batch_size // dist.get_world_size()

        sampler = InfiniteSampler(len(self.dataset), seed=self.seed if self.seed else 0)
        batch_sampler = YoloBatchSampler(
            sampler=sampler, batch_size=batch_size, drop_last=False, mosaic=not no_aug,
        )
        dataloader_kwargs = {
            "num_workers": self.data_num_workers,
            "pin_memory": True,
            "batch_sampler": batch_sampler,
            "worker_init_fn": worker_init_reset_seed,
        }
        return DataLoader(self.dataset, **dataloader_kwargs)

    def preprocess_seg(self, inputs, targets, masks, tsize):
        """Multi-scale resize of images, boxes and instance maps."""
        inputs, targets = self.preprocess(inputs, targets, tsize)
        mask_hw = (tsize[0] // self.mask_ratio, tsize[1] // self.mask_ratio)
        if tuple(masks.shape[-2:]) != mask_hw:
            masks = F.interpolate(masks[:, None].float(), size=mask_hw, mode="nearest")[:, 0]
            masks = masks.to(torch.uint8)
        return inputs, targets, masks

    def get_eval_dataset(self, **kwargs):
        from yolox.data import COCOSegDataset, ValTransform

        testdev = kwargs.get("testdev", False)
        legacy = kwargs.get("legacy", False)
        return COCOSegDataset(
            data_dir=self.data_dir,
            json_file=self.val_ann if not testdev else self.test_ann,
            name=self.val_name if not testdev else "test2017",
            img_size=self.test_size,
            preproc=ValTransform(legacy=legacy),
        )

    def get_evaluator(self, batch_size, is_distributed, testdev=False, legacy=False):
        from yolox.evaluators import COCOSegEvaluator

        return COCOSegEvaluator(
            dataloader=self.get_eval_loader(
                batch_size, is_distributed, testdev=testdev, legacy=legacy
            ),
            img_size=self.test_size,
            confthre=self.test_conf,
            nmsthre=self.nmsthre,
            num_classes=self.num_classes,
            testdev=testdev,
            max_det=self.test_max_det,
        )

    def get_trainer(self, args):
        from yolox.core import SegTrainer

        return SegTrainer(self, args)
