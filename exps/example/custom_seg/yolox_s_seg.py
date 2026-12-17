#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
YOLOX-S instance segmentation on a custom COCO-format dataset.

Expected layout (polygon or RLE "segmentation" in every annotation):

    <data_dir>/
        annotations/instances_train.json
        annotations/instances_val.json
        train/   <- images referenced by instances_train.json
        val/     <- images referenced by instances_val.json

Train (from the repo root, fine-tuning from the COCO detection weights):

    PYTHONPATH=$PWD python tools/train.py -f exps/example/custom_seg/yolox_s_seg.py \
        -d 1 -b 8 --fp16 -o -c pretrained/yolox_s.pth
"""
import os

from yolox.exp import SegExp


class Exp(SegExp):
    def __init__(self):
        super().__init__()
        # ---- model: YOLOX-S ----
        self.depth = 0.33
        self.width = 0.50
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]

        # ---- dataset: edit these ----
        self.data_dir = "datasets/my_seg_dataset"
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.train_name = "train"
        self.val_name = "val"
        self.num_classes = 1

        # ---- schedule ----
        self.max_epoch = 100
        self.no_aug_epochs = 15
        self.warmup_epochs = 3
        self.eval_interval = 5
        self.data_num_workers = 4

        # ---- input ----
        self.input_size = (640, 640)
        self.test_size = (640, 640)
