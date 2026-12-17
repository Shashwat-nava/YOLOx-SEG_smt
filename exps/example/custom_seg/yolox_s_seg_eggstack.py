#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
YOLOX-S instance segmentation: egg stacks (1 class), 640x640 input.

Dataset: converted from segmentation_dataset_stack with
    PYTHONPATH=$PWD python tools/labelme2coco_seg.py \
        --src /path/to/segmentation_dataset_stack \
        --out datasets/egg_stack_coco

Train:
    PYTHONPATH=$PWD python tools/train.py -f exps/example/custom_seg/yolox_s_seg_eggstack.py \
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

        # ---- dataset ----
        self.data_dir = "datasets/egg_stack_coco"
        self.train_ann = "instances_train.json"
        self.val_ann = "instances_val.json"
        self.train_name = "train"
        self.val_name = "val"
        self.num_classes = 1

        # ---- input ----
        self.input_size = (640, 640)
        self.test_size = (640, 640)

        # ---- schedule (154 train images -> ~20 iters/epoch at batch 8) ----
        self.max_epoch = 150
        self.no_aug_epochs = 20
        self.warmup_epochs = 5
        self.eval_interval = 5
        self.data_num_workers = 4
