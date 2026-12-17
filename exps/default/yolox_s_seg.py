#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# YOLOX-S instance segmentation on COCO (datasets/COCO).
import os

from yolox.exp import SegExp


class Exp(SegExp):
    def __init__(self):
        super().__init__()
        self.depth = 0.33
        self.width = 0.50
        self.exp_name = os.path.split(os.path.realpath(__file__))[1].split(".")[0]
