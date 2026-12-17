#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import time

import torch

from yolox.data import SegDataPrefetcher

from .trainer import Trainer


class SegTrainer(Trainer):
    """Trainer for YOLOX-Seg: batches carry instance maps next to the box labels."""

    def build_prefetcher(self, train_loader):
        return SegDataPrefetcher(train_loader)

    def train_one_iter(self):
        iter_start_time = time.time()

        inps, targets, masks = self.prefetcher.next()
        inps = inps.to(self.data_type)
        targets = targets.to(self.data_type)
        targets.requires_grad = False
        inps, targets, masks = self.exp.preprocess_seg(inps, targets, masks, self.input_size)
        data_end_time = time.time()

        with torch.cuda.amp.autocast(enabled=self.amp_training):
            outputs = self.model(inps, targets, masks)

        loss = outputs["total_loss"]

        self.optimizer.zero_grad()
        self.scaler.scale(loss).backward()
        self.scaler.step(self.optimizer)
        self.scaler.update()

        if self.use_model_ema:
            self.ema_model.update(self.model)

        lr = self.lr_scheduler.update_lr(self.progress_in_iter + 1)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr

        iter_end_time = time.time()
        self.meter.update(
            iter_time=iter_end_time - iter_start_time,
            data_time=data_end_time - iter_start_time,
            lr=lr,
            **outputs,
        )
