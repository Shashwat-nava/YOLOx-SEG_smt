#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import torch.nn as nn

from .yolo_head_seg import YOLOXSegHead
from .yolo_pafpn import YOLOPAFPN


class YOLOXSeg(nn.Module):
    """YOLOX with an instance segmentation head.

    Training: ``model(images, targets, masks)`` returns a dict of losses.
    Inference: ``model(images)`` returns ``(outputs, protos)`` where ``outputs`` is
    ``[B, n_anchors, 5 + num_classes + num_protos]`` and ``protos`` is
    ``[B, num_protos, H/4, W/4]``; use :func:`yolox.utils.postprocess_seg` on them.
    """

    def __init__(self, backbone=None, head=None):
        super().__init__()
        self.backbone = backbone if backbone is not None else YOLOPAFPN()
        self.head = head if head is not None else YOLOXSegHead(80)

    def forward(self, x, targets=None, masks=None):
        fpn_outs = self.backbone(x)
        if self.training:
            assert targets is not None and masks is not None
            loss, iou_loss, conf_loss, cls_loss, l1_loss, mask_loss, num_fg = self.head(
                fpn_outs, targets, x, masks
            )
            return {
                "total_loss": loss,
                "iou_loss": iou_loss,
                "l1_loss": l1_loss,
                "conf_loss": conf_loss,
                "cls_loss": cls_loss,
                "mask_loss": mask_loss,
                "num_fg": num_fg,
            }
        return self.head(fpn_outs)
