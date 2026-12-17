#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
YOLOX head with a YOLACT-style instance mask branch.

* ``proto``: a small FCN on the stride-8 FPN feature producing ``num_protos``
  prototype masks at stride 4.
* ``mask_preds``: per level, a 1x1 conv on the regression feature predicting
  ``num_protos`` mask coefficients per anchor.
* An instance mask is ``sigmoid(coef @ protos)`` cropped to its box.

Label assignment is the unchanged SimOTA of :class:`YOLOXHead`; the mask loss is
computed on exactly the anchors it assigns as foreground.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from yolox.utils import meshgrid

from .network_blocks import BaseConv
from .yolo_head import YOLOXHead


class YOLOXSegHead(YOLOXHead):
    def __init__(
        self,
        num_classes,
        width=1.0,
        strides=[8, 16, 32],
        in_channels=[256, 512, 1024],
        act="silu",
        depthwise=False,
        num_protos=32,
        mask_loss_weight=2.5,
        mask_loss_max_fg=256,
    ):
        """
        Args:
            num_protos (int): number of prototype masks / mask coefficients.
            mask_loss_weight (float): weight of the mask loss in the total loss.
            mask_loss_max_fg (int | None): at most this many foreground anchors per image
                are used for the mask loss (random subset), bounding GPU memory.
        """
        super().__init__(num_classes, width, strides, in_channels, act, depthwise)
        self.num_protos = num_protos
        self.mask_loss_weight = mask_loss_weight
        self.mask_loss_max_fg = mask_loss_max_fg

        self.mask_preds = nn.ModuleList(
            [
                nn.Conv2d(int(256 * width), num_protos, kernel_size=1, stride=1, padding=0)
                for _ in in_channels
            ]
        )
        c_in, c_p = int(in_channels[0] * width), int(256 * width)
        self.proto = nn.Sequential(
            BaseConv(c_in, c_p, 3, 1, act=act),
            nn.Upsample(scale_factor=2, mode="nearest"),
            BaseConv(c_p, c_p, 3, 1, act=act),
            BaseConv(c_p, c_p, 3, 1, act=act),
            nn.Conv2d(c_p, num_protos, kernel_size=1),
        )
        self._assign_cache = {}

    # ------------------------------------------------------------------ forward
    def forward(self, xin, labels=None, imgs=None, masks=None):
        protos = self.proto(xin[0])  # [B, num_protos, H/4, W/4]

        outputs, origin_preds, x_shifts, y_shifts, expanded_strides = [], [], [], [], []
        for k, (cls_conv, reg_conv, stride_this_level, x) in enumerate(
            zip(self.cls_convs, self.reg_convs, self.strides, xin)
        ):
            x = self.stems[k](x)
            cls_feat = cls_conv(x)
            cls_output = self.cls_preds[k](cls_feat)
            reg_feat = reg_conv(x)
            reg_output = self.reg_preds[k](reg_feat)
            obj_output = self.obj_preds[k](reg_feat)
            coef_output = self.mask_preds[k](reg_feat)

            if self.training:
                output = torch.cat([reg_output, obj_output, cls_output, coef_output], 1)
                output, grid = self.get_output_and_grid(
                    output, k, stride_this_level, xin[0].type()
                )
                x_shifts.append(grid[:, :, 0])
                y_shifts.append(grid[:, :, 1])
                expanded_strides.append(
                    torch.zeros(1, grid.shape[1]).fill_(stride_this_level).type_as(xin[0])
                )
                if self.use_l1:
                    batch_size = reg_output.shape[0]
                    hsize, wsize = reg_output.shape[-2:]
                    reg_output = reg_output.view(batch_size, 1, 4, hsize, wsize)
                    reg_output = reg_output.permute(0, 1, 3, 4, 2).reshape(batch_size, -1, 4)
                    origin_preds.append(reg_output.clone())
            else:
                output = torch.cat(
                    [reg_output, obj_output.sigmoid(), cls_output.sigmoid(), coef_output], 1
                )
            outputs.append(output)

        if self.training:
            outputs = torch.cat(outputs, 1)
            n_det = 5 + self.num_classes
            self._assign_cache = {}
            loss, iou_loss, obj_loss, cls_loss, l1_loss, num_fg = self.get_losses(
                imgs,
                x_shifts,
                y_shifts,
                expanded_strides,
                labels,
                outputs[..., :n_det],
                origin_preds,
                dtype=xin[0].dtype,
            )
            mask_loss = self.mask_loss_weight * self.get_mask_loss(
                outputs[..., n_det:], protos, labels, masks, imgs.shape[-2:]
            )
            self._assign_cache = {}
            return loss + mask_loss, iou_loss, obj_loss, cls_loss, l1_loss, mask_loss, num_fg

        self.hw = [x.shape[-2:] for x in outputs]
        # [batch, n_anchors_all, 5 + num_classes + num_protos]
        outputs = torch.cat([x.flatten(start_dim=2) for x in outputs], dim=2).permute(0, 2, 1)
        if self.decode_in_inference:
            outputs = self.decode_outputs(outputs, dtype=xin[0].type())
        return outputs, protos

    def get_output_and_grid(self, output, k, stride, dtype):
        grid = self.grids[k]
        batch_size, n_ch, hsize, wsize = output.shape
        if grid.shape[2:4] != output.shape[2:4]:
            yv, xv = meshgrid([torch.arange(hsize), torch.arange(wsize)])
            grid = torch.stack((xv, yv), 2).view(1, 1, hsize, wsize, 2).type(dtype)
            self.grids[k] = grid

        output = output.view(batch_size, 1, n_ch, hsize, wsize)
        output = output.permute(0, 1, 3, 4, 2).reshape(batch_size, hsize * wsize, -1)
        grid = grid.view(1, -1, 2)
        output[..., :2] = (output[..., :2] + grid) * stride
        output[..., 2:4] = torch.exp(output[..., 2:4]) * stride
        return output, grid

    # ------------------------------------------------------------------ losses
    @torch.no_grad()
    def get_assignments(self, batch_idx, *args, **kwargs):
        """SimOTA from the parent; additionally remembers the result for the mask loss."""
        res = super().get_assignments(batch_idx, *args, **kwargs)
        _, fg_mask, _, matched_gt_inds, _ = res
        self._assign_cache[batch_idx] = (fg_mask, matched_gt_inds)
        return res

    def get_mask_loss(self, coefs, protos, labels, masks, input_hw):
        """BCE between predicted and (soft) GT instance masks, inside the GT box, averaged per instance.

        Args:
            coefs: [B, n_anchors_all, num_protos] mask coefficients.
            protos: [B, num_protos, Hp, Wp] prototypes.
            labels: [B, max_labels, 5] rows of [cls, cx, cy, w, h] in input pixels.
            masks: [B, Hm, Wm] uint8 instance maps (value i + 1 == labels[:, i]); any
                resolution that area-pools onto the prototype grid (input res is best).
            input_hw: network input size, used to map boxes onto the prototype grid.
        """
        if masks is None:
            raise ValueError("YOLOXSegHead needs instance masks for training")
        with torch.autocast(device_type=protos.device.type, enabled=False):
            protos = protos.float()
            coefs = coefs.float()
            hp, wp = protos.shape[-2:]
            sy, sx = input_hw[0] / hp, input_hw[1] / wp
            ys = torch.arange(hp, device=protos.device, dtype=torch.float32) + 0.5
            xs = torch.arange(wp, device=protos.device, dtype=torch.float32) + 0.5

            total = protos.new_zeros(())
            n_used = 0
            for b, (fg_mask, gt_inds) in self._assign_cache.items():
                if gt_inds.numel() == 0:
                    continue
                coef = coefs[b][fg_mask]
                if self.mask_loss_max_fg and coef.shape[0] > self.mask_loss_max_fg:
                    sel = torch.randperm(coef.shape[0], device=coef.device)[: self.mask_loss_max_fg]
                    coef, gt_inds = coef[sel], gt_inds[sel]
                n = coef.shape[0]

                pred = (coef @ protos[b].view(self.num_protos, -1)).view(n, hp, wp)
                # soft targets: per-GT binary mask area-pooled onto the prototype grid, so
                # the logits learn sub-pixel boundaries (maps may be finer than the protos)
                uniq, inverse = torch.unique(gt_inds, return_inverse=True)
                gt_u = (masks[b][None] == (uniq + 1).view(-1, 1, 1).to(masks.dtype)).float()
                if gt_u.shape[-2:] != (hp, wp):
                    gt_u = F.interpolate(gt_u[:, None], size=(hp, wp), mode="area")[:, 0]
                gt = gt_u[inverse]

                box = labels[b, gt_inds, 1:5].float()  # cx, cy, w, h (input pixels)
                x1 = ((box[:, 0] - box[:, 2] / 2) / sx).view(-1, 1, 1)
                x2 = ((box[:, 0] + box[:, 2] / 2) / sx).view(-1, 1, 1)
                y1 = ((box[:, 1] - box[:, 3] / 2) / sy).view(-1, 1, 1)
                y2 = ((box[:, 1] + box[:, 3] / 2) / sy).view(-1, 1, 1)
                crop = (
                    (xs.view(1, 1, -1) >= x1) & (xs.view(1, 1, -1) < x2)
                    & (ys.view(1, -1, 1) >= y1) & (ys.view(1, -1, 1) < y2)
                ).float()

                loss = F.binary_cross_entropy_with_logits(pred, gt, reduction="none")
                area = crop.sum((1, 2)).clamp(min=1.0)
                total = total + ((loss * crop).sum((1, 2)) / area).sum()
                n_used += n

            if n_used == 0:
                # keep the graph connected so DDP / AMP see a gradient for every parameter
                return (protos.sum() + coefs.sum()) * 0.0
            return total / n_used
