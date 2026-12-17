#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Post-processing helpers for YOLOX-Seg."""
import cv2
import numpy as np

import torch
import torch.nn.functional as F
import torchvision

__all__ = ["postprocess_seg", "process_masks", "vis_seg"]


def postprocess_seg(
    prediction, num_classes, conf_thre=0.7, nms_thre=0.45, class_agnostic=False, max_det=300
):
    """``postprocess`` that keeps the mask coefficients.

    Args:
        prediction: [B, n_anchors, 5 + num_classes + num_protos] (decoded, cxcywh).
    Returns:
        list (per image) of ``None`` or a tensor [n, 7 + num_protos] with rows
        ``(x1, y1, x2, y2, obj_conf, class_conf, class_pred, *mask_coefs)``,
        sorted by score, at most ``max_det`` rows.
    """
    prediction = prediction.clone()
    box = prediction[..., :4].clone()
    prediction[..., 0] = box[..., 0] - box[..., 2] / 2
    prediction[..., 1] = box[..., 1] - box[..., 3] / 2
    prediction[..., 2] = box[..., 0] + box[..., 2] / 2
    prediction[..., 3] = box[..., 1] + box[..., 3] / 2

    output = [None for _ in range(len(prediction))]
    for i, image_pred in enumerate(prediction):
        if not image_pred.size(0):
            continue
        class_conf, class_pred = torch.max(image_pred[:, 5: 5 + num_classes], 1, keepdim=True)
        conf_mask = (image_pred[:, 4] * class_conf.squeeze(1) >= conf_thre)
        detections = torch.cat(
            (image_pred[:, :5], class_conf, class_pred.float(), image_pred[:, 5 + num_classes:]), 1
        )[conf_mask]
        if not detections.size(0):
            continue
        scores = detections[:, 4] * detections[:, 5]
        if class_agnostic:
            keep = torchvision.ops.nms(detections[:, :4], scores, nms_thre)
        else:
            keep = torchvision.ops.batched_nms(detections[:, :4], scores, detections[:, 6], nms_thre)
        output[i] = detections[keep[:max_det]]  # nms returns indices sorted by score
    return output


def process_masks(protos, coefs, boxes, input_hw, ratio, orig_hw, chunk=None):
    """Assemble instance masks at the original image resolution.

    Args:
        protos: [num_protos, Hp, Wp] prototypes of one image.
        coefs: [n, num_protos] mask coefficients of its detections.
        boxes: [n, 4] xyxy boxes in network-input pixels.
        input_hw: (H, W) network input size.
        ratio: resize ratio used by ``preproc`` (input = original * ratio, padded bottom/right).
        orig_hw: (h, w) original image size.
        chunk: process this many detections at a time (default: ~256 MB of float32 per chunk).
    Yields:
        (start, bool masks [k, h, w]) for consecutive chunks of detections.
    """
    h, w = int(orig_hw[0]), int(orig_hw[1])
    nm, hp, wp = protos.shape
    if chunk is None:
        chunk = max(1, int(64e6 // max(h * w, int(input_hw[0]) * int(input_hw[1]), 1)))
    h_r = min(int(round(h * ratio)), int(input_hw[0]))
    w_r = min(int(round(w * ratio)), int(input_hw[1]))
    protos = protos.float().view(nm, -1)
    ys = torch.arange(h, device=protos.device, dtype=torch.float32).view(1, -1, 1) + 0.5
    xs = torch.arange(w, device=protos.device, dtype=torch.float32).view(1, 1, -1) + 0.5
    for s in range(0, coefs.shape[0], chunk):
        c = coefs[s: s + chunk].float()
        logits = (c @ protos).view(-1, hp, wp)
        logits = F.interpolate(logits[None], size=tuple(input_hw), mode="bilinear", align_corners=False)[0]
        logits = logits[:, :h_r, :w_r]
        logits = F.interpolate(logits[None], size=(h, w), mode="bilinear", align_corners=False)[0]
        b = boxes[s: s + chunk].float() / ratio
        crop = (
            (xs >= b[:, 0].view(-1, 1, 1)) & (xs < b[:, 2].view(-1, 1, 1))
            & (ys >= b[:, 1].view(-1, 1, 1)) & (ys < b[:, 3].view(-1, 1, 1))
        )
        yield s, (logits > 0) & crop  # sigmoid(x) > 0.5  <=>  x > 0


def vis_seg(img, boxes, scores, cls_ids, masks, conf=0.5, class_names=None, alpha=0.45):
    """Draw boxes and semi-transparent masks (``masks``: bool numpy [n, h, w])."""
    from .visualize import _COLORS

    out = img.copy()
    for i in range(len(boxes)):
        if scores[i] < conf:
            continue
        cls_id = int(cls_ids[i])
        color = (_COLORS[cls_id % len(_COLORS)] * 255).astype(np.uint8)
        m = masks[i]
        out[m] = (out[m] * (1 - alpha) + color * alpha).astype(np.uint8)
    for i in range(len(boxes)):
        if scores[i] < conf:
            continue
        cls_id = int(cls_ids[i])
        color = (_COLORS[cls_id % len(_COLORS)] * 255).astype(np.uint8).tolist()
        x0, y0, x1, y1 = [int(v) for v in boxes[i]]
        name = class_names[cls_id] if class_names else str(cls_id)
        text = "{}:{:.1f}%".format(name, scores[i] * 100)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, 2)
        cv2.putText(out, text, (x0, max(y0 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1,
                    cv2.LINE_AA)
    return out
