#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
Augmentations for YOLOX-Seg.

Instances are represented by ``segments``: a list (one entry per instance, aligned
with the rows of the box/label array) of lists of float32 (k, 2) polygons in pixel
coordinates. Every geometric op transforms the polygons, and boxes are re-derived
from the (clipped) polygons so they stay tight under rotation/shear.
"""
import random

import cv2
import numpy as np

from yolox.utils import xyxy2cxcywh

from .data_augment import augment_hsv, get_affine_matrix, preproc

__all__ = [
    "clip_segments",
    "segments_to_boxes",
    "random_affine_seg",
    "mirror_seg",
    "rasterize_instance_map",
    "TrainTransformSeg",
]


def clip_segments(segments, width, height):
    for parts in segments:
        for p in parts:
            np.clip(p[:, 0], 0, width, out=p[:, 0])
            np.clip(p[:, 1], 0, height, out=p[:, 1])
    return segments


def segments_to_boxes(segments):
    """xyxy box of every instance (all of its parts); zeros if it has no points."""
    boxes = np.zeros((len(segments), 4), dtype=np.float32)
    for i, parts in enumerate(segments):
        pts = [p for p in parts if len(p)]
        if not pts:
            continue
        pts = np.concatenate(pts, 0)
        boxes[i] = (pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max())
    return boxes


def transform_segments(segments, scale=1.0, dx=0.0, dy=0.0):
    return [[p * scale + np.array([dx, dy], np.float32) for p in parts] for parts in segments]


def random_affine_seg(
    img, targets, segments, target_size=(640, 640), degrees=10, translate=0.1, scales=0.1, shear=10
):
    """``random_affine`` that also warps polygons; boxes are recomputed from the polygons."""
    M, _ = get_affine_matrix(target_size, degrees, translate, scales, shear)
    img = cv2.warpAffine(img, M, dsize=target_size, borderValue=(114, 114, 114))
    if len(targets) > 0:
        A, t = M[:, :2].T.astype(np.float32), M[:, 2].astype(np.float32)
        segments = [[p @ A + t for p in parts] for parts in segments]
        segments = clip_segments(segments, target_size[0], target_size[1])
        targets[:, :4] = segments_to_boxes(segments)
    return img, targets, segments


def mirror_seg(image, boxes, segments, prob=0.5):
    _, width, _ = image.shape
    if random.random() < prob:
        image = image[:, ::-1]
        boxes[:, 0::2] = width - boxes[:, 2::-2]
        for parts in segments:
            for p in parts:
                p[:, 0] = width - p[:, 0]
    return image, boxes, segments


def _polygon_area(parts):
    return sum(abs(cv2.contourArea(p.astype(np.float32))) for p in parts if len(p) >= 3)


def rasterize_instance_map(segments, out_hw, ratio, shift=4):
    """Draw instances into one uint8 map: pixel value ``i + 1`` belongs to instance ``i``.

    Large instances are drawn first so that small ones stay visible where they overlap
    (the same "overlap mask" scheme used by YOLOv8-seg). ``ratio`` is the downsampling
    factor between the network input and the map (the prototype stride).
    """
    assert len(segments) < 256, "instance map is uint8: at most 255 instances"
    inst_map = np.zeros(out_hw, dtype=np.uint8)
    order = sorted(range(len(segments)), key=lambda i: -_polygon_area(segments[i]))
    mult = float(1 << shift)
    for i in order:
        # input pixel x -> map pixel-center coordinate x / ratio - 0.5
        polys = [
            np.round((p / ratio - 0.5) * mult).astype(np.int32)
            for p in segments[i] if len(p) >= 3
        ]
        if polys:
            cv2.fillPoly(inst_map, polys, color=i + 1, lineType=cv2.LINE_8, shift=shift)
    return inst_map


class TrainTransformSeg:
    """``TrainTransform`` for instance segmentation.

    Returns ``(image, padded_labels, instance_map)``:
        * image: float32 (3, H, W)
        * padded_labels: float32 (max_labels, 5) rows of [cls, cx, cy, w, h]
        * instance_map: uint8 (H / mask_ratio, W / mask_ratio); value ``i + 1`` marks
          the pixels of ``padded_labels[i]``, 0 is background.
    """

    def __init__(self, max_labels=50, flip_prob=0.5, hsv_prob=1.0, mask_ratio=1):
        self.max_labels = max_labels
        self.flip_prob = flip_prob
        self.hsv_prob = hsv_prob
        self.mask_ratio = mask_ratio

    def _empty(self, image, input_dim):
        image, _ = preproc(image, input_dim)
        labels = np.zeros((self.max_labels, 5), dtype=np.float32)
        inst_map = np.zeros(
            (input_dim[0] // self.mask_ratio, input_dim[1] // self.mask_ratio), np.uint8
        )
        return image, labels, inst_map

    def __call__(self, image, targets, segments, input_dim):
        boxes = targets[:, :4].copy()
        labels = targets[:, 4].copy()
        if len(boxes) == 0:
            return self._empty(image, input_dim)

        image_o = image.copy()
        targets_o = targets.copy()
        segments_o = [[p.copy() for p in parts] for parts in segments]

        if random.random() < self.hsv_prob:
            augment_hsv(image)
        image_t, boxes, segments = mirror_seg(image, boxes, segments, self.flip_prob)
        image_t, r_ = preproc(image_t, input_dim)
        boxes = xyxy2cxcywh(boxes) * r_
        segments = transform_segments(segments, r_)

        keep = np.minimum(boxes[:, 2], boxes[:, 3]) > 1
        boxes_t, labels_t = boxes[keep], labels[keep]
        segments_t = [s for s, k in zip(segments, keep) if k]

        if len(boxes_t) == 0:
            image_t, r_o = preproc(image_o, input_dim)
            boxes_t = xyxy2cxcywh(targets_o[:, :4].copy()) * r_o
            labels_t = targets_o[:, 4]
            segments_t = transform_segments(segments_o, r_o)

        n = min(len(boxes_t), self.max_labels)
        targets_t = np.hstack((labels_t[:n, None], boxes_t[:n]))
        padded_labels = np.zeros((self.max_labels, 5), dtype=np.float32)
        padded_labels[:n] = targets_t

        inst_map = rasterize_instance_map(
            segments_t[:n],
            (input_dim[0] // self.mask_ratio, input_dim[1] // self.mask_ratio),
            self.mask_ratio,
        )
        return image_t, padded_labels, inst_map
