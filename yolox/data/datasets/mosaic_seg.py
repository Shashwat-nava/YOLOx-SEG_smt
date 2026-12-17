#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Mosaic / MixUp wrapper for instance segmentation (polygons travel with the boxes)."""
import random

import cv2
import numpy as np

from ..seg_augment import clip_segments, random_affine_seg, segments_to_boxes, transform_segments
from .datasets_wrapper import Dataset
from .mosaicdetection import MosaicDetection, get_mosaic_coordinate


class MosaicSegDataset(MosaicDetection):
    """Same augmentation recipe as :class:`MosaicDetection`, plus instance masks.

    The wrapped dataset must provide ``pull_item_seg`` (see ``COCOSegDataset``) and
    ``preproc`` must be a ``TrainTransformSeg``. Items are
    ``(img, padded_labels, instance_map, img_info, img_id)``.
    """

    @Dataset.mosaic_getitem
    def __getitem__(self, idx):
        if self.enable_mosaic and random.random() < self.mosaic_prob:
            mosaic_labels, mosaic_segments = [], []
            input_dim = self._dataset.input_dim
            input_h, input_w = input_dim[0], input_dim[1]

            yc = int(random.uniform(0.5 * input_h, 1.5 * input_h))
            xc = int(random.uniform(0.5 * input_w, 1.5 * input_w))
            indices = [idx] + [random.randint(0, len(self._dataset) - 1) for _ in range(3)]

            for i_mosaic, index in enumerate(indices):
                img, _labels, _, img_id, segments = self._dataset.pull_item_seg(index)
                h0, w0 = img.shape[:2]
                scale = min(1.0 * input_h / h0, 1.0 * input_w / w0)
                img = cv2.resize(
                    img, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_LINEAR
                )
                (h, w, c) = img.shape[:3]
                if i_mosaic == 0:
                    mosaic_img = np.full((input_h * 2, input_w * 2, c), 114, dtype=np.uint8)

                (l_x1, l_y1, l_x2, l_y2), (s_x1, s_y1, s_x2, s_y2) = get_mosaic_coordinate(
                    mosaic_img, i_mosaic, xc, yc, w, h, input_h, input_w
                )
                mosaic_img[l_y1:l_y2, l_x1:l_x2] = img[s_y1:s_y2, s_x1:s_x2]
                padw, padh = l_x1 - s_x1, l_y1 - s_y1

                labels = _labels.copy()
                if _labels.size > 0:
                    labels[:, [0, 2]] = scale * _labels[:, [0, 2]] + padw
                    labels[:, [1, 3]] = scale * _labels[:, [1, 3]] + padh
                mosaic_labels.append(labels)
                mosaic_segments.extend(transform_segments(segments, scale, padw, padh))

            mosaic_labels = np.concatenate(mosaic_labels, 0)
            # parts of a tile cropped by the canvas lie outside it: clamp them onto the border
            clip_segments(mosaic_segments, 2 * input_w, 2 * input_h)
            if len(mosaic_labels):
                mosaic_labels[:, :4] = segments_to_boxes(mosaic_segments)

            mosaic_img, mosaic_labels, mosaic_segments = random_affine_seg(
                mosaic_img,
                mosaic_labels,
                mosaic_segments,
                target_size=(input_w, input_h),
                degrees=self.degrees,
                translate=self.translate,
                scales=self.scale,
                shear=self.shear,
            )

            if (
                self.enable_mixup
                and not len(mosaic_labels) == 0
                and random.random() < self.mixup_prob
            ):
                mosaic_img, mosaic_labels, mosaic_segments = self.mixup(
                    mosaic_img, mosaic_labels, mosaic_segments, self.input_dim
                )
            mix_img, padded_labels, inst_map = self.preproc(
                mosaic_img, mosaic_labels, mosaic_segments, self.input_dim
            )
            img_info = (mix_img.shape[1], mix_img.shape[0])
            return mix_img, padded_labels, inst_map, img_info, img_id

        else:
            self._dataset._input_dim = self.input_dim
            img, label, img_info, img_id, segments = self._dataset.pull_item_seg(idx)
            img, label, inst_map = self.preproc(img, label, segments, self.input_dim)
            return img, label, inst_map, img_info, img_id

    def mixup(self, origin_img, origin_labels, origin_segments, input_dim):
        jit_factor = random.uniform(*self.mixup_scale)
        FLIP = random.uniform(0, 1) > 0.5
        cp_labels = []
        while len(cp_labels) == 0:
            cp_index = random.randint(0, self.__len__() - 1)
            cp_labels = self._dataset.load_anno(cp_index)
        img, cp_labels, _, _, cp_segments = self._dataset.pull_item_seg(cp_index)

        if len(img.shape) == 3:
            cp_img = np.ones((input_dim[0], input_dim[1], 3), dtype=np.uint8) * 114
        else:
            cp_img = np.ones(input_dim, dtype=np.uint8) * 114

        cp_scale_ratio = min(input_dim[0] / img.shape[0], input_dim[1] / img.shape[1])
        resized_img = cv2.resize(
            img,
            (int(img.shape[1] * cp_scale_ratio), int(img.shape[0] * cp_scale_ratio)),
            interpolation=cv2.INTER_LINEAR,
        )
        cp_img[
            : int(img.shape[0] * cp_scale_ratio), : int(img.shape[1] * cp_scale_ratio)
        ] = resized_img
        cp_img = cv2.resize(
            cp_img,
            (int(cp_img.shape[1] * jit_factor), int(cp_img.shape[0] * jit_factor)),
        )
        cp_scale_ratio *= jit_factor

        if FLIP:
            cp_img = cp_img[:, ::-1, :]

        origin_h, origin_w = cp_img.shape[:2]
        target_h, target_w = origin_img.shape[:2]
        padded_img = np.zeros(
            (max(origin_h, target_h), max(origin_w, target_w), 3), dtype=np.uint8
        )
        padded_img[:origin_h, :origin_w] = cp_img

        x_offset, y_offset = 0, 0
        if padded_img.shape[0] > target_h:
            y_offset = random.randint(0, padded_img.shape[0] - target_h - 1)
        if padded_img.shape[1] > target_w:
            x_offset = random.randint(0, padded_img.shape[1] - target_w - 1)
        padded_cropped_img = padded_img[
            y_offset: y_offset + target_h, x_offset: x_offset + target_w
        ]

        # polygons: scale -> (clip to the jittered copy) -> flip -> crop offset -> clip
        cp_segments = transform_segments(cp_segments, cp_scale_ratio)
        clip_segments(cp_segments, origin_w, origin_h)
        if FLIP:
            for parts in cp_segments:
                for p in parts:
                    p[:, 0] = origin_w - p[:, 0]
        cp_segments = transform_segments(cp_segments, 1.0, -x_offset, -y_offset)
        clip_segments(cp_segments, target_w, target_h)

        labels = np.hstack((segments_to_boxes(cp_segments), cp_labels[:, 4:5].copy()))
        origin_labels = np.vstack((origin_labels, labels))
        origin_segments = list(origin_segments) + cp_segments
        origin_img = origin_img.astype(np.float32)
        origin_img = 0.5 * origin_img + 0.5 * padded_cropped_img.astype(np.float32)

        return origin_img.astype(np.uint8), origin_labels, origin_segments
