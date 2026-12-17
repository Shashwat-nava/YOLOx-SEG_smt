#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
COCO-format instance segmentation dataset for YOLOX-Seg.

Every instance carries, next to its box, a list of polygons ("parts") in
pixel coordinates of the (pre-resized) image. Polygons are what flows through
the augmentation pipeline; they are rasterized into a mask only at the very
end (see ``TrainTransformSeg``).
"""
import copy

import cv2
import numpy as np
from pycocotools import mask as mask_utils

from .coco import COCODataset


def resample_polygon(poly, max_step=4.0):
    """Insert points so that no edge of the closed polygon is longer than ``max_step`` px.

    Dense polygons keep boxes tight after rotation and clipping in the augmentations.
    """
    if len(poly) < 3:
        return poly
    closed = np.concatenate([poly, poly[:1]], 0)
    seg_len = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    out = []
    for i, length in enumerate(seg_len):
        n = max(int(np.ceil(length / max_step)), 1)
        t = np.arange(n, dtype=np.float32)[:, None] / n
        out.append(closed[i] * (1 - t) + closed[i + 1] * t)
    return np.concatenate(out, 0).astype(np.float32)


def segmentation_to_polygons(segm, height, width):
    """Convert a COCO ``segmentation`` field (polygon list or RLE) to a list of (k, 2) arrays."""
    if isinstance(segm, list):
        polys = [np.asarray(p, dtype=np.float32).reshape(-1, 2) for p in segm if len(p) >= 6]
        return polys
    if isinstance(segm, dict):  # RLE (compressed or uncompressed)
        if isinstance(segm.get("counts"), list):
            segm = mask_utils.frPyObjects(segm, height, width)
        m = mask_utils.decode(segm).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        return [c.reshape(-1, 2).astype(np.float32) for c in contours if len(c) >= 3]
    return []


class COCOSegDataset(COCODataset):
    """COCO dataset that keeps instance polygons.

    ``self.annotations[i]`` is ``(boxes_cls, img_info, resized_info, file_name, segments)``
    where ``segments[j]`` is a list of float32 (k, 2) polygons for instance ``j``, scaled
    like the boxes to the pre-resized image. Instances without a usable segmentation fall
    back to their box rectangle so detection-only labels still train.
    """

    keep_segmentation = True

    def load_anno_from_ids(self, id_):
        im_ann = self.coco.loadImgs(id_)[0]
        width = im_ann["width"]
        height = im_ann["height"]
        anno_ids = self.coco.getAnnIds(imgIds=[int(id_)], iscrowd=False)
        annotations = self.coco.loadAnns(anno_ids)
        objs = []
        for obj in annotations:
            x1 = np.max((0, obj["bbox"][0]))
            y1 = np.max((0, obj["bbox"][1]))
            x2 = np.min((width, x1 + np.max((0, obj["bbox"][2]))))
            y2 = np.min((height, y1 + np.max((0, obj["bbox"][3]))))
            if obj["area"] > 0 and x2 >= x1 and y2 >= y1:
                obj["clean_bbox"] = [x1, y1, x2, y2]
                objs.append(obj)

        r = min(self.img_size[0] / height, self.img_size[1] / width)
        res = np.zeros((len(objs), 5))
        segments = []
        for ix, obj in enumerate(objs):
            res[ix, 0:4] = obj["clean_bbox"]
            res[ix, 4] = self.class_ids.index(obj["category_id"])
            polys = segmentation_to_polygons(obj.get("segmentation", []), height, width)
            if not polys:
                bx1, by1, bx2, by2 = obj["clean_bbox"]
                polys = [np.array([[bx1, by1], [bx2, by1], [bx2, by2], [bx1, by2]], np.float32)]
            segments.append([resample_polygon(p * r) for p in polys])
        res[:, :4] *= r

        img_info = (height, width)
        resized_info = (int(height * r), int(width * r))
        file_name = (
            im_ann["file_name"] if "file_name" in im_ann else "{:012}".format(id_) + ".jpg"
        )
        # the instance annotations are no longer needed in memory once converted
        for obj in annotations:
            obj.pop("clean_bbox", None)
        return (res, img_info, resized_info, file_name, segments)

    def pull_item(self, index):
        id_ = self.ids[index]
        label, origin_image_size = self.annotations[index][:2]
        img = self.read_img(index)
        return img, copy.deepcopy(label), origin_image_size, np.array([id_])

    def pull_item_seg(self, index):
        """Like ``pull_item`` but also returns the instance polygons."""
        img, label, origin_image_size, img_id = self.pull_item(index)
        segments = [[p.copy() for p in parts] for parts in self.annotations[index][4]]
        return img, label, origin_image_size, img_id, segments
