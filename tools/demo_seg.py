#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
YOLOX-Seg inference on images.

    PYTHONPATH=$PWD python tools/demo_seg.py -f exps/example/custom_seg/yolox_s_seg.py \
        -c YOLOX_outputs/yolox_s_seg/best_ckpt.pth --path /path/to/images --conf 0.3 --save_result
"""
import argparse
import os
import time
from loguru import logger

import cv2
import numpy as np

import torch

from yolox.data.data_augment import ValTransform
from yolox.exp import get_exp
from yolox.utils import fuse_model, get_model_info, postprocess_seg, process_masks, vis_seg

IMAGE_EXT = [".jpg", ".jpeg", ".webp", ".bmp", ".png"]


def make_parser():
    parser = argparse.ArgumentParser("YOLOX-Seg demo")
    parser.add_argument("-f", "--exp_file", required=True, type=str, help="experiment file")
    parser.add_argument("-c", "--ckpt", required=True, type=str, help="checkpoint")
    parser.add_argument("--path", required=True, help="image file or directory")
    parser.add_argument("--save_result", action="store_true", help="save visualizations")
    parser.add_argument("--save_dir", default=None, help="default: <output_dir>/<exp_name>/vis_seg")
    parser.add_argument("--device", default="gpu", type=str, help="cpu or gpu")
    parser.add_argument("--conf", default=0.3, type=float, help="score threshold")
    parser.add_argument("--nms", default=0.45, type=float, help="NMS IoU threshold")
    parser.add_argument("--tsize", default=None, type=int, help="test image size")
    parser.add_argument("--fp16", action="store_true", help="half precision (gpu only)")
    parser.add_argument("--fuse", action="store_true", help="fuse conv and bn")
    return parser


def get_image_list(path):
    if os.path.isfile(path):
        return [path]
    files = []
    for root, _, names in os.walk(path):
        files += [os.path.join(root, n) for n in names if os.path.splitext(n)[1].lower() in IMAGE_EXT]
    return sorted(files)


class SegPredictor:
    def __init__(self, model, exp, class_names=None, device="gpu", fp16=False):
        self.model = model
        self.num_classes = exp.num_classes
        self.confthre = exp.test_conf
        self.nmsthre = exp.nmsthre
        self.test_size = exp.test_size
        self.class_names = class_names
        self.device = device
        self.fp16 = fp16
        self.preproc = ValTransform(legacy=False)

    @torch.no_grad()
    def inference(self, img):
        """Returns (boxes xyxy [n,4], scores [n], cls [n], masks bool [n,h,w]) for one BGR image."""
        h, w = img.shape[:2]
        ratio = min(self.test_size[0] / h, self.test_size[1] / w)
        x, _ = self.preproc(img, None, self.test_size)
        x = torch.from_numpy(x).unsqueeze(0).float()
        if self.device == "gpu":
            x = x.cuda()
            if self.fp16:
                x = x.half()
        outputs, protos = self.model(x)
        det = postprocess_seg(outputs, self.num_classes, self.confthre, self.nmsthre)[0]
        if det is None:
            return np.zeros((0, 4)), np.zeros(0), np.zeros(0), np.zeros((0, h, w), bool)
        masks = np.zeros((det.shape[0], h, w), dtype=bool)
        for s, m in process_masks(protos[0], det[:, 7:], det[:, :4], x.shape[-2:], ratio, (h, w)):
            masks[s: s + m.shape[0]] = m.cpu().numpy()
        det = det[:, :7].float().cpu().numpy()
        return det[:, :4] / ratio, det[:, 4] * det[:, 5], det[:, 6], masks


def main(exp, args):
    if args.conf is not None:
        exp.test_conf = args.conf
    if args.nms is not None:
        exp.nmsthre = args.nms
    if args.tsize is not None:
        exp.test_size = (args.tsize, args.tsize)

    model = exp.get_model()
    logger.info("Model Summary: {}".format(get_model_info(model, exp.test_size)))
    if args.device == "gpu":
        model.cuda()
        if args.fp16:
            model.half()
    model.eval()
    ckpt = torch.load(args.ckpt, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    logger.info("loaded checkpoint {}".format(args.ckpt))
    if args.fuse:
        model = fuse_model(model)

    class_names = None
    try:
        from pycocotools.coco import COCO  # noqa: F401
        ds = exp.get_eval_dataset()
        class_names = list(ds._classes)
    except Exception:  # dataset not available: fall back to ids
        logger.warning("could not read class names from the val annotations")

    predictor = SegPredictor(model, exp, class_names, args.device, args.fp16)
    save_dir = args.save_dir or os.path.join(exp.output_dir, exp.exp_name, "vis_seg")
    if args.save_result:
        os.makedirs(save_dir, exist_ok=True)

    for path in get_image_list(args.path):
        img = cv2.imread(path)
        if img is None:
            logger.warning("cannot read {}".format(path))
            continue
        t0 = time.time()
        boxes, scores, cls, masks = predictor.inference(img)
        logger.info("{}: {} instances in {:.1f} ms".format(
            os.path.basename(path), int((scores >= exp.test_conf).sum()), (time.time() - t0) * 1000))
        if args.save_result:
            vis = vis_seg(img, boxes, scores, cls, masks, exp.test_conf, class_names)
            cv2.imwrite(os.path.join(save_dir, os.path.basename(path)), vis)
    if args.save_result:
        logger.info("results saved to {}".format(save_dir))


if __name__ == "__main__":
    args = make_parser().parse_args()
    main(get_exp(args.exp_file, None), args)
