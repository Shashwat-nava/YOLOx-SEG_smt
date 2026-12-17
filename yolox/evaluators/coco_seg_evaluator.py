#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""COCO bbox + segm evaluation for YOLOX-Seg."""
import contextlib
import io
import itertools
import time
from collections import ChainMap, defaultdict
from loguru import logger
from tqdm import tqdm

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.cocoeval import COCOeval

import torch

from yolox.utils import (
    gather,
    is_main_process,
    postprocess_seg,
    process_masks,
    synchronize,
    time_synchronized,
    xyxy2xywh
)

from .coco_evaluator import COCOEvaluator, per_class_AP_table, per_class_AR_table


class COCOSegEvaluator(COCOEvaluator):
    """Evaluates boxes and masks; ``evaluate`` returns the **mask** AP50:95 / AP50.

    The dataloader's dataset must keep GT segmentations (use ``COCOSegDataset``).
    """

    def __init__(self, *args, max_det=100, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_det = max_det

    def evaluate(
        self, model, distributed=False, half=False, trt_file=None,
        decoder=None, test_size=None, return_outputs=False
    ):
        if trt_file is not None:
            raise NotImplementedError("TensorRT evaluation is not supported for YOLOX-Seg")
        tensor_type = torch.cuda.HalfTensor if half else torch.cuda.FloatTensor
        model = model.eval()
        if half:
            model = model.half()
        data_list = []
        output_data = defaultdict()
        progress_bar = tqdm if is_main_process() else iter

        inference_time = 0
        nms_time = 0
        n_samples = max(len(self.dataloader) - 1, 1)

        for cur_iter, (imgs, _, info_imgs, ids) in enumerate(progress_bar(self.dataloader)):
            with torch.no_grad():
                imgs = imgs.type(tensor_type)
                is_time_record = cur_iter < len(self.dataloader) - 1
                if is_time_record:
                    start = time.time()

                outputs, protos = model(imgs)
                if decoder is not None:
                    outputs = decoder(outputs, dtype=outputs.type())

                if is_time_record:
                    infer_end = time_synchronized()
                    inference_time += infer_end - start

                outputs = postprocess_seg(
                    outputs, self.num_classes, self.confthre, self.nmsthre, max_det=self.max_det
                )
                if is_time_record:
                    nms_end = time_synchronized()
                    nms_time += nms_end - infer_end

                data_list_elem, image_wise_data = self.convert_to_coco_format_seg(
                    outputs, protos, imgs.shape[-2:], info_imgs, ids
                )
            data_list.extend(data_list_elem)
            output_data.update(image_wise_data)

        statistics = torch.cuda.FloatTensor([inference_time, nms_time, n_samples])
        if distributed:
            synchronize()
            data_list = gather(data_list, dst=0)
            output_data = gather(output_data, dst=0)
            data_list = list(itertools.chain(*data_list))
            output_data = dict(ChainMap(*output_data))
            torch.distributed.reduce(statistics, dst=0)

        eval_results = self.evaluate_prediction(data_list, statistics)
        synchronize()
        if return_outputs:
            return eval_results, output_data
        return eval_results

    def convert_to_coco_format_seg(self, outputs, protos, input_hw, info_imgs, ids):
        data_list = []
        image_wise_data = defaultdict(dict)
        class_ids = self.dataloader.dataset.class_ids
        for i, (output, img_h, img_w, img_id) in enumerate(
            zip(outputs, info_imgs[0], info_imgs[1], ids)
        ):
            if output is None:
                continue
            img_h, img_w = int(img_h), int(img_w)
            scale = min(self.img_size[0] / float(img_h), self.img_size[1] / float(img_w))

            rles = []
            for _, m in process_masks(
                protos[i], output[:, 7:], output[:, :4], input_hw, scale, (img_h, img_w)
            ):
                m = np.asfortranarray(m.permute(1, 2, 0).cpu().numpy().astype(np.uint8))
                for rle in mask_utils.encode(m):
                    rle["counts"] = rle["counts"].decode("utf-8")
                    rles.append(rle)

            output = output[:, :7].float().cpu()
            bboxes = output[:, 0:4] / scale
            cls = output[:, 6]
            scores = output[:, 4] * output[:, 5]
            image_wise_data.update({
                int(img_id): {
                    "bboxes": [box.numpy().tolist() for box in bboxes],
                    "scores": [score.numpy().item() for score in scores],
                    "categories": [class_ids[int(c)] for c in cls],
                }
            })
            bboxes = xyxy2xywh(bboxes)
            for ind in range(bboxes.shape[0]):
                data_list.append({
                    "image_id": int(img_id),
                    "category_id": class_ids[int(cls[ind])],
                    "bbox": bboxes[ind].numpy().tolist(),
                    "score": scores[ind].numpy().item(),
                    "segmentation": rles[ind],
                })
        return data_list, image_wise_data

    def _run_cocoeval(self, cocoGt, dets, iou_type):
        cocoDt = cocoGt.loadRes(dets)
        cocoEval = COCOeval(cocoGt, cocoDt, iou_type)
        redirect_string = io.StringIO()
        with contextlib.redirect_stdout(redirect_string):
            cocoEval.evaluate()
            cocoEval.accumulate()
            cocoEval.summarize()
        info = "---- {} ----\n".format(iou_type) + redirect_string.getvalue()
        cat_names = [cocoGt.cats[c]["name"] for c in sorted(cocoGt.cats.keys())]
        if self.per_class_AP:
            info += "per class AP ({}):\n".format(iou_type)
            info += per_class_AP_table(cocoEval, class_names=cat_names) + "\n"
        if self.per_class_AR:
            info += "per class AR ({}):\n".format(iou_type)
            info += per_class_AR_table(cocoEval, class_names=cat_names) + "\n"
        return cocoEval.stats, info

    def evaluate_prediction(self, data_dict, statistics):
        if not is_main_process():
            return 0, 0, None

        logger.info("Evaluate in main process...")
        inference_time, nms_time, n_samples = [x.item() for x in statistics]
        a_infer_time = 1000 * inference_time / (n_samples * self.dataloader.batch_size)
        a_nms_time = 1000 * nms_time / (n_samples * self.dataloader.batch_size)
        info = ", ".join(
            "Average {} time: {:.2f} ms".format(k, v)
            for k, v in zip(
                ["forward", "NMS", "inference"],
                [a_infer_time, a_nms_time, a_infer_time + a_nms_time],
            )
        ) + "\n"

        if len(data_dict) == 0:
            return 0, 0, info

        cocoGt = self.dataloader.dataset.coco
        # separate copies: loadRes mutates the dicts, and for "segm" the area must come
        # from the mask rather than from the box
        box_dets = [{k: v for k, v in d.items() if k != "segmentation"} for d in data_dict]
        seg_dets = [{k: v for k, v in d.items() if k != "bbox"} for d in data_dict]
        box_stats, box_info = self._run_cocoeval(cocoGt, box_dets, "bbox")
        seg_stats, seg_info = self._run_cocoeval(cocoGt, seg_dets, "segm")
        info += box_info + seg_info
        info += "SUMMARY  box AP50:95 {:.4f} AP50 {:.4f} | mask AP50:95 {:.4f} AP50 {:.4f}\n".format(
            box_stats[0], box_stats[1], seg_stats[0], seg_stats[1]
        )
        return seg_stats[0], seg_stats[1], info
