# YOLOx-SEG_smt

**Real-time instance segmentation.** For each object in an image, the model outputs its class, a
bounding box and a pixel-accurate mask.

- Anchor-free, single-stage segmentation with prototype masks (32 prototypes + per-object mask coefficients)
- Trains on your own data: label polygons in Labelme / X-AnyLabeling, convert with one command, train
- Box and mask AP reported during training (COCO metrics); the best checkpoint is selected by **mask AP**
- Mosaic / MixUp augmentation applied to masks as well as boxes
- Mixed-precision (FP16) training and inference

---

## Results

| Model | Dataset | Input | box AP50:95 | mask AP50:95 | mask AP50 |
|---|---|---|---|---|---|
| YOLOx-SEG-S | egg_stack (1 class, 154 train / 27 val images) | 640×640 | 97.2 | **82.9** | 99.7 |

Config: [exps/example/custom_seg/yolox_s_seg_eggstack.py](exps/example/custom_seg/yolox_s_seg_eggstack.py), 150 epochs, batch 8, single GPU.

---

## Quick start

**Full step-by-step guide (labeling → training → inference): [Dataset_preparation&Training_cmnds.md](Dataset_preparation&Training_cmnds.md)**

### Install

```bash
git clone git@github.com:Shashwat-nava/YOLOx-SEG_smt.git
cd YOLOx-SEG_smt
conda create -n YOLOx python=3.10 -y
conda activate YOLOx
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### Prepare data

Label images with polygons in Labelme or X-AnyLabeling, add a `classes.txt`, then:

```bash
PYTHONPATH=$PWD python tools/labelme2coco_seg.py --src /path/to/labeled_images --out datasets/my_seg_dataset
```

### Train

```bash
cp exps/example/custom_seg/yolox_s_seg.py exps/example/custom_seg/my_model.py
# edit data_dir and num_classes in my_model.py

PYTHONPATH=$PWD python tools/train.py -f exps/example/custom_seg/my_model.py \
    -d 1 -b 8 --fp16 -o -c pretrained/yolox_s.pth
```

### Evaluate

```bash
PYTHONPATH=$PWD python tools/eval.py -f exps/example/custom_seg/my_model.py \
    -c YOLOX_outputs/my_model/best_ckpt.pth -b 8 -d 1 --conf 0.001 --fp16 --fuse
```

### Predict

```bash
PYTHONPATH=$PWD python tools/demo_seg.py -f exps/example/custom_seg/my_model.py \
    -c YOLOX_outputs/my_model/best_ckpt.pth --path /path/to/images --conf 0.3 --save_result
```

---

## Repository layout

```
exps/
  default/yolox_s_seg.py              # S-size config for a COCO-style dataset
  example/custom_seg/                 # configs for custom datasets (template + egg_stack)
tools/
  labelme2coco_seg.py                 # Labelme / X-AnyLabeling JSON -> COCO instance segmentation
  train.py  eval.py  demo_seg.py      # train, evaluate, predict
yolox/
  models/yolox_seg.py                 # segmentation model
  models/yolo_head_seg.py             # head: class, box, objectness, mask coefficients + prototypes
  data/datasets/coco_seg.py           # COCO polygon/RLE dataset
  data/datasets/mosaic_seg.py         # mosaic / mixup with masks
  data/seg_augment.py                 # mask-aware augmentations
  core/seg_trainer.py                 # training loop
  evaluators/coco_seg_evaluator.py    # box + mask COCO evaluation
  exp/yolox_seg_base.py               # SegExp: base config for all segmentation experiments
```

---

## License

Apache License 2.0, see [LICENSE](LICENSE). Built on the open-source YOLOX code base by Megvii.
