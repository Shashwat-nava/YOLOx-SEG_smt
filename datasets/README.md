# Datasets

Put your converted datasets here. Each dataset uses the COCO instance-segmentation layout
that `tools/labelme2coco_seg.py` produces:

```
datasets/my_seg_dataset/
  annotations/
    instances_train.json
    instances_val.json
  train/    # images referenced by instances_train.json
  val/      # images referenced by instances_val.json
```

Every annotation needs a `segmentation` field (polygon or RLE).
See [../Dataset_preparation&Training_cmnds.md](../Dataset_preparation&Training_cmnds.md) for how to create it.

To keep datasets somewhere else, set `YOLOX_DATADIR=/path/to/datasets`.
