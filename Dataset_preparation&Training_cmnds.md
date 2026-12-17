# YOLOX-Seg: Dataset Preparation & Training Commands

This guide takes you from a folder of raw images to a trained instance-segmentation model.
Follow the steps in order. Run every command from the **repo root** (the folder that holds this file).

```
1. Set up the environment     (one time)
2. Download pretrained weights (one time)
3. Label your images
4. Convert labels to COCO format
5. Create an experiment file
6. Train
7. Check results / evaluate
8. Run the model on new images
```

---

## 1. Set up the environment (one time)

You need a Linux machine with an NVIDIA GPU and [conda](https://docs.conda.io/en/latest/miniconda.html) installed.

```bash
# get the code
git clone git@github.com:Shashwat-nava/YOLOx-SEG_smt.git
cd YOLOx-SEG_smt

# create and activate a Python environment
conda create -n YOLOx python=3.10 -y
conda activate YOLOx

# install PyTorch (choose the command for your CUDA version at https://pytorch.org/get-started/locally/)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# install the remaining requirements
pip install -r requirements.txt
```

Check that the GPU is visible:

```bash
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

> **Important: `PYTHONPATH=$PWD`.** Every command below starts with `PYTHONPATH=$PWD`.
> It makes Python use the `yolox` code in *this* folder (which has the segmentation code), not some
> other copy of `yolox` that may be installed in the environment. Don't leave it out.

---

## 2. Download the pretrained weights (one time)

Training starts from COCO-pretrained S-size weights (backbone initialization), which gives much better results
than training from zero.

```bash
mkdir -p pretrained
wget -P pretrained https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
```

You should now have `pretrained/yolox_s.pth` (about 70 MB).

---

## 3. Label your images

Use [X-AnyLabeling](https://github.com/CVHub520/X-AnyLabeling) or [Labelme](https://github.com/wkentaro/labelme)
(both save the same JSON format).

1. Put all your images in **one flat folder** (no sub-folders), e.g. `~/my_raw_data/`.
2. Open the folder in the labeling tool.
3. For every object, draw a **polygon** around it (not a rectangle) and give it a class name.
4. Save. Each image gets a `.json` file with the **same name** next to it.
5. Create a file `classes.txt` in the same folder, with one class name per line, **spelled exactly
   as in your labels**:

   ```
   egg_stack
   ```

   If you have several classes, list them all, one per line. The order sets the class IDs.

When you're done, the folder should look like this:

```
my_raw_data/
├── classes.txt
├── img_0001.jpg
├── img_0001.json
├── img_0002.jpg
├── img_0002.json
└── ...
```

Tips:
- Label **every** visible object of your classes in each image. An unlabeled object teaches the model
  that it is background.
- About 150–200 labeled images is enough to get a useful model for one simple class. More variety
  (lighting, angles, backgrounds) helps more than more near-identical frames.

---

## 4. Convert the labels to COCO format

The training code reads COCO format. The converter script does the conversion and also splits the
images into a training set and a validation set (85% / 15% by default).

```bash
PYTHONPATH=$PWD python tools/labelme2coco_seg.py \
    --src ~/my_raw_data \
    --out datasets/my_seg_dataset
```

Options:

| Option | Default | Meaning |
|---|---|---|
| `--src` | required | your labeled folder from step 3 |
| `--out` | required | where to write the COCO dataset |
| `--val-ratio` | `0.15` | fraction of images used for validation |
| `--seed` | `0` | random seed for the train/val split (same seed = same split) |
| `--classes` | read `classes.txt` | give class names directly instead, e.g. `--classes cat dog` |
| `--copy` | off | copy the images; by default it makes symlinks to save disk space |

> By default the dataset **links** to your original images. If you move or delete `~/my_raw_data`,
> the dataset breaks. Add `--copy` if you want a standalone copy.

The script prints how many images and objects went into each split. Read any `WARNING` lines: they
tell you about images without labels or labels with an unknown class name.

Result:

```
datasets/my_seg_dataset/
├── annotations/
│   ├── instances_train.json
│   └── instances_val.json
├── train/      <- training images
└── val/        <- validation images
```

---

## 5. Create an experiment file

The experiment ("exp") file tells the trainer which dataset, model size and settings to use.
Copy the template and edit it:

```bash
cp exps/example/custom_seg/yolox_s_seg.py exps/example/custom_seg/my_model.py
```

Open `exps/example/custom_seg/my_model.py` and change these lines:

```python
self.data_dir = "datasets/my_seg_dataset"   # the --out folder from step 4
self.num_classes = 1                        # number of lines in classes.txt

self.max_epoch = 150        # total training epochs
self.no_aug_epochs = 20     # last N epochs run without heavy augmentation (fine-tuning phase)
self.warmup_epochs = 5
self.eval_interval = 5      # evaluate on the val set every N epochs

self.input_size = (640, 640)   # training image size (must be a multiple of 32)
self.test_size = (640, 640)    # evaluation / inference image size
```

How many epochs? For a small dataset (a few hundred images) use 100–150 epochs. For a large one
(thousands of images) 50–100 is usually enough.

A ready-made example for the egg-stack dataset is in
[exps/example/custom_seg/yolox_s_seg_eggstack.py](exps/example/custom_seg/yolox_s_seg_eggstack.py).

The name of the exp file (here `my_model`) becomes the name of the output folder.

---

## 6. Train

```bash
conda activate YOLOx

PYTHONPATH=$PWD python tools/train.py \
    -f exps/example/custom_seg/my_model.py \
    -d 1 -b 8 --fp16 -o \
    -c pretrained/yolox_s.pth
```

What the flags mean:

| Flag | Meaning |
|---|---|
| `-f` | your experiment file |
| `-d 1` | number of GPUs |
| `-b 8` | batch size (images per step, across all GPUs) |
| `--fp16` | mixed precision: faster and uses less GPU memory |
| `-o` | reserve GPU memory up front (faster) |
| `-c` | starting weights (the pretrained file from step 2) |

**Out of GPU memory?** (`CUDA out of memory` error): lower the batch size to `-b 4` or `-b 2`.

### Watch training progress

In a second terminal:

```bash
conda activate YOLOx
tensorboard --logdir YOLOX_outputs/my_model
```

Then open http://localhost:6006 in a browser. Losses should go down steadily. Every `eval_interval`
epochs, the log also prints a line with both **box AP** and **mask AP**; higher is better.

### Resume an interrupted run

```bash
PYTHONPATH=$PWD python tools/train.py \
    -f exps/example/custom_seg/my_model.py \
    -d 1 -b 8 --fp16 -o \
    --resume -c YOLOX_outputs/my_model/latest_ckpt.pth
```

### What training produces

```
YOLOX_outputs/my_model/
├── best_ckpt.pth        <- best model (highest mask AP on the val set). Use this one.
├── latest_ckpt.pth      <- last saved epoch (for --resume)
├── epoch_N_ckpt.pth     <- snapshots saved at each evaluation
├── train_log.txt        <- full text log
└── tensorboard/         <- tensorboard logs
```

---

## 7. Evaluate a trained model

Computes COCO box and mask AP on the validation set:

```bash
PYTHONPATH=$PWD python tools/eval.py \
    -f exps/example/custom_seg/my_model.py \
    -c YOLOX_outputs/my_model/best_ckpt.pth \
    -b 8 -d 1 --conf 0.001 --fp16 --fuse
```

How to read the result: **mask AP50** is the fraction of objects whose predicted mask overlaps the
true mask by at least 50%. **mask AP** (AP50:95) is stricter: it averages over overlaps from 50% to 95%.

---

## 8. Run the model on new images

```bash
PYTHONPATH=$PWD python tools/demo_seg.py \
    -f exps/example/custom_seg/my_model.py \
    -c YOLOX_outputs/my_model/best_ckpt.pth \
    --path /path/to/images_or_single_image.jpg \
    --conf 0.3 --save_result
```

Images with the masks drawn on them are saved to `YOLOX_outputs/my_model/vis_seg/`
(change this with `--save_dir`).

| Flag | Default | Meaning |
|---|---|---|
| `--path` | required | an image file or a folder of images |
| `--conf` | `0.3` | minimum confidence to show a detection; raise it if you see false detections, lower it if objects are missed |
| `--nms` | `0.45` | overlap threshold for removing duplicate detections |
| `--tsize` | exp `test_size` | inference image size, e.g. `--tsize 640` |
| `--device` | `gpu` | `cpu` or `gpu` |
| `--fp16` | off | half precision (GPU only, faster) |
| `--save_dir` | `<output>/vis_seg` | where to save the drawn images |

---

## Quick reference: the whole pipeline

```bash
conda activate YOLOx
cd YOLOx-SEG_smt

# convert labels
PYTHONPATH=$PWD python tools/labelme2coco_seg.py --src ~/my_raw_data --out datasets/my_seg_dataset

# make an exp file, then edit data_dir and num_classes in it
cp exps/example/custom_seg/yolox_s_seg.py exps/example/custom_seg/my_model.py

# train
PYTHONPATH=$PWD python tools/train.py -f exps/example/custom_seg/my_model.py -d 1 -b 8 --fp16 -o -c pretrained/yolox_s.pth

# evaluate
PYTHONPATH=$PWD python tools/eval.py -f exps/example/custom_seg/my_model.py -c YOLOX_outputs/my_model/best_ckpt.pth -b 8 -d 1 --conf 0.001 --fp16 --fuse

# predict
PYTHONPATH=$PWD python tools/demo_seg.py -f exps/example/custom_seg/my_model.py -c YOLOX_outputs/my_model/best_ckpt.pth --path /path/to/images --save_result
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: yolox...` or `cannot import name 'SegExp'` | You forgot `PYTHONPATH=$PWD`, or you're not in the repo root. |
| `CUDA out of memory` | Use a smaller batch: `-b 4` or `-b 2`. |
| `no --classes given and .../classes.txt not found` | Create `classes.txt` in your labeled folder (step 3). |
| `WARNING: no image for xxx.json` | That JSON has no image with the same name next to it. Check the file names. |
| Converter warns about an unknown label | A label name in the JSON doesn't match `classes.txt` (check spelling and capitals). |
| `FileNotFoundError` for images during training | The dataset links to the original images, which were moved or deleted. Re-run step 4, with `--copy` if you plan to move them. |
| mask AP stays at 0 | Check that `num_classes` in the exp file matches `classes.txt`, and that you drew polygons, not rectangles. |
| Masks look good but some objects are missed | Lower `--conf` in the demo, label more examples of the missed cases, or train longer. |
