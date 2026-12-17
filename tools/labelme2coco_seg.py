#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""
Convert a flat folder of Labelme / X-AnyLabeling annotations (image + same-name .json)
into the COCO instance-segmentation layout used by YOLOX-Seg:

    <out>/annotations/instances_train.json
    <out>/annotations/instances_val.json
    <out>/train/  <out>/val/      (symlinks to the source images; --copy to copy instead)

Images are shuffled with a fixed seed and split randomly by --val-ratio.

    python tools/labelme2coco_seg.py --src /path/to/labelme_folder --out datasets/my_coco
"""
import argparse
import json
import os
import random
import shutil

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def make_parser():
    p = argparse.ArgumentParser("Labelme -> COCO instance segmentation")
    p.add_argument("--src", required=True, help="folder with images and Labelme .json files")
    p.add_argument("--out", required=True, help="output dataset root")
    p.add_argument("--val-ratio", type=float, default=0.15, help="fraction of images for val")
    p.add_argument("--seed", type=int, default=0, help="shuffle seed")
    p.add_argument("--classes", nargs="+", default=None,
                   help="class names in order (default: <src>/classes.txt)")
    p.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    return p


def polygon_area(pts):
    n = len(pts)
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def load_classes(args):
    if args.classes:
        return args.classes
    path = os.path.join(args.src, "classes.txt")
    if not os.path.isfile(path):
        raise SystemExit("no --classes given and {} not found".format(path))
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def collect(src):
    """(json_path, image_path) pairs for every annotated image."""
    pairs = []
    for name in sorted(os.listdir(src)):
        if not name.lower().endswith(".json"):
            continue
        jpath = os.path.join(src, name)
        with open(jpath) as f:
            d = json.load(f)
        img = os.path.join(src, os.path.basename(d.get("imagePath") or ""))
        if not os.path.isfile(img):
            stem = os.path.splitext(jpath)[0]
            img = next((stem + e for e in IMAGE_EXT if os.path.isfile(stem + e)), None)
        if img is None:
            print("WARNING: no image for {}, skipped".format(name))
            continue
        pairs.append((jpath, img))
    return pairs


def build_split(pairs, classes, out_dir, split, copy):
    img_dir = os.path.join(out_dir, split)
    os.makedirs(img_dir, exist_ok=True)
    images, anns = [], []
    ann_id = 1
    for img_id, (jpath, ipath) in enumerate(pairs, start=1):
        with open(jpath) as f:
            d = json.load(f)
        w, h = int(d["imageWidth"]), int(d["imageHeight"])
        file_name = os.path.basename(ipath)
        dst = os.path.join(img_dir, file_name)
        if os.path.lexists(dst):
            os.remove(dst)
        if copy:
            shutil.copy2(ipath, dst)
        else:
            os.symlink(os.path.abspath(ipath), dst)
        images.append({"id": img_id, "file_name": file_name, "width": w, "height": h})

        for s in d.get("shapes", []):
            label = s.get("label")
            pts = s.get("points") or []
            if s.get("shape_type", "polygon") == "rectangle" and len(pts) == 2:
                (x1, y1), (x2, y2) = pts
                pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            if label not in classes:
                print("WARNING: {}: unknown label '{}', skipped".format(file_name, label))
                continue
            if s.get("shape_type", "polygon") not in ("polygon", "rectangle") or len(pts) < 3:
                print("WARNING: {}: unusable shape ({}, {} pts), skipped".format(
                    file_name, s.get("shape_type"), len(pts)))
                continue
            pts = [[min(max(float(x), 0.0), w), min(max(float(y), 0.0), h)] for x, y in pts]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            area = polygon_area(pts)
            if area <= 0:
                print("WARNING: {}: zero-area polygon, skipped".format(file_name))
                continue
            anns.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": classes.index(label) + 1,
                "segmentation": [[c for p in pts for c in p]],
                "bbox": [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)],
                "area": area,
                "iscrowd": 0,
            })
            ann_id += 1

    coco = {
        "images": images,
        "annotations": anns,
        "categories": [{"id": i + 1, "name": c} for i, c in enumerate(classes)],
    }
    os.makedirs(os.path.join(out_dir, "annotations"), exist_ok=True)
    with open(os.path.join(out_dir, "annotations", "instances_{}.json".format(split)), "w") as f:
        json.dump(coco, f)
    return len(images), len(anns)


def main():
    args = make_parser().parse_args()
    classes = load_classes(args)
    pairs = collect(args.src)
    random.Random(args.seed).shuffle(pairs)
    n_val = max(1, int(round(len(pairs) * args.val_ratio)))
    splits = {"train": pairs[n_val:], "val": pairs[:n_val]}
    print("classes: {}".format(classes))
    for split, items in splits.items():
        shutil.rmtree(os.path.join(args.out, split), ignore_errors=True)
        n_img, n_ann = build_split(items, classes, args.out, split, args.copy)
        print("{:5s}: {} images, {} instances".format(split, n_img, n_ann))
    print("written to {}".format(os.path.abspath(args.out)))


if __name__ == "__main__":
    main()
