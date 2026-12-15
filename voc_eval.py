"""CPU evaluation of SSD300 priors and predictions. No data is downloaded."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np
import torch
from utils.config import config, voc_classes
from utils.ssd_model import DBox


def read_voc(root, split):
    archive = ZipFile(root) if root.is_file() else None
    def read(name):
        return archive.read(name) if archive else (root / name).read_bytes()
    try:
        ids = read(f"ImageSets/Main/{split}.txt").decode().split()
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Empty split or duplicate IDs")
        rows = []
        for key in ids:
            xml = ET.fromstring(read(f"Annotations/{key}.xml"))
            w, h = (int(xml.findtext("size/" + k)) for k in ("width", "height"))
            for obj in xml.findall("object"):
                cls = obj.findtext("name").strip().lower()
                box = np.array([int(obj.findtext("bndbox/" + k)) - 1
                                for k in ("xmin", "ymin", "xmax", "ymax")]) / [w, h, w, h]
                if cls not in voc_classes or not np.isfinite(box).all() or (box[2:] < box[:2]).any():
                    raise ValueError(f"Invalid annotation in {key}")
                rows.append((key, cls, int(obj.findtext("difficult", "0")), box))
        return ids, rows
    finally:
        if archive:
            archive.close()


def sizes(boxes):
    area = (boxes[:, 2:] - boxes[:, :2]).prod(axis=1) * 300**2
    return np.where(area < 32**2, "small", np.where(area < 96**2, "medium", "large"))


def best_overlap(boxes, scale, square_only=False):
    priors = DBox(config(scale, square_only)).make_dbox_list()
    lo = priors[:, :2] - priors[:, 2:] / 2
    hi = priors[:, :2] + priors[:, 2:] / 2
    area = priors[:, 2:].prod(1)
    scores = []
    for block in torch.as_tensor(boxes, dtype=torch.float32).split(128):
        a, b = block[:, None, :2], block[:, None, 2:]
        overlap = (torch.minimum(b, hi) - torch.maximum(a, lo)).clamp_min_(0)
        inter = overlap[:, :, 0] * overlap[:, :, 1]
        scores.append((inter / ((b - a).prod(2) + area - inter)).amax(1))
    return torch.cat(scores).numpy()


def coverage(rows, scales, out, square_only=False):
    valid = [r for r in rows if not r[2]]
    boxes = np.stack([r[3] for r in valid])
    labels = np.array([r[1] for r in valid])
    groups = sizes(boxes)
    wh = 300 * (boxes[:, 2:] - boxes[:, :2])
    per_scale = {}
    with (out / "coverage.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scale", "group", "count", "mean_best_iou", "coverage50", "coverage75"])
        for scale in scales:
            best = best_overlap(boxes, scale, square_only)
            per_scale[scale] = best
            for group in ["all", "small", "medium", "large", *voc_classes]:
                x = best if group == "all" else best[(groups == group) | (labels == group)]
                if len(x):
                    writer.writerow([scale, group, len(x), x.mean(), (x >= .5).mean(), (x >= .75).mean()])
    with (out / "boxes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "class", "group", "width300", "height300", "aspect", *scales])
        for i, row in enumerate(valid):
            w, h = wh[i]
            writer.writerow([row[0], row[1], groups[i], w, h, w/h if h else "", *[x[i] for x in per_scale.values()]])
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    ax[0].hist(np.sqrt(wh.prod(1)), bins=45, color="#19647e")
    ax[0].set(xlabel="Square root of area (px)", ylabel="Objects")
    ax[1].hist(np.log2(np.maximum(wh[:, 0], .01) / np.maximum(wh[:, 1], .01)), bins=50, color="#207c74")
    ax[1].set(xlabel="log₂ (width / height)")
    for k in ["small", "medium", "large", "all"]:
        take = groups == k if k != "all" else np.ones(len(groups), bool)
        if take.any():
            ax[2].plot(scales, [100 * (x[take] >= .5).mean() for x in per_scale.values()], "o-", label=k)
    ax[2].set(xlabel="First SSD scale (px)", ylabel="Prior coverage @ 0.50 (%)", ylim=(0, 102))
    ax[2].legend()
    fig.savefig(out / "geometry.png", dpi=150)
    plt.close(fig)


def evaluate(ids, rows, predictions):
    """All-points interpolated AP. Difficult matches do not count towards FP/TP."""
    keys = set(ids)
    truth = defaultdict(list)
    det = defaultdict(list)
    for key, cls, difficult, box in rows:
        truth[cls, key].append((box, difficult))
    for key, cls, score, *box in predictions:
        if (key not in keys or cls not in voc_classes or len(box) != 4 or
                not np.isfinite([score, *box]).all() or not 0 <= score <= 1 or
                min(box) < 0 or max(box) > 1 or box[0] > box[2] or box[1] > box[3]):
            raise ValueError(f"Invalid prediction for {key}")
        det[cls].append((score, key, np.asarray(box)))
    result = {}
    for cls in voc_classes:
        gt = {k: truth[cls, k] for k in ids if (cls, k) in truth}
        positives = [b for items in gt.values() for b, d in items if not d]
        if not positives:
            continue
        used = set()
        hits = []
        small_tp = 0
        for _, key, box in sorted(det[cls], key=lambda r: -r[0]):
            if key in gt:
                boxes = np.stack([x[0] for x in gt[key]])
                inter = (np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2])).clip(0).prod(1)
                union = (boxes[:, 2:] - boxes[:, :2]).prod(1) + (box[2:] - box[:2]).prod() - inter
                iou = inter / union.clip(1e-12)
                j = iou.argmax()
                if iou[j] >= .5:
                    if gt[key][j][1]:
                        continue
                    if (key, j) not in used:
                        used.add((key, j))
                        hits.append(1)
                        small_tp += int(sizes(boxes[j:j+1])[0] == "small")
                        continue
            hits.append(0)
        tp = np.cumsum(hits)
        prec = np.maximum.accumulate((tp / np.arange(1, len(tp)+1))[::-1])[::-1]
        n = len(positives)
        small_n = int((sizes(np.stack(positives)) == "small").sum())
        result[cls] = {"n": n, "AP50": float(np.dot(prec, hits)/n), "recall": len(used)/n,
                       "small_n": small_n, "small_tp": small_tp, "fp": len(hits)-len(used)}
    if not result:
        raise ValueError("No non-difficult objects")
    n = sum(c["small_n"] for c in result.values())
    return {"mAP50": float(np.mean([c["AP50"] for c in result.values()])),
            "small_recall": sum(c["small_tp"] for c in result.values())/n if n else None, "classes": result}


@torch.inference_mode()
def predict(root, ids, weights, scale, square_only=False):
    import cv2
    from utils.ssd_model import SSD
    net = SSD("inference", config(scale, square_only)).eval()
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    for key in ids:
        path = root / "JPEGImages" / (key + ".jpg")
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        x = cv2.resize(image.astype(np.float32), (300, 300)) - np.array([104,117,123], np.float32)
        batch = torch.from_numpy(x[:, :, ::-1].copy()).permute(2, 0, 1)[None]
        for cls, items in zip(voc_classes, net(batch)[0, 1:]):
            for item in items[items[:, 0] > 0]:
                yield [key, cls, item[0].item(), *item[1:].clamp(0, 1).tolist()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--voc", type=Path, required=True)
    p.add_argument("--split", choices=["train", "val", "trainval"], default="val")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--scales", nargs="+", type=int, default=[15, 20, 25, 30])
    src = p.add_mutually_exclusive_group()
    src.add_argument("--weights", type=Path)
    src.add_argument("--predictions", type=Path)
    p.add_argument("--first-scale", type=int, default=30)
    p.add_argument("--square-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.weights:
        if args.voc.is_file():
            p.error("Weights require an extracted VOC directory with JPEGImages")
        metadata = args.weights.parent / "config.json"
        if metadata.exists():
            settings = json.loads(metadata.read_text(encoding="utf8"))
            if (settings.get("first_scale",30),settings.get("square_only",False)) != (args.first_scale,args.square_only):
                p.error("Prior geometry differs from the training config")
    ids, rows = read_voc(args.voc, args.split)
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(vars(args), images=len(ids), objects=len(rows), difficult=sum(x[2] for x in rows),
                  split_hash=hashlib.sha256("\n".join(ids).encode()).hexdigest())
    if args.weights or args.predictions:
        if args.weights:
            predictions = list(predict(args.voc, ids, args.weights, args.first_scale, args.square_only))
            (args.out/"predictions.json").write_text(json.dumps(predictions), encoding="utf8")
        else:
            predictions = json.loads(args.predictions.read_text(encoding="utf8"))
        report.update(evaluate(ids, rows, predictions))
    else:
        coverage(rows, sorted(set(args.scales)), args.out, args.square_only)
    (args.out/"report.json").write_text(json.dumps(report, default=str, indent=2), encoding="utf8")
    print(args.out, len(ids), "images", len(rows), "objects")


if __name__ == "__main__":
    main()
