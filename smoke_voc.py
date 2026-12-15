"""Run real SSD300 forward/backward, checkpoint reload and AP on fake VOC data."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch

from utils.ssd_model import make_vgg


def main():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for sub in ["Annotations", "JPEGImages", "ImageSets/Main"]:
            (root/sub).mkdir(parents=True)
        for split in ["train", "val"]:
            (root/f"ImageSets/Main/{split}.txt").write_text(split+"\n")
            x = np.zeros((300, 300, 3), np.uint8)
            x[10:70, 50:110, :] = 255
            cv2.imencode(".jpg", x)[1].tofile(root/f"JPEGImages/{split}.jpg")
            (root/f"Annotations/{split}.xml").write_text(
                "<annotation><size><width>300</width><height>300</height></size>"
                "<object><difficult>0</difficult><name>cat</name><bndbox>"
                "<xmin>51</xmin><xmax>111</xmax><ymin>11</ymin><ymax>71</ymax>"
                "</bndbox></object></annotation>")
        torch.manual_seed(42)
        torch.save(make_vgg().state_dict(),root/"initial.pth")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="2")
        def run(script, *args):
            subprocess.run([sys.executable, "-B", script, "--voc", root,
                            "--first-scale", "18", "--square-only", *args],
                           env=env, check=True, cwd=Path(__file__).resolve().parent)
        run("SSD_training.py", "--cpu", "--vgg", root/"initial.pth",
            "--epochs", "1", "--batch-size", "1", "--output", root/"weights")
        run("voc_eval.py", "--weights", root/"weights/ssd300_1.pth", "--out", root/"results")
        import json
        result = json.loads((root/"results/report.json").read_text())
        assert result["classes"]["cat"]["n"] == 1 and 0 <= result["mAP50"] <= 1
        print("Synthetic SSD300 training and evaluation completed.")


if __name__ == "__main__":
    main()
