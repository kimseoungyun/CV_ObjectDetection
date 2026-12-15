"""Summarize previously generated coverage runs in a shareable figure."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tables = []
    for key in ["train", "square_train", "val", "square_val"]:
        t = pd.read_csv(a.runs/key/"coverage.csv")
        tables.append(t.assign(run=key))
    combined = pd.concat(tables)
    combined.to_csv(a.out/"coverage.csv", index=False)
    base = pd.read_csv(a.runs/"val/boxes.csv")
    alt = pd.read_csv(a.runs/"square_val/boxes.csv")
    pd.testing.assert_frame_equal(base.iloc[:, :6], alt.iloc[:, :6])
    np.testing.assert_allclose(base["30"], alt["30"])
    report = []
    for group in ["small","medium","large","all"]:
        mask = base.group == group if group != "all" else base.group.notna()
        for cutoff in [.5, .75]:
            old, new = base.loc[mask,"30"] >= cutoff, alt.loc[mask,"18"] >= cutoff
            delta = new.astype(int)-old.astype(int)
            paired = pd.DataFrame({"id":base.loc[mask,"id"], "delta":delta}).groupby("id").delta.agg(["sum","size"])
            # Resample images, retaining all objects in an image together.
            rng = np.random.default_rng(2026)
            values = paired.to_numpy()
            sample = []
            for _ in range(20):
                take = rng.integers(0, len(paired), (100,len(paired)))
                sums = values[take].sum(1)
                sample.extend(sums[:,0]/sums[:,1])
            lo, hi = np.percentile(sample, [2.5,97.5])
            report.append([group, cutoff, len(old), old.sum(),new.sum(),(delta>0).sum(),
                           (delta<0).sum(),100*delta.mean(),100*lo,100*hi])
    pd.DataFrame(report, columns="group iou n baseline variant gained lost delta_pp low95 high95".split()).to_csv(
        a.out/"paired.csv", index=False, float_format="%.3f")
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.7))
    fig.subplots_adjust(top=.72,bottom=.21,wspace=.32,left=.08,right=.96)
    fig.text(.045,.90,"SSD300   /   Matching small objects",fontsize=19,weight="bold",color="#16324b")
    fig.text(.045,.83,"VOC 2012    •    Prior geometry before training    •    8,732 boxes per image",color="#4b6276",fontsize=11)
    left,right=axes
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    for frame,label,c in zip(tables[:2],["First scale","First square only"],["#b45724","#007b76"]):
        t=frame[frame.group=="small"]
        left.plot(t.scale,t.coverage50*100,"o-",label=label,color=c,lw=2)
    left.set(xticks=t.scale,xlabel="First side length (pixels)",ylabel="Coverage at IoU 0.50 (%)",ylim=(40,75))
    left.set_title("Train  /  small objects",loc="left",weight="bold")
    left.legend(frameon=False,loc="lower right")
    keys=["small","medium","large","all"]
    for i,(frame,k,label,c) in enumerate([(tables[2],30,"Original 30 px","#8296a8"),(tables[3],18,"Square 18 px","#007b76")]):
        vals=frame[frame.scale==k].set_index("group").loc[keys].coverage50*100
        bars=right.bar(np.arange(4)+(i-.5)*.4,vals,.38,label=label,color=c)
        right.bar_label(bars,fmt="%.1f",fontsize=8,padding=2)
    right.set(xticks=range(4),xticklabels=["Small","Medium","Large","All"],ylim=(0,116))
    right.set_title("Validation  /  coverage at IoU 0.50 (%)",loc="left",weight="bold")
    right.legend(frameon=True,loc="lower right",facecolor="white",framealpha=1, fontsize=9)
    fig.text(.045,.045,"At IoU 0.75, small-object coverage falls from 10.08% to 6.87%. Detection AP requires trained weights.",color="#5a4750",fontsize=10)
    fig.savefig(a.out/"priors.png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    main()
