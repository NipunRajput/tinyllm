"""Plot train/val loss from out/log.csv into out/loss.png (needs matplotlib)."""

import argparse
import csv

import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--log", default="out/log.csv")
ap.add_argument("--out", default="out/loss.png")
args = ap.parse_args()

steps, train, val = [], [], []
with open(args.log) as f:
    for row in csv.DictReader(f):
        steps.append(int(row["step"]))
        train.append(float(row["train_loss"]))
        val.append(float(row["val_loss"]))

plt.figure(figsize=(7, 4))
plt.plot(steps, train, label="train")
plt.plot(steps, val, label="validation")
plt.xlabel("optimizer step")
plt.ylabel("cross-entropy loss")
plt.title("TinyLLM pretraining")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(args.out, dpi=150)
print(f"saved {args.out}")
