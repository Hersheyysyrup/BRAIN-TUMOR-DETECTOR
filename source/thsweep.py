"""Trade-off between catching tumors and keeping healthy scans labelled healthy
"""
import argparse
import csv
import json
import matplotlib.pyplot as plt
import numpy as np

from config import METRICS_DIR, MODELS_DIR, PLOTS_DIR, make_dirs

THRESHOLDS = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]


def apply_threshold(probs, healthy_idx, t):
    pred = probs.argmax(axis=1)
    tumor_probs = probs.copy()
    tumor_probs[:, healthy_idx] = -1            
    fallback = tumor_probs.argmax(axis=1)
    doubtful = (pred == healthy_idx) & (probs[:, healthy_idx] < t)
    pred[doubtful] = fallback[doubtful]
    return pred


def summarise(y_true, pred, healthy_idx, class_names):
    tumor = y_true != healthy_idx
    row = {
        "accuracy": float((pred == y_true).mean()),
        "sensitivity": float((pred[tumor] != healthy_idx).mean()),        
        "specificity": float((pred[~tumor] == healthy_idx).mean()),       
        "missed_tumors": int((pred[tumor] == healthy_idx).sum()),
        "healthy_flagged": int((pred[~tumor] != healthy_idx).sum()),
    }
    if "glioma" in class_names:
        g = class_names.index("glioma")
        row["glioma_recall"] = float((pred[y_true == g] == g).mean())
    return row


def make_val_probs(tta):
    """Run the saved model on the validation split and save probabilities + labels."""
    from keras.models import load_model
    from evaluate import predict_probs
    from preprocess import make_generators

    _, val_gen, _, _ = make_generators()
    model = load_model(MODELS_DIR / "brain_tumor_vgg16.keras")
    probs = predict_probs(model, val_gen, tta)
    np.save(METRICS_DIR / "val_probs.npy", probs)
    np.save(METRICS_DIR / "val_labels.npy", val_gen.y)
    print("Saved validation probabilities to", METRICS_DIR)


def main(args):
    make_dirs()
    if args.make_val:
        make_val_probs(args.tta)
        return

    class_names = json.loads((MODELS_DIR / "class_names.json").read_text())
    healthy_idx = class_names.index(args.healthy_class)
    probs = np.load(args.probs)
    y_true = np.load(args.labels)
    assert len(probs) == len(y_true), "probabilities and labels do not match"

    rows = []
    print(f"\n{'t':>5} {'accuracy':>9} {'sensitivity':>12} {'specificity':>12} "
          f"{'missed':>7} {'flagged':>8} {'glioma rec':>11}")
    for t in THRESHOLDS:
        r = summarise(y_true, apply_threshold(probs, healthy_idx, t), healthy_idx, class_names)
        r["threshold"] = t
        rows.append(r)
        print(f"{t:>5.2f} {r['accuracy']:>9.4f} {r['sensitivity']:>12.4f} {r['specificity']:>12.4f} "
              f"{r['missed_tumors']:>7d} {r['healthy_flagged']:>8d} {r.get('glioma_recall', float('nan')):>11.4f}")

    stem = args.probs.split("/")[-1].split("\\")[-1].replace(".npy", "")
    with open(METRICS_DIR / f"threshold_sweep_{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    ts = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(ts, [r["sensitivity"] for r in rows], marker="o", label="sensitivity (tumors caught)")
    ax.plot(ts, [r["specificity"] for r in rows], marker="o", label="specificity (healthy kept healthy)")
    ax.plot(ts, [r["accuracy"] for r in rows], marker="o", label="4-class accuracy")
    ax.set_xlabel("minimum P(notumor) needed to call a scan healthy")
    ax.set_ylim(0.5, 1.02)
    ax.set_title("Effect of the no-tumor threshold")
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"threshold_sweep_{stem}.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved table and plot for '{stem}'.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--probs", default=str(METRICS_DIR / "test_probs.npy"))
    p.add_argument("--labels", default=str(METRICS_DIR / "test_labels.npy"))
    p.add_argument("--healthy-class", default="notumor")
    p.add_argument("--make-val", action="store_true", help="compute and save validation probabilities")
    p.add_argument("--tta", action="store_true", help="use flip averaging with --make-val")
    main(p.parse_args())