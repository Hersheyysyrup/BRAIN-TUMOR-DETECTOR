"""" generates heatmaps
which part of MRI pushed the model towards its prediction"""

import argparse
import random
from pathlib import Path
import matplotlib.pyplot as plt

import numpy as np
import tensorflow as tf
from matplotlib import colormaps
from PIL import Image
from keras.models import Model

from config import IMG_SIZE, RESULTS_DIR, SEED, TEST_DIR
from data import load_paths
from predict import DEFAULT_MODEL, load_trained_model, prepare_image

GRADCAM_DIR = RESULTS_DIR / "gradcam"
LAST_CONV = "block5_conv3"  

def make_gradcam_heatmap(model, img_array, class_idx = None):
    """Return (heatmap in 0-1, class_idx used , probablities).
     
      The model is sequential 
      We run VGG16 up to its last convolutional layer, then push the result
      throught the remaining layers by hand so we can take the gradients wrt the conv maps"""

    base = next(l for l in model.layers if isinstance(l, Model))
    head_layers = model.layers[model.layers.index(base) + 1:]
    conv_model = Model(base.inputs, [base.get_layer(LAST_CONV).output, base.output])

    x = tf.convert_to_tensor(img_array)
    with tf.gradienttape() as tape:
        conv_out , h = conv_model(x, training = False)
        for layer in head_layers:
            h = layer(h, training = False)
        probs = h
        if class_idx is None:
            class_idx = int(tf.argmax(probs[0]))
        score = probs[:, class_idx]


    grads = tape.gradient(score, conv_out)  # (1, h, w, channels)
    weights = tf.reduce_mean(grads, axis = (0,1,2)) ### one weight per channel
    heatmap = tf.reduce_sum(conv_out[0] * weights, axis =-1)
    heatmap = tf.nn.relu(heatmap)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)
    return heatmap.numpy(), class_idx, probs.numpy()[0]

def overlay(heatmap, pil_img, alpha=0.):
    """blend the heatmap over the image"""
    size = pil_img.size
    hm = Image.fromarray(np.uint8(255 * heatmap)).resize(size,Image.BILINEAR)
    colours = colormaps["jet"](np.asarray(hm)/ 255.0)[..., :3]
    base = np.asarray(pil_img.convert("RGB"), dtype = "float32") / 255.0
    return np.uint8(255 * np.clip((1-alpha) * base + alpha * colours, 0, 1))

def explain(model, class_names, path, class_name= None):
    """returns everything needed to plot one explanation"""
    pil_img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    idx = class_names.index(class_name) if class_name else None
    heatmap, idx, probs = make_gradcam_heatmap(model, prepare_image(pil_img), idx)
    return pil_img, heatmap, idx, probs

def save_single(model, class_names, path, class_name=None):
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)
    pil_img, heatmap, idx, probs = explain(model, class_names, path, class_name)
    pred = class_names[int(np.argmax(probs))]

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
    axes[0].imshow(pil_img); axes[0].set_title("MRI")
    axes[1].imshow(heatmap, cmap="jet"); axes[1].set_title("Grad-CAM")
    axes[2].imshow(overlay(heatmap, pil_img))
    axes[2].set_title(f"explaining: {class_names[idx]}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"prediction: {pred} ({probs.max():.1%})")
    fig.tight_layout()
    suffix = f"_{class_name}" if class_name else ""
    out = GRADCAM_DIR / f"{Path(path).stem}{suffix}_gradcam.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Prediction: {pred} ({probs.max():.1%}) | saved {out}")

def save_grid(model, class_names, per_class = 2):
    """random images one row per class (true label showing prediction)"""
    GRADCAM_DIR.mkdir(parents = True, exist_ok = True)
    (paths, labels), _ = load_paths(TEST_DIR, shuffle_data = False)
    rng = random.Random(SEED)

    fig, axes = plt.subplots(len(class_names), per_class,
                             figsize=(3.2 * per_class, 3.2 * len(class_names)))

    axes = np.atleast_2d(axes)
    for r, cls in enumerate (class_names):
        pool = [p for p , l in zip(paths, labels) if l == cls]
        for c, path in enumerate(rng.sample(pool, min(per_class, len(pool)))):
            pil_img , heatmap, idx, probs = explain(model, class_names, path)
            axes[r,c].imshow(overlay(heatmap, pil_img))
            axes[r,c].set_title(f"true: {cls}\npred: {class_names[idx]} ({probs[idx]:.0%})",
                                fontsize = 9, colour = "green" if 
                                class_names[idx] == cls else "firebrick")
            axes[r,c].axis("off")
        fig.suptitle("Grad-CAM on test images (red = regions that drove the prediction)")
    fig.tight_layout()
    out = GRADCAM_DIR / "gradcam_grid.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("Saved", out)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("image", nargs = "?", help = "path to an MRI image")
    p.add_argument("--grid", action="store_true", help="make a grid from random test images")
    p.add_argument("--class-name", help="explain this class instead of the predicted one")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    args = p.parse_args()

    if not args.image and not args.grid:
        p.error("give an image path or --grid")

    model, class_names = load_trained_model(args.model)
    if args.image:
        save_single(model, class_names, args.image, args.class_name)
    if args.grid:
        save_grid(model, class_names)
