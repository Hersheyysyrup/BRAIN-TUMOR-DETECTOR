### loads saved models and takes one MRI image 
### and prints the predicted class and probablity
### flags under 70% results as uncertain

import argparse
import json
from pathlib import Path
from PIL import Image
from keras.models import load_model

import numpy as np
from config import IMG_SIZE, MODELS_DIR
from preprocess import to_model_input

DEFAULT_MODEL = MODELS_DIR / "brain_tumor_vgg16.keras"
CONFIDENCE_THRESHOLD = 0.7 ### results will be flagged uncertain below this

def load_trained_model(model_path = DEFAULT_MODEL):
    """Return (model, class_names). Load once and use it for many predictions"""

    class_names = json.loads((MODELS_DIR / "class_names.json").read_text())
    return load_model(model_path), class_names

def prepare_image(image):
    """To accept a file path or a PIL image """
    if not isinstance(image, Image.Image):
        image = Image.open(image)
        image = image.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return to_model_input(image)[None, ...]

def predict(model, class_names, image):
    """Return a dict with the predicted label prob and confidence"""
    probs = model.predict(prepare_image(image), verbose = 0)[0]
    k = int (np.argmax(probs))
    return{
        "label": class_names[k],
        "confidence": float(probs[k]),
        "uncertain": bool(probs[k] < CONFIDENCE_THRESHOLD),
        "probabilities": {c: float(p) for c, p in zip(class_names, probs)}
    
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("image", help = "path to an MRI image (jpg or png)")
    p.add_argument("--model", default = str(DEFAULT_MODEL))
    args = p.parse_args()

    if not Path(args.image).is_file():
        raise SystemExit (f"Image not found: {args.image}")

    model, class_names = load_trained_model(args.model)
    result = predict(model, class_names, args.image)

    print(f"\nPrediction: {result['label']}  ({result['confidence']:.1%} confidence)")
    if result["uncertain"]:
        print(f"Low confidence (under {CONFIDENCE_THRESHOLD:.0%}), so treat this result as uncertain.")
    print("\nAll classes:")
    for name, prob in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
        print(f"  {name:<12} {prob:6.1%}  {'#' * int(prob * 30)}")
    print("\nEducational project only. Not a medical diagnosis.")


if __name__ == "__main__":
    main()