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
