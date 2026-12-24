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