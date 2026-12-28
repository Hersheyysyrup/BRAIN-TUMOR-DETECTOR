from keras.applications import VGG16
from keras.layers import Dense, Dropout, Flatten, GlobalAveragePooling2D, Input
from keras.models import Sequential
from keras.optimizers import Adam

from config import IMG_SIZE


def build_model(num_classes, img_size=IMG_SIZE, weights="imagenet", dropout=0.3, head="flatten"):
    """Return (model, base). The VGG16 base starts frozen.

    weights="imagenet" downloads the pretrained VGG16 weights on first use.
    weights=None gives a randomly initialised base (only useful for quick tests).
    """
    if head not in ("flatten", "gap"):
        raise ValueError("head must be 'flatten' or 'gap'")

    base = VGG16(include_top=False, weights=weights,
                 input_shape=(img_size, img_size, 3))
    base.trainable = False  # freeze VGG16 so only the new classifier learns

    pooling = Flatten() if head == "flatten" else GlobalAveragePooling2D()
    model = Sequential([
        Input(shape=(img_size, img_size, 3)),
        base,
        pooling,
        Dropout(dropout),
        Dense(128, activation="relu"),
        Dropout(dropout),
        Dense(num_classes, activation="softmax"),
    ], name="brain_tumor_vgg16")
    return model, base


def compile_model(model, lr):
    model.compile(
        optimizer=Adam(learning_rate=lr),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def unfreeze_block(base, blocks=("block5",)):
    """Make only the layers of the given VGG16 conv blocks trainable.

    blocks=("block5",)            -> fine-tune the last block (the default)
    blocks=("block4", "block5")   -> fine-tune the last two blocks
    """
    if isinstance(blocks, str):
        blocks = (blocks,)
    base.trainable = True
    for layer in base.layers:
        layer.trainable = layer.name.startswith(tuple(blocks))
    return [l.name for l in base.layers if l.trainable]


if __name__ == "__main__":
    for head in ("flatten", "gap"):
        model, base = build_model(num_classes=4, weights=None, head=head)
        compile_model(model, 1e-3)
        print(f"head={head}: {model.count_params():,} parameters")
    print("block5 only :", len(unfreeze_block(base)), "trainable layers")
    print("block4+block5:", len(unfreeze_block(base, ("block4", "block5"))), "trainable layers")