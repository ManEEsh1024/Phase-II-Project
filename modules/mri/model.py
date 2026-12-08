import tensorflow as tf

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dropout,
    Dense
)

from tensorflow.keras.applications import (
    MobileNetV2,
    EfficientNetB0,
    ResNet50,
    DenseNet121
)


# =====================================================
# BUILD MODEL
# =====================================================

def build_model(
    backbone="mobilenet",
    input_shape=(224, 224, 3),
    num_classes=4,
    dropout_rate=0.3,
    trainable=False
):
    """
    Builds a CNN model using the selected backbone.

    Parameters
    ----------
    backbone : str
        mobilenet
        efficientnet
        resnet
        densenet

    input_shape : tuple
        Input image size.

    num_classes : int
        Number of output classes.

    dropout_rate : float
        Dropout before classifier.

    trainable : bool
        Whether to fine-tune the backbone.
    """

    backbone = backbone.lower()

    # =====================================================
    # Select Backbone
    # =====================================================

    if backbone == "mobilenet":

        base_model = MobileNetV2(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )

    elif backbone == "efficientnet":

        base_model = EfficientNetB0(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )

    elif backbone == "resnet":

        base_model = ResNet50(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )

    elif backbone == "densenet":

        base_model = DenseNet121(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )

    else:

        raise ValueError(
            f"Unsupported backbone: {backbone}"
        )

    # =====================================================
    # Freeze / Unfreeze Backbone
    # =====================================================

    base_model.trainable = trainable

    # =====================================================
    # Classification Head
    # =====================================================

    inputs = tf.keras.Input(shape=input_shape)

    x = base_model(inputs, training=False)

    x = GlobalAveragePooling2D(
        name="feature_vector"
    )(x)

    x = Dropout(
        dropout_rate,
        name="dropout"
    )(x)

    outputs = Dense(
        num_classes,
        activation="softmax",
        name="classifier"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name=f"{backbone}_classifier"
    )

    return model


# =====================================================
# MODEL SUMMARY
# =====================================================

if __name__ == "__main__":

    model = build_model(
        backbone="mobilenet"
    )

    model.summary()