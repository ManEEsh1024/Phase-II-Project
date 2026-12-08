import tensorflow as tf

# =====================================================
# BUILD MODEL
# =====================================================

def build_model():

    # --------------------------------------------
    # Base Model
    # --------------------------------------------

    base_model = tf.keras.applications.MobileNetV2(

        weights="imagenet",

        include_top=False,

        input_shape=(224, 224, 3)

    )

    base_model.trainable = False

    # --------------------------------------------
    # Model
    # --------------------------------------------

    inputs = tf.keras.Input(shape=(224, 224, 3))

    x = base_model(inputs, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(

        2,

        activation="softmax",

        name="predictions"

    )(x)

    model = tf.keras.Model(

        inputs,

        outputs,

        name="ct_classifier"

    )

    # --------------------------------------------
    # Compile
    # --------------------------------------------

    model.compile(

        optimizer=tf.keras.optimizers.Adam(

            learning_rate=0.001

        ),

        loss="sparse_categorical_crossentropy",

        metrics=[

            "accuracy"

        ]

    )

    return model


# =====================================================
# TEST
# =====================================================

if __name__ == "__main__":

    model = build_model()

    model.summary()