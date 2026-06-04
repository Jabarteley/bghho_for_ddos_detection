"""Deep learning model definitions for DDoS detection."""

from __future__ import annotations


def _import_tensorflow():
    try:
        import tensorflow as tf

        return tf
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is not installed. Install dependencies with "
            "'pip install -r requirements.txt' before training the model."
        ) from exc


def build_mlp_model(input_dim: int):
    """Build and compile a Keras MLP binary classifier."""
    if input_dim <= 0:
        raise ValueError("input_dim must be greater than zero.")

    tf = _import_tensorflow()
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def get_callbacks():
    """Return training callbacks for stable MLP fitting."""
    tf = _import_tensorflow()
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
        ),
    ]
