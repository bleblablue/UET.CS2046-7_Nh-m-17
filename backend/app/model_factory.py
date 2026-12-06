"""Factory for the AMNN architecture used by GluCare.

The custom ProductInteraction layer replaces the Lambda layer in the research
script so that the Keras model can be saved and loaded safely as a .keras file.
"""

from __future__ import annotations

import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="GluCare")
class ProductInteraction(tf.keras.layers.Layer):
    """Return the product of the input features for each row."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return tf.reduce_prod(inputs, axis=1, keepdims=True)

    def compute_output_shape(self, input_shape):
        return (input_shape[0], 1)


def build_amnn(n_features: int = 8) -> tf.keras.Model:
    """Build the same additive/multiplicative network structure as AMNN.py."""

    tf.keras.utils.set_random_seed(42)
    layers = tf.keras.layers

    inputs = tf.keras.Input(shape=(n_features,), name="dau_vao")
    additive_branch = layers.Dense(16, activation="relu", name="nhanh_cong")(inputs)
    product_branch = ProductInteraction(name="nhanh_nhan")(inputs)
    combined = layers.Add(name="ket_hop")([additive_branch, product_branch])
    hidden = layers.Dense(8, activation="relu", name="lop_an")(combined)
    outputs = layers.Dense(1, activation="sigmoid", name="xac_suat")(hidden)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="AMNN")
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model
