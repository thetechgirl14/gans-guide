"""Basic GAN in TensorFlow/Keras: an MLP Generator and Discriminator trained on MNIST.

Companion code for the article "Generative Adversarial Networks (GANs):
A Comprehensive Guide".

Why a GradientTape loop instead of `discriminator.trainable = False` + `gan.compile(...)`?
Freezing a model that is shared between two compiled models is fragile: in current Keras
(Keras 3) it silently stops the discriminator from training at all. Computing each
network's gradients explicitly, and applying them only to that network's own variables,
behaves the same on every Keras/TensorFlow version.

Usage:
    python tensorflow_gan.py --epochs 20
    python tensorflow_gan.py --smoke-test   # tiny run on random data, no download
"""
import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from tensorflow.keras import layers, models, optimizers


# Define the Generator
def build_generator(latent_dim):
    return models.Sequential([
        layers.Input(shape=(latent_dim,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(784, activation="sigmoid"),  # pixels in [0, 1]
    ], name="generator")


# Define the Discriminator
def build_discriminator():
    return models.Sequential([
        layers.Input(shape=(784,)),
        layers.Dense(128, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ], name="discriminator")


def load_data(smoke_test=False):
    if smoke_test:
        return np.random.rand(512, 784).astype("float32")
    (x_train, _), _ = tf.keras.datasets.mnist.load_data()
    return x_train.reshape(-1, 784).astype("float32") / 255.0


def save_grid(images, path, nrow=8):
    imgs = (images.reshape(-1, 28, 28) * 255).clip(0, 255).astype(np.uint8)
    n = (len(imgs) // nrow) * nrow
    rows = [np.concatenate(imgs[i:i + nrow], axis=1) for i in range(0, n, nrow)]
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def train_gan(generator, discriminator, x_train, epochs, batch_size, latent_dim, lr, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bce = tf.keras.losses.BinaryCrossentropy()
    generator_optimizer = optimizers.Adam(learning_rate=lr, beta_1=0.5)
    discriminator_optimizer = optimizers.Adam(learning_rate=lr, beta_1=0.5)

    @tf.function
    def train_step(real_images):
        n = tf.shape(real_images)[0]

        # Train Discriminator: real -> 1, fake -> 0
        noise = tf.random.normal((n, latent_dim))
        with tf.GradientTape() as tape:
            fake_images = generator(noise, training=True)
            real_out = discriminator(real_images, training=True)
            fake_out = discriminator(fake_images, training=True)
            d_loss = bce(tf.ones_like(real_out), real_out) + bce(tf.zeros_like(fake_out), fake_out)
        grads = tape.gradient(d_loss, discriminator.trainable_variables)
        discriminator_optimizer.apply_gradients(zip(grads, discriminator.trainable_variables))

        # Train Generator: G wants D to say "real". Gradients flow through D,
        # but only the generator's own variables are updated.
        noise = tf.random.normal((n, latent_dim))
        with tf.GradientTape() as tape:
            fake_images = generator(noise, training=True)
            fake_out = discriminator(fake_images, training=True)
            g_loss = bce(tf.ones_like(fake_out), fake_out)
        grads = tape.gradient(g_loss, generator.trainable_variables)
        generator_optimizer.apply_gradients(zip(grads, generator.trainable_variables))

        return d_loss, g_loss

    dataset = tf.data.Dataset.from_tensor_slices(x_train).shuffle(len(x_train)).batch(batch_size, drop_remainder=True)
    fixed_noise = tf.random.normal((64, latent_dim))  # same noise every epoch -> comparable samples

    for epoch in range(epochs):
        d_total, g_total, n_batches = 0.0, 0.0, 0
        for real_images in dataset:
            d_loss, g_loss = train_step(real_images)
            d_total += float(d_loss)
            g_total += float(g_loss)
            n_batches += 1
        print(f"Epoch {epoch + 1}/{epochs}  D loss: {d_total / n_batches:.4f}  G loss: {g_total / n_batches:.4f}")
        save_grid(generator(fixed_noise, training=False).numpy(), out_dir / f"epoch_{epoch + 1:03d}.png")

    generator.save(out_dir / "generator.keras")
    print(f"Saved samples and generator to {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--out-dir", default="outputs/tensorflow_gan")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true",
                        help="run one epoch on random data to check the pipeline (no download)")
    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 1
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    generator = build_generator(args.latent_dim)
    discriminator = build_discriminator()
    train_gan(generator, discriminator, load_data(args.smoke_test), args.epochs,
              args.batch_size, args.latent_dim, args.lr, args.out_dir)


if __name__ == "__main__":
    main()
