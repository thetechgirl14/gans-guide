"""Conditional GAN (cGAN) on MNIST, used to generate labelled synthetic samples.

Conditioning the Generator and Discriminator on the class label lets us ask for
"ten more 7s" on demand, which is what makes a GAN useful for data augmentation.

Companion code for the article "Generative Adversarial Networks (GANs):
A Comprehensive Guide".

Usage:
    python cgan.py train --epochs 30
    python cgan.py generate --weights outputs/cgan/generator.pt --per-class 500
    python cgan.py train --smoke-test
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets
from torchvision.utils import save_image

NUM_CLASSES = 10
IMG_DIM = 784


class Generator(nn.Module):
    def __init__(self, latent_dim=100):
        super().__init__()
        self.latent_dim = latent_dim
        self.model = nn.Sequential(
            nn.Linear(latent_dim + NUM_CLASSES, 256), nn.LeakyReLU(0.2),
            nn.Linear(256, 512), nn.LeakyReLU(0.2),
            nn.Linear(512, IMG_DIM), nn.Tanh(),  # pixels in [-1, 1]
        )

    def forward(self, z, labels):
        one_hot = F.one_hot(labels, NUM_CLASSES).float()
        return self.model(torch.cat([z, one_hot], dim=1))


class Discriminator(nn.Module):
    """Returns raw logits; pair with BCEWithLogitsLoss (more numerically stable than Sigmoid + BCELoss)."""

    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(IMG_DIM + NUM_CLASSES, 512), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.LeakyReLU(0.2), nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x, labels):
        one_hot = F.one_hot(labels, NUM_CLASSES).float()
        return self.model(torch.cat([x, one_hot], dim=1))


def load_mnist(train=True):
    """Returns flattened images scaled to [-1, 1] and integer labels."""
    ds = datasets.MNIST("data", train=train, download=True)
    images = ds.data.float().div(255).sub(0.5).div(0.5).view(len(ds), -1)
    return images, ds.targets.long()


def make_fake_mnist(n, seed=0):
    """Random 'digits' with a fixed template per class, so a classifier can still learn something.
    Used only by --smoke-test, to check the pipeline without downloading MNIST."""
    templates = torch.rand(NUM_CLASSES, IMG_DIM, generator=torch.Generator().manual_seed(1234))  # shared by all seeds
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, NUM_CLASSES, (n,), generator=g)
    images = (templates[labels] + 0.2 * torch.randn(n, IMG_DIM, generator=g)).clamp(0, 1)
    return images * 2 - 1, labels


def train_cgan(images, labels, epochs, batch_size=64, latent_dim=100, lr=0.0002, device="cpu", verbose=True):
    generator, discriminator = Generator(latent_dim).to(device), Discriminator().to(device)
    g_opt = torch.optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    d_opt = torch.optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCEWithLogitsLoss()
    loader = DataLoader(TensorDataset(images, labels), batch_size=batch_size, shuffle=True,
                        drop_last=len(images) > batch_size)

    for epoch in range(epochs):
        d_total = g_total = 0.0
        for real, y in loader:
            real, y = real.to(device), y.to(device)
            n = real.size(0)
            ones, zeros = torch.ones(n, 1, device=device), torch.zeros(n, 1, device=device)

            # Discriminator: real (image, label) pairs -> 1, generated pairs -> 0
            d_opt.zero_grad()
            z = torch.randn(n, latent_dim, device=device)
            fake = generator(z, y)
            d_loss = criterion(discriminator(real, y), ones) + criterion(discriminator(fake.detach(), y), zeros)
            d_loss.backward()
            d_opt.step()

            # Generator: make the discriminator call (fake image, label) pairs real
            g_opt.zero_grad()
            g_loss = criterion(discriminator(fake, y), ones)
            g_loss.backward()
            g_opt.step()

            d_total += d_loss.item()
            g_total += g_loss.item()
        if verbose:
            print(f"Epoch {epoch + 1}/{epochs}  D loss: {d_total / len(loader):.4f}  G loss: {g_total / len(loader):.4f}")
    return generator


@torch.no_grad()
def generate(generator, labels, device="cpu"):
    """Synthesize one image per label. Returns a (N, 784) tensor in [-1, 1]."""
    generator.eval()
    z = torch.randn(len(labels), generator.latent_dim, device=device)
    return generator(z, labels.to(device)).cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train the cGAN on MNIST")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--latent-dim", type=int, default=100)
    t.add_argument("--out-dir", default="outputs/cgan")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--smoke-test", action="store_true", help="tiny run on random data (no download)")

    g = sub.add_parser("generate", help="generate labelled synthetic images from a trained generator")
    g.add_argument("--weights", required=True)
    g.add_argument("--latent-dim", type=int, default=100)
    g.add_argument("--per-class", type=int, default=500)
    g.add_argument("--out", default="outputs/cgan/synthetic.npz")

    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.command == "train":
        torch.manual_seed(args.seed)
        if args.smoke_test:
            images, labels = make_fake_mnist(512)
            args.epochs = 1
        else:
            images, labels = load_mnist(train=True)
        generator = train_cgan(images, labels, args.epochs, args.batch_size, args.latent_dim, device=device)

        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(generator.state_dict(), out_dir / "generator.pt")
        # One row per digit class
        grid_labels = torch.arange(NUM_CLASSES).repeat_interleave(10)
        save_image(generate(generator, grid_labels, device).view(-1, 1, 28, 28) * 0.5 + 0.5,
                   out_dir / "samples.png", nrow=10)
        print(f"Saved generator and a sample grid to {out_dir}/")
    else:
        generator = Generator(args.latent_dim).to(device)
        generator.load_state_dict(torch.load(args.weights, map_location=device))
        labels = torch.arange(NUM_CLASSES).repeat_interleave(args.per_class)
        images = generate(generator, labels, device)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.out, images=(images.numpy() * 0.5 + 0.5).astype("float32"), labels=labels.numpy())
        print(f"Saved {len(labels)} synthetic images (pixels in [0, 1]) to {args.out}")


if __name__ == "__main__":
    main()
