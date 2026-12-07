"""Basic GAN in PyTorch: an MLP Generator and Discriminator trained on MNIST.

Companion code for the article "Generative Adversarial Networks (GANs):
A Comprehensive Guide".

Usage:
    python pytorch_gan.py --epochs 20
    python pytorch_gan.py --smoke-test   # tiny run on random data, no download
"""
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from torchvision.utils import save_image


# Define the Generator class
class Generator(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 784),
            nn.Sigmoid(),  # pixels in [0, 1], matching transforms.ToTensor()
        )

    def forward(self, z):
        return self.model(z)


# Define the Discriminator class
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(784, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)


def get_dataloader(batch_size, smoke_test=False):
    """MNIST loader. Each batch is (images, labels) with images of shape (B, 1, 28, 28)."""
    if smoke_test:
        fake = torch.rand(256, 1, 28, 28)
        return DataLoader(TensorDataset(fake), batch_size=batch_size, shuffle=True)
    dataset = datasets.MNIST("data", train=True, download=True, transform=transforms.ToTensor())
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)


def train_gan(generator, discriminator, dataloader, num_epochs, latent_dim, device,
              lr=0.0002, out_dir="outputs/pytorch_gan"):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    generator_optimizer = optim.Adam(generator.parameters(), lr=lr, betas=(0.5, 0.999))
    discriminator_optimizer = optim.Adam(discriminator.parameters(), lr=lr, betas=(0.5, 0.999))
    criterion = nn.BCELoss()
    fixed_noise = torch.randn(64, latent_dim, device=device)  # same noise every epoch -> comparable samples

    for epoch in range(num_epochs):
        d_total, g_total, n_batches = 0.0, 0.0, 0
        for batch in dataloader:
            # Flatten (B, 1, 28, 28) -> (B, 784); the labels in batch[1] are not needed for a plain GAN.
            real_images = batch[0].to(device)
            real_images = real_images.view(real_images.size(0), -1)
            batch_size = real_images.size(0)
            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)

            # Train Discriminator
            discriminator.zero_grad()
            real_outputs = discriminator(real_images)
            d_loss_real = criterion(real_outputs, real_labels)

            z = torch.randn(batch_size, latent_dim, device=device)
            fake_images = generator(z)
            fake_outputs = discriminator(fake_images.detach())  # detach: don't update G here
            d_loss_fake = criterion(fake_outputs, fake_labels)

            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            discriminator_optimizer.step()

            # Train Generator
            generator.zero_grad()
            z = torch.randn(batch_size, latent_dim, device=device)
            fake_images = generator(z)
            fake_outputs = discriminator(fake_images)
            g_loss = criterion(fake_outputs, real_labels)  # G wants D to say "real"
            g_loss.backward()
            generator_optimizer.step()

            d_total += d_loss.item()
            g_total += g_loss.item()
            n_batches += 1

        print(f"Epoch {epoch + 1}/{num_epochs}  D loss: {d_total / n_batches:.4f}  G loss: {g_total / n_batches:.4f}")
        with torch.no_grad():
            samples = generator(fixed_noise).view(-1, 1, 28, 28)
        save_image(samples, out_dir / f"epoch_{epoch + 1:03d}.png", nrow=8)

    torch.save(generator.state_dict(), out_dir / "generator.pt")
    print(f"Saved samples and generator weights to {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--latent-dim", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--out-dir", default="outputs/pytorch_gan")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true",
                        help="run one epoch on random data to check the pipeline (no download)")
    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 1
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator = Generator(args.latent_dim).to(device)
    discriminator = Discriminator().to(device)
    dataloader = get_dataloader(args.batch_size, args.smoke_test)
    train_gan(generator, discriminator, dataloader, args.epochs, args.latent_dim, device,
              lr=args.lr, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
