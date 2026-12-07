"""Does GAN-generated data help? Compare a classifier trained on a small real set
against one trained on the same real set plus cGAN-generated samples.

The cGAN is trained ONLY on the small real subset, so the synthetic data adds no
information from outside it. Both classifiers are scored on the full MNIST test set.

Results vary with the subset size, GAN training length and random seed. Treat the
output as an experiment to run, not a guaranteed improvement.

Usage:
    python evaluate_augmentation.py --n-real 500 --gan-epochs 200 --per-class 500
    python evaluate_augmentation.py --smoke-test
"""
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from cgan import NUM_CLASSES, generate, load_mnist, make_fake_mnist, train_cgan


def train_classifier(images, labels, epochs, device, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, NUM_CLASSES)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(images, labels), batch_size=64, shuffle=True)
    for _ in range(epochs):
        model.train()
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            nn.functional.cross_entropy(model(x), y).backward()
            opt.step()
    return model


@torch.no_grad()
def accuracy(model, images, labels, device):
    model.eval()
    preds = model(images.to(device)).argmax(dim=1).cpu()
    return (preds == labels).float().mean().item()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-real", type=int, default=500, help="size of the small real training set")
    parser.add_argument("--gan-epochs", type=int, default=200)
    parser.add_argument("--per-class", type=int, default=500, help="synthetic images generated per class")
    parser.add_argument("--clf-epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=3, help="classifier runs to average over")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke-test", action="store_true", help="tiny run on random data (no download)")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.smoke_test:
        x_all, y_all = make_fake_mnist(1200, seed=1)
        x_test, y_test = make_fake_mnist(500, seed=2)
        args.n_real, args.gan_epochs, args.per_class, args.clf_epochs, args.seeds = 100, 2, 20, 2, 2
    else:
        x_all, y_all = load_mnist(train=True)
        x_test, y_test = load_mnist(train=False)

    g = torch.Generator().manual_seed(args.seed)
    idx = torch.randperm(len(x_all), generator=g)[:args.n_real]
    x_real, y_real = x_all[idx], y_all[idx]

    print(f"Training cGAN on {len(x_real)} real images for {args.gan_epochs} epochs...")
    torch.manual_seed(args.seed)
    generator = train_cgan(x_real, y_real, args.gan_epochs, device=device, verbose=False)
    y_syn = torch.arange(NUM_CLASSES).repeat_interleave(args.per_class)
    x_syn = generate(generator, y_syn, device)
    print(f"Generated {len(y_syn)} synthetic images.")

    x_aug, y_aug = torch.cat([x_real, x_syn]), torch.cat([y_real, y_syn])
    real_acc, aug_acc = [], []
    for s in range(args.seeds):
        real_acc.append(accuracy(train_classifier(x_real, y_real, args.clf_epochs, device, s), x_test, y_test, device))
        aug_acc.append(accuracy(train_classifier(x_aug, y_aug, args.clf_epochs, device, s), x_test, y_test, device))

    mean = lambda v: sum(v) / len(v)
    print(f"\nTest accuracy (mean of {args.seeds} classifier runs)")
    print(f"  real only ({len(x_real)} images):               {mean(real_acc):.4f}")
    print(f"  real + synthetic ({len(x_aug)} images):  {mean(aug_acc):.4f}")


if __name__ == "__main__":
    main()
