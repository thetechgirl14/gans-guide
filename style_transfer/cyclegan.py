"""Compact CycleGAN for unpaired image-to-image style transfer (PyTorch).

Learns two mappings from two folders of unpaired images:
    G_AB: domain A -> domain B   (e.g. photos -> paintings)
    G_BA: domain B -> domain A

Companion code for the article "Generative Adversarial Networks (GANs):
A Comprehensive Guide".

Usage:
    # train
    python cyclegan.py train --dir-a data/photos --dir-b data/paintings --epochs 50

    # translate a folder of A images into style B (use --direction ba for the reverse)
    python cyclegan.py translate --checkpoint-dir outputs/cyclegan/checkpoints \
        --input-dir data/photos --output-dir outputs/translated --direction ab

    # tiny end-to-end check on synthetic images
    python cyclegan.py train --smoke-test
"""
import argparse
import random
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import save_image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


# ----------------------------------------------------------------------------- models
class ResnetBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), nn.InstanceNorm2d(dim), nn.ReLU(True),
            nn.ReflectionPad2d(1), nn.Conv2d(dim, dim, 3), nn.InstanceNorm2d(dim),
        )

    def forward(self, x):
        return x + self.block(x)


class ResnetGenerator(nn.Module):
    """Downsample x2 -> residual blocks -> upsample x2. Output is in [-1, 1] (Tanh)."""

    def __init__(self, in_ch=3, out_ch=3, ngf=64, n_blocks=9):
        super().__init__()
        layers = [nn.ReflectionPad2d(3), nn.Conv2d(in_ch, ngf, 7), nn.InstanceNorm2d(ngf), nn.ReLU(True)]
        mult = 1
        for _ in range(2):  # downsample
            layers += [nn.Conv2d(ngf * mult, ngf * mult * 2, 3, stride=2, padding=1),
                       nn.InstanceNorm2d(ngf * mult * 2), nn.ReLU(True)]
            mult *= 2
        layers += [ResnetBlock(ngf * mult) for _ in range(n_blocks)]
        for _ in range(2):  # upsample
            layers += [nn.ConvTranspose2d(ngf * mult, ngf * mult // 2, 3, stride=2, padding=1, output_padding=1),
                       nn.InstanceNorm2d(ngf * mult // 2), nn.ReLU(True)]
            mult //= 2
        layers += [nn.ReflectionPad2d(3), nn.Conv2d(ngf, out_ch, 7), nn.Tanh()]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class PatchDiscriminator(nn.Module):
    """PatchGAN: outputs a grid of real/fake scores, one per image patch."""

    def __init__(self, in_ch=3, ndf=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ndf, 4, stride=2, padding=1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers):
            prev, mult = mult, min(2 ** n, 8)
            layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, stride=2, padding=1),
                       nn.InstanceNorm2d(ndf * mult), nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** n_layers, 8)
        layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, stride=1, padding=1),
                   nn.InstanceNorm2d(ndf * mult), nn.LeakyReLU(0.2, True),
                   nn.Conv2d(ndf * mult, 1, 4, stride=1, padding=1)]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


# ----------------------------------------------------------------------------- data
class UnpairedImageDataset(Dataset):
    """Yields one image from each domain per item; the two folders need not match up."""

    def __init__(self, dir_a, dir_b, size):
        self.files_a = sorted(p for p in Path(dir_a).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        self.files_b = sorted(p for p in Path(dir_b).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.files_a or not self.files_b:
            raise ValueError(f"No images found in {dir_a} and/or {dir_b}")
        self.transform = transforms.Compose([
            transforms.Resize(int(size * 1.12)),
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),  # -> [-1, 1]
        ])

    def __len__(self):
        return max(len(self.files_a), len(self.files_b))

    def __getitem__(self, index):
        a = Image.open(self.files_a[index % len(self.files_a)]).convert("RGB")
        b = Image.open(random.choice(self.files_b)).convert("RGB")  # random pairing keeps domains unpaired
        return self.transform(a), self.transform(b)


class ImagePool:
    """Buffer of past generated images. Discriminators train on a mix of new and old fakes,
    which stabilises training (Shrivastava et al., 2017)."""

    def __init__(self, size=50):
        self.size, self.images = size, []

    def query(self, batch):
        out = []
        for img in batch:
            img = img.unsqueeze(0)
            if len(self.images) < self.size:
                self.images.append(img)
                out.append(img)
            elif random.random() > 0.5:
                i = random.randrange(self.size)
                out.append(self.images[i].clone())
                self.images[i] = img
            else:
                out.append(img)
        return torch.cat(out, dim=0)


def set_requires_grad(nets, flag):
    for net in nets:
        for p in net.parameters():
            p.requires_grad = flag


# ----------------------------------------------------------------------------- training
def save_checkpoint(path, model, args):
    torch.save({"state_dict": model.state_dict(), "ngf": args.ngf, "n_blocks": args.n_blocks}, path)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    (out_dir / "samples").mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    dataset = UnpairedImageDataset(args.dir_a, args.dir_b, args.size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=len(dataset) > args.batch_size)

    g_ab = ResnetGenerator(ngf=args.ngf, n_blocks=args.n_blocks).to(device)
    g_ba = ResnetGenerator(ngf=args.ngf, n_blocks=args.n_blocks).to(device)
    d_a = PatchDiscriminator(ndf=args.ngf).to(device)
    d_b = PatchDiscriminator(ndf=args.ngf).to(device)

    g_opt = torch.optim.Adam(list(g_ab.parameters()) + list(g_ba.parameters()), lr=args.lr, betas=(0.5, 0.999))
    d_opt = torch.optim.Adam(list(d_a.parameters()) + list(d_b.parameters()), lr=args.lr, betas=(0.5, 0.999))

    # Constant LR for the first half of training, then linear decay to zero.
    half = args.epochs // 2
    decay = lambda e: 1.0 - max(0, e - half) / float(args.epochs - half + 1)
    g_sched = torch.optim.lr_scheduler.LambdaLR(g_opt, decay)
    d_sched = torch.optim.lr_scheduler.LambdaLR(d_opt, decay)

    gan_loss, l1 = nn.MSELoss(), nn.L1Loss()  # LSGAN objective + L1 for cycle/identity
    pool_a, pool_b = ImagePool(), ImagePool()

    for epoch in range(args.epochs):
        for real_a, real_b in loader:
            real_a, real_b = real_a.to(device), real_b.to(device)

            # ---- Generators ----
            set_requires_grad([d_a, d_b], False)
            g_opt.zero_grad()

            # Identity: a generator fed an image already in its target domain should change nothing.
            loss_idt = (l1(g_ba(real_a), real_a) + l1(g_ab(real_b), real_b)) * args.lambda_cycle * 0.5

            fake_b = g_ab(real_a)
            fake_a = g_ba(real_b)
            pred_fb, pred_fa = d_b(fake_b), d_a(fake_a)
            loss_gan = gan_loss(pred_fb, torch.ones_like(pred_fb)) + gan_loss(pred_fa, torch.ones_like(pred_fa))

            # Cycle consistency: A -> B -> A (and B -> A -> B) should return the original image.
            loss_cycle = (l1(g_ba(fake_b), real_a) + l1(g_ab(fake_a), real_b)) * args.lambda_cycle

            loss_g = loss_gan + loss_cycle + loss_idt
            loss_g.backward()
            g_opt.step()

            # ---- Discriminators ----
            set_requires_grad([d_a, d_b], True)
            d_opt.zero_grad()
            loss_d = 0.0
            for disc, real, fake in ((d_b, real_b, pool_b.query(fake_b.detach())),
                                     (d_a, real_a, pool_a.query(fake_a.detach()))):
                pred_real, pred_fake = disc(real), disc(fake)
                loss_d = loss_d + 0.5 * (gan_loss(pred_real, torch.ones_like(pred_real))
                                         + gan_loss(pred_fake, torch.zeros_like(pred_fake)))
            loss_d.backward()
            d_opt.step()

        g_sched.step()
        d_sched.step()
        print(f"Epoch {epoch + 1}/{args.epochs}  G: {loss_g.item():.4f} "
              f"(gan {loss_gan.item():.3f}, cycle {loss_cycle.item():.3f}, idt {loss_idt.item():.3f})  "
              f"D: {loss_d.item():.4f}")

        # Contact sheet: real A | A->B | A->B->A  /  real B | B->A | B->A->B
        with torch.no_grad():
            rec_a, rec_b = g_ba(fake_b), g_ab(fake_a)
        sheet = torch.cat([real_a, fake_b, rec_a, real_b, fake_a, rec_b], dim=0)
        save_image(sheet * 0.5 + 0.5, out_dir / "samples" / f"epoch_{epoch + 1:03d}.png", nrow=len(real_a))

        save_checkpoint(out_dir / "checkpoints" / "G_AB.pt", g_ab, args)
        save_checkpoint(out_dir / "checkpoints" / "G_BA.pt", g_ba, args)

    print(f"Saved checkpoints and samples to {out_dir}/")


# ----------------------------------------------------------------------------- inference
def translate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    name = "G_AB.pt" if args.direction == "ab" else "G_BA.pt"
    ckpt = torch.load(Path(args.checkpoint_dir) / name, map_location=device)
    generator = ResnetGenerator(ngf=ckpt["ngf"], n_blocks=ckpt["n_blocks"]).to(device)
    generator.load_state_dict(ckpt["state_dict"])
    generator.eval()

    transform = transforms.Compose([
        transforms.Resize((args.size, args.size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(args.input_dir).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    if not files:
        raise ValueError(f"No images found in {args.input_dir}")

    with torch.no_grad():
        for path in files:
            x = transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
            y = generator(x) * 0.5 + 0.5
            save_image(y, out_dir / f"{path.stem}_{args.direction}.png")
    print(f"Translated {len(files)} images ({args.direction.upper()}) into {out_dir}/")


# ----------------------------------------------------------------------------- CLI
def make_synthetic_domains(root, n=6, size=72):
    """Two toy domains (reddish noise / bluish noise) for the smoke test."""
    for name, channel in (("A", 0), ("B", 2)):
        folder = Path(root) / name
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            tensor = torch.rand(3, size, size) * 0.3
            tensor[channel] += 0.6
            Image.fromarray((tensor.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()).save(folder / f"{i}.png")
    return Path(root) / "A", Path(root) / "B"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train a CycleGAN on two unpaired image folders")
    t.add_argument("--dir-a")
    t.add_argument("--dir-b")
    t.add_argument("--out-dir", default="outputs/cyclegan")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--batch-size", type=int, default=1)
    t.add_argument("--size", type=int, default=256, help="training crop size")
    t.add_argument("--ngf", type=int, default=64, help="base number of generator/discriminator filters")
    t.add_argument("--n-blocks", type=int, default=9, help="residual blocks (9 for 256px, 6 for 128px)")
    t.add_argument("--lr", type=float, default=0.0002)
    t.add_argument("--lambda-cycle", type=float, default=10.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--smoke-test", action="store_true", help="tiny run on synthetic images")

    i = sub.add_parser("translate", help="apply a trained generator to a folder of images")
    i.add_argument("--checkpoint-dir", required=True)
    i.add_argument("--input-dir", required=True)
    i.add_argument("--output-dir", default="outputs/translated")
    i.add_argument("--direction", choices=["ab", "ba"], default="ab")
    i.add_argument("--size", type=int, default=256)

    args = parser.parse_args()
    if args.command == "train":
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if args.smoke_test:
            tmp = tempfile.mkdtemp()
            args.dir_a, args.dir_b = make_synthetic_domains(tmp)
            args.epochs, args.size, args.ngf, args.n_blocks = 2, 64, 8, 2
        elif not (args.dir_a and args.dir_b):
            parser.error("--dir-a and --dir-b are required (or use --smoke-test)")
        train(args)
    else:
        translate(args)


if __name__ == "__main__":
    main()
