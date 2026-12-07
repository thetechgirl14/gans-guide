# GANs Guide: Image Generation, Style Transfer and Data Augmentation

Companion code for my article *Generative Adversarial Networks (GANs): A Comprehensive Guide*.

Three small, readable projects, one per application covered in the article:

| Folder | What it does | Framework |
|---|---|---|
| [`image_generation/`](image_generation) | The basic GAN from the article (MLP Generator + Discriminator) trained on MNIST | PyTorch and TensorFlow |
| [`style_transfer/`](style_transfer) | CycleGAN: unpaired image-to-image style transfer between two folders of images | PyTorch |
| [`data_augmentation/`](data_augmentation) | Conditional GAN that generates labelled samples, plus an experiment testing whether they help a classifier | PyTorch |

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate

pip install -r requirements.txt                 # PyTorch projects
pip install -r requirements-tensorflow.txt      # only if you want the TensorFlow GAN
```

Everything runs on CPU. A GPU is picked up automatically by the PyTorch scripts and is strongly recommended for CycleGAN. Note that native Windows TensorFlow is CPU-only (use WSL2 for TensorFlow on GPU).

## 1. Image generation

```bash
cd image_generation
python pytorch_gan.py --epochs 20
python tensorflow_gan.py --epochs 20
```

MNIST downloads automatically. A grid of generated digits is saved to `outputs/` after every epoch, so you can watch the Generator improve, along with the final generator weights.

**A note on the TensorFlow version.** The TensorFlow script trains with an explicit `tf.GradientTape` loop rather than the older `discriminator.trainable = False` + `gan.compile(...)` pattern. In current Keras (Keras 3), freezing a discriminator that is shared between two compiled models silently stops it from training. Computing each network's gradients explicitly works the same on every version.

## 2. Style transfer (CycleGAN)

CycleGAN needs no paired examples. Put images from one domain in a folder (e.g. photos) and images from the other in a second folder (e.g. paintings); a few hundred of each is a reasonable start.

```bash
cd style_transfer

# train (checkpoints and sample sheets go to outputs/cyclegan/)
python cyclegan.py train --dir-a data/photos --dir-b data/paintings --epochs 50

# photos -> paintings (use --direction ba for the reverse)
python cyclegan.py translate --checkpoint-dir outputs/cyclegan/checkpoints \
    --input-dir data/photos --output-dir outputs/translated --direction ab
```

Each sample sheet shows real A, A→B, and A→B→A on top, and real B, B→A, B→A→B below. The cycle (A→B→A) should come back looking like the original, and that is what keeps the translation from drifting. For small images (128px), use `--size 128 --n-blocks 6`.

## 3. Data augmentation

```bash
cd data_augmentation

# train a class-conditional GAN on MNIST, then generate 500 labelled samples per digit
python cgan.py train --epochs 30
python cgan.py generate --weights outputs/cgan/generator.pt --per-class 500

# experiment: does synthetic data help a classifier trained on a small real set?
python evaluate_augmentation.py --n-real 500 --gan-epochs 200 --per-class 500
```

`evaluate_augmentation.py` trains the cGAN **only on the small real subset**, so the synthetic data brings no outside information, then compares a classifier trained on real data alone against one trained on real + synthetic data, both scored on the full MNIST test set. The outcome depends on the subset size, how long the GAN trains and the seed, so treat it as an experiment rather than a guaranteed gain.

## Quick check that everything works

Every script has a `--smoke-test` flag that runs a few steps on random data without downloading anything:

```bash
python image_generation/pytorch_gan.py --smoke-test
python image_generation/tensorflow_gan.py --smoke-test
python style_transfer/cyclegan.py train --smoke-test
python data_augmentation/cgan.py train --smoke-test
python data_augmentation/evaluate_augmentation.py --smoke-test
```

## Evaluating your GANs

The article covers Inception Score, FID and Precision/Recall. The simplest way to compute FID on your generated images is the [`pytorch-fid`](https://github.com/mseitzer/pytorch-fid) package:

```bash
pip install pytorch-fid
python -m pytorch_fid path/to/real_images path/to/generated_images
```

Lower FID is better. For a meaningful score, use thousands of images per set.

## Tested with

Python 3.13, PyTorch 2.15, torchvision 0.29, TensorFlow 2.22 (CPU), on Linux.

## License

MIT, see [LICENSE](LICENSE).
