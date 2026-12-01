"""Build the small MNIST subset that backprop_digits.html trains on in the browser.

Download the four MNIST files once (they are not kept in the repo), e.g. from
Google's public mirror https://storage.googleapis.com/cvdf-datasets/mnist/ :

    train-images-idx3-ubyte.gz  train-labels-idx1-ubyte.gz
    t10k-images-idx3-ubyte.gz   t10k-labels-idx1-ubyte.gz

then run, with only the standard library:

    python3 tools/build_mnist_subset.py /path/to/folder/with/the/gz/files
    python3 tools/embed_mnist.py

The subset is class-balanced (300 training and 100 test digits per class, chosen
with a fixed seed). Pixels are quantised from 0-255 to 16 gray levels (0-15)
and packed two per byte, which is visually indistinguishable at 28 x 28 and
keeps the page small. MNIST is by Yann LeCun, Corinna Cortes and Christopher
Burges, CC BY-SA 3.0.
"""
import base64
import gzip
import json
import pathlib
import random
import struct
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "mnist_subset.json"
PER_CLASS = {"train": 300, "test": 100}
SEED = 7


def read_images(path):
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051 and rows == 28 and cols == 28, (magic, rows, cols)
        data = f.read()
    assert len(data) == n * 784
    return [data[i * 784:(i + 1) * 784] for i in range(n)]


def read_labels(path):
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049, magic
        data = f.read()
    assert len(data) == n
    return list(data)


def pick(labels, per_class, rng):
    by_class = {d: [i for i, l in enumerate(labels) if l == d] for d in range(10)}
    chosen = []
    for d in range(10):
        chosen += rng.sample(by_class[d], per_class)
    rng.shuffle(chosen)
    return chosen


def pack(images):
    out = bytearray()
    for img in images:
        q = [min(15, (v + 8) // 17) for v in img]
        for i in range(0, 784, 2):
            out.append((q[i] << 4) | q[i + 1])
    return base64.b64encode(bytes(out)).decode("ascii")


def main():
    raw = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    rng = random.Random(SEED)
    result = {
        "source": "MNIST (LeCun, Cortes, Burges), CC BY-SA 3.0; class-balanced subset",
        "encoding": "base64 of 4-bit pixels (0-15, value/15 gives 0..1), two per byte, high nibble first, row-major 28x28",
        "seed": SEED,
    }
    for split, prefix in (("train", "train"), ("test", "t10k")):
        imgs = read_images(raw / f"{prefix}-images-idx3-ubyte.gz")
        labs = read_labels(raw / f"{prefix}-labels-idx1-ubyte.gz")
        idx = pick(labs, PER_CLASS[split], rng)
        result[split] = {
            "n": len(idx),
            "labels": "".join(str(labs[i]) for i in idx),
            "source_index": idx,
            "pixels": pack([imgs[i] for i in idx]),
        }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(result, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(ROOT)}: {result['train']['n']} train, {result['test']['n']} test, {OUT.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
