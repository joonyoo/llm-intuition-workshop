"""Copy data/mnist_subset.json into backprop_digits.html.

The page is a single self-contained file, so the digits live inside it in
<script type="application/json" id="mnist-json">...</script>. Run after
tools/build_mnist_subset.py:

    python3 tools/embed_mnist.py

Only the standard library is needed. The per-digit source indices are dropped
from the embedded copy to save space; they stay in data/mnist_subset.json.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "backprop_digits.html"
DATA = ROOT / "data" / "mnist_subset.json"


def main() -> None:
    data = json.loads(DATA.read_text())
    for split in ("train", "test"):
        data[split].pop("source_index", None)
    blob = json.dumps(data, separators=(",", ":"))
    if "</" in blob:
        raise SystemExit("data JSON contains '</', which would end the script tag")
    html = PAGE.read_text()
    pattern = re.compile(r'(<script type="application/json" id="mnist-json">)(.*?)(</script>)', re.S)
    new, n = pattern.subn(lambda m: m.group(1) + blob + m.group(3), html, count=1)
    if n != 1:
        raise SystemExit("mnist-json script block not found in the page")
    PAGE.write_text(new)
    print(f"embedded {len(blob):,} bytes of MNIST data into {PAGE.name}")


if __name__ == "__main__":
    main()
