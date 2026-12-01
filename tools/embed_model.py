"""Copy model/letters_cnn.json into cnn_letter_b.html.

The page is a single self-contained file, so the trained weights live inside it
in <script type="application/json" id="model-json">...</script>. Run this after
retraining:

    python3 tools/embed_model.py

Only the standard library is needed. The model's "check" block is kept so the
page can compare its own preprocessing and forward pass with the Python ones
and report the differences in document.body.dataset.selftest.
"""
import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
PAGE = ROOT / "cnn_letter_b.html"
MODEL = ROOT / "model" / "letters_cnn.json"


def main() -> None:
    model = json.loads(MODEL.read_text())
    blob = json.dumps(model, separators=(",", ":"))
    if "</" in blob:
        raise SystemExit("model JSON contains '</', which would end the script tag")
    html = PAGE.read_text()
    pattern = re.compile(r'(<script type="application/json" id="model-json">)(.*?)(</script>)', re.S)
    new, n = pattern.subn(lambda m: m.group(1) + blob + m.group(3), html, count=1)
    if n != 1:
        raise SystemExit("model-json script block not found in the page")
    PAGE.write_text(new)
    print(f"embedded {len(blob):,} bytes of model JSON into {PAGE.name}")


if __name__ == "__main__":
    main()
