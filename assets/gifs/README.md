# Convolution GIFs (letter B, black and white)

Animated GIFs that teach convolution on a tiny black-and-white letter B. They are
B-letter counterparts to the animations in Pinecone's CNN article, redrawn in
grayscale only, for the workshop slides and the interactive page.

All seven are 960×540, loop forever, and come from one seeded script:
[`tools/make_cnn_gifs.py`](../../tools/make_cnn_gifs.py).

| GIF | What it shows | Parallels | Frames / length / size |
|---|---|---|---|
| `b_conv_3d.gif` | 3D view. The 7×7 B lies flat, and the 5×5 feature map floats above it. A 3×3 window (vertical-stroke filter) moves in raster order, dashed lines join its 4 corners to the output cell, and each value appears in its cell. A filter inset sits top left. | Pinecone `cnn-4` (isometric sliding window) | 52 / 19.3 s / 308 KB |
| `b_multiply_sum.gif` | Patch ⊙ filter → 9 products (revealed cell by cell) → `sum = …` → the value drops into a 5×5 output grid. Three positions: spine (5), empty middle (0), bowl's right edge (3). The map then fills in. | Pinecone static figure: element-wise multiply, then sum | 50 / 22.7 s / 176 KB |
| `b_filter_size.gif` | Two rows on the same B. A 2×2 filter `[[-1,1],[-1,1]]` gives a 6×6 map. A 3×3 vertical filter gives a 5×5 map. | Pinecone `cnn-5` (filter size) | 38 / 21.6 s / 145 KB |
| `b_stride.gif` | Stride 1 gives a 5×5 map. Stride 2 gives a 3×3 map: the window jumps 2 cells, and a dashed ghost marks where it was. | Pinecone `cnn-6` (stride) | 27 / 17.4 s / 113 KB |
| `b_padding.gif` | Arrows push out and a ring of zeros appears (7×7 → 9×9). Then the horizontal filter runs with no padding (5×5) and with padding = 1 (7×7). Without padding the window can't centre on an edge pixel (shown dashed), so the top and bottom bars are lost. | Pinecone `cnn-8` (padding), extended | 57 / 33.6 s / 277 KB |
| `b_pooling.gif` | 2×2 window, stride 2, 6×6 → 3×3. Max pooling (top) circles the winning cells. Average pooling (bottom) gives 1-decimal values. | Pinecone static figure: max vs average pooling | 56 / 18.5 s / 177 KB |
| `b_pixels_to_numbers.gif` | A drawn B on a 280×280 canvas is cropped, scaled and centred, then shown as a 28×28 grid. A 7×7 close-up shows its values to 2 decimals. Ends on "To the computer, a picture is 784 numbers between 0 and 1." | MNIST-style intro (no Pinecone counterpart) | 12 / 12.6 s / 119 KB |

## Conventions

- **Pixels.** Pixels are MNIST-style: 1 = white stroke, 0 = black background.
- **Convolution.** Convolution is cross-correlation (no kernel flip), the same as the web page.
  - Vertical stroke: `[[-1,2,-1],[-1,2,-1],[-1,2,-1]]`
  - Horizontal stroke: `[[-1,-1,-1],[2,2,2],[-1,-1,-1]]`
- **Gray for computed values.** Computed values are drawn as gray with the number on top: `gray = 255·(v − lo)/(hi − lo)`, clamped. The ranges are:
  - 3×3 stroke filters: −6…6
  - 2×2 filter, weights and products: −2…2
  - Pooling: 0…6

  Numbers are black on light cells and white on dark ones.
- **Current cell.** The cell being computed has a thick black outline with a thin white core.
- **Pooling input.** The pooling input is the ReLU of the padded vertical-filter 7×7 map, cropped to its top-left 6×6. The first choice was the ReLU of the 2×2-filter 6×6 map, but 28 of its 36 values are ≤ 0.
- **The 28×28 B.** The 28×28 B follows the page's preprocessing, the same steps as `tools/train_letters_cnn.py`. It matches `model/letters_cnn.json` → `check.default_b_input` within 2e-4.

## Regenerate

From the repo root (system `python3` with Pillow; numpy isn't needed):

```sh
python3 tools/make_cnn_gifs.py                   # all seven
python3 tools/make_cnn_gifs.py padding pooling   # only those whose key matches
python3 tools/make_cnn_gifs.py --frames /tmp/f   # also dump 4 PNG frames per GIF
```

The script asserts that the vertical filter on the 7×7 B gives rows of `[5, -2, 0, -1, 3]`. After saving, it decodes each GIF and checks every frame against what was drawn. It uses macOS system fonts: Helvetica Neue, Menlo, and Arial Unicode for → and ⊙.
