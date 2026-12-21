# ASTRA-Score

[Perceptually Aligned Evaluation of Style Transfer](https://arxiv.org/pdf/2610.10003) · Eurographics 2027

ASTRA-Score predicts how people judge a stylised image given its content and style references. It returns three scores for **content preservation**, **style fidelity** and **overall preference**. Use `overall` for a single measure of preference. It comes from a separately trained predictor and can disagree with the other two scores.

## Score three images

Clone [this repository](https://github.com/isYangDeng/ASTRA), use Python 3.10 and run from its root

```bash
python -m pip install -r requirements.txt
python infer.py examples/content.png examples/style.png examples/stylised.png
```

Replace the paths in order with your **content reference**, **style reference** and **stylised output**. The three checkpoints in `models/` include the VGG11 weights. Inference runs offline on the CPU by default. Add `--device cuda` for a CUDA GPU.

The example is ASTRA-Data sample **330**. Gatys transfers the style of *The Great Wave off Kanagawa* to a photograph of a barn. Expected CPU predictions, rounded to eight decimal places, are

| Content | Style | Overall |
| ---: | ---: | ---: |
| 0.42081873 | 2.33765398 | 3.13533486 |

See [expected.json](examples/expected.json) for full precision. Higher scores indicate stronger predicted preference within each criterion. All three Python API and command-line outputs are multiplied by **1000** for readability. Divide by 1000 to recover the original Rank Centrality target scale. Scores can be negative. They do not represent percentages.

### Python

```python
from infer import AstraScore

model = AstraScore()
scores = model("examples/content.png", "examples/style.png", "examples/stylised.png")
print(scores["overall"])
```

Reuse the same model for multiple outputs. To compare methods on the benchmark, generate an output for each of the 72 content–style pairs. Score each output with its own references and average each criterion separately across the same 72 pairs.

## How ASTRA-Score works

1. Convert all three images to RGB, resize to 224 × 224 and apply ImageNet normalisation.
2. Extract features with frozen VGG11. Content uses spatially averaged activations from layer 14. Style uses channel means and population standard deviations from layers 1, 4, 9 and 14 (zero-based torchvision feature indices).
3. Compare the output with each reference using absolute differences and elementwise products. Add cosine similarity for content, and mean absolute and mean squared differences for style.
4. Apply the content and style regressors to their respective features. The overall regressor takes both feature vectors concatenated. Each regressor restores its target scale with `score = prediction * std + mean` using its checkpoint statistics. Multiply each restored score by 1000 for the public API and command-line output.

See [infer.py](infer.py) and equations 6–9 in the paper. The released checkpoints were trained on all 12 methods. The paper's leave-one-method-out correlations use separate held-out models.

## ASTRA-Data

The companion [Hugging Face dataset](https://huggingface.co/datasets/isYang66/ASTRA-DATA) contains 6 content photographs, 12 style references, 864 stylised outputs and 34,608 pairwise comparisons. Rank Centrality converts human choices into three global rankings. These supply the training targets for ASTRA-Score.

The dataset is optional for inference. Download its complete contents into `ASTRA-DATA/` beside `infer.py` with

```bash
python -m pip install huggingface_hub
hf download isYang66/ASTRA-DATA --repo-type dataset --local-dir ASTRA-DATA
```

See the [dataset documentation](https://huggingface.co/datasets/isYang66/ASTRA-DATA/blob/main/README.md) for image naming and the three global rankings. Each row of `scores.csv` identifies one output and its references. This example retrieves the same triplet as the quick start and compares its prediction with the human score.

```python
import csv
from pathlib import Path
from infer import AstraScore

root = Path("ASTRA-DATA")
with (root / "scores.csv").open(encoding="utf-8", newline="") as f:
    row = next(r for r in csv.DictReader(f) if r["id"] == "330")

paths = [root / "images" / row[k] for k in ("content", "style", "stylised")]
print(AstraScore()(*paths)["overall"], 1000 * float(row["overall_score"]))
```

## Low level visual attributes calculation

The [attribute implementation](low%20level%20visual%20attributes%20calculation/README.md) follows NPRgeneral, introduced by David Mould and Paul L. Rosin in [Developing and applying a benchmark for evaluating image stylization](https://doi.org/10.1016/j.cag.2017.05.025), *Computers & Graphics* 67 (2017), 58–76. It computes colourfulness, complexity, contrast, sharpness, lineness and noise, and also returns mean intensity and its standard deviation. See the folder README for the methods and optional dependencies. These attributes describe reference diversity independently of ASTRA-Score.

## Citation and credits

Yang Deng, Eleftherios Ioannou, David Mould, Steve Maddock, Paul L. Rosin and Yu-Kun Lai. *Perceptually Aligned Evaluation of Style Transfer*. [arXiv:2610.10003](https://arxiv.org/abs/2610.10003).

The example photograph is by MrClean1982 via [NPRgeneral](https://gigl.scs.carleton.ca/benchmark.html). The style reference is by Katsushika Hokusai. The optional attribute code retains the [MLV licence](low%20level%20visual%20attributes%20calculation/MLV-LICENCE.txt). No project-wide licence has been assigned.
