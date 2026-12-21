# Low level visual attributes calculation

This Python implementation ports the MATLAB and C routines supplied with [NPRgeneral](https://gigl.scs.carleton.ca/benchmark.html). Cite David Mould and Paul L. Rosin, [Developing and applying a benchmark for evaluating image stylization](https://doi.org/10.1016/j.cag.2017.05.025), *Computers & Graphics* 67 (2017), 58–76.

The six attributes used in ASTRA's reference diversity analysis are

| Attribute | Calculation in `features.py` |
| --- | --- |
| Colourfulness | Opponent-colour differences, combining their standard deviations and means |
| Complexity | Quality-50 JPEG reconstruction error weighted by compressed bytes per pixel |
| Contrast | Global Contrast Factor over nine image scales |
| Sharpness | Maximum Local Variation (MLV), with the released rank weighting |
| Lineness | Suppressed Laplacian-of-Gaussian responses at scales 2 and 4 |
| Noise | A convolution-based estimate using a second-difference kernel |

The function also returns mean grey intensity and its standard deviation. Values are returned in their original units. There is no additional normalisation or ×1000 scaling for these attributes.

`calculate(path, size=512)` applies EXIF orientation, converts to RGB and resizes the longest side to 512 pixels with Lanczos interpolation. The implementation retains the supplied routines' parameters and historical behaviour, documented in the source comments. JPEG-derived complexity can depend on the Pillow/JPEG version.

Install NumPy, SciPy and Pillow to use this optional code. From this folder, call

```python
from features import calculate

attributes = calculate("../examples/content.png")
print(attributes)
```

The [MLV licence](MLV-LICENCE.txt) retains Khosro Bahrami's copyright and redistribution conditions. The NPRgeneral citation does not confer an additional licence on third-party components. These attributes characterise images independently of ASTRA-Score.
