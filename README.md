<p align="center"><img src="docs/icon.png" width="96" alt="StackView icon"></p>

# StackView

A small, fast viewer for microscope image stacks written by [HAL-4000](https://github.com/ZhuangLab/storm-control)
(`.dax` and `.zarr`), TIFF stacks and decoded MERFISH output. It does the few things a day at the
microscope needs (open an image stack, split it into channels and z, set brightness and contrast, step
through fields of view and rounds) without the wait, and stays responsive on slow network shares.
Its hyperstacks and Brightness & Contrast follow [ImageJ](https://imagej.net/ij/)
([Schneider et al. 2012](https://doi.org/10.1038/nmeth.2089)) and [Fiji](https://fiji.sc)
([Schindelin et al. 2012](https://doi.org/10.1038/nmeth.2019)), and its MERFISH transcript view
follows Xingjie Pan's [MERFISHViewerXP](https://github.com/xingjiepan/MERFISHViewerXP).

![StackView showing a MERFISH run (made-up data)](docs/screenshot.png)

## What it does

- **Opens** `.dax` (+ `.inf`), zarr v2/v3 stores, `.tif` stacks and MERlin output folders, from a
  local disk or a network share. Reads happen in the background; the window never waits for a share.
- **Hyperstacks** like ImageJ's Stack to Hyperstack. The channel / z layout is read from HAL's
  settings file when there is one, or guessed from the pixel values.
- **Brightness & Contrast** that behaves like ImageJ 1.54p (Auto, Reset, Set, per channel), with a
  histogram that hot pixels do not squash.
- **Channels dock**: tick the channels to draw; composite, single colour or grey.
- **Files dock** that understands experiments (a folder of rounds such as `H1C2`, `H2C3`): step to
  the next field of view, or to the same field of view in the next round, with the display kept.
- **Drag and drop** an image stack, a round, an experiment or a project folder; the Files dock moves to the
  level that fits.
- **Side by side**: a second image stack beside the first, sharing z, channels, contrast, zoom and pan.
- **Box**: drag a box to set the contrast from its pixels and zoom in around it.
- **Measure** a distance in pixels with a right-drag.
- **MERFISH** (optional, View > MERFISH Genes): decoded transcripts drawn over the mosaic image,
  coloured by gene, with a Genes dock to choose genes and colours, FOV outlines, cell boundaries and
  click-to-identify. Modelled on [MERFISHViewerXP](https://github.com/xingjiepan/MERFISHViewerXP).
- **Remote control** from the command line (`stackctl open | goto | next | contrast | genes |
  snapshot ...`), so scripts or an assistant can drive the window you are looking at.

## Install

StackView is a Python package run from its folder (Windows; Python 3.12 or later).

```
conda create -n stackview python=3.12
conda activate stackview
pip install numpy "zarr>=3" numcodecs PySide6 tifffile
git clone https://github.com/williamfli/Stackview.git
```

## Run

```
cd Stackview
python -m stackview [stack.dax | stack.zarr | stack.tif | folder]
```

or double-click `run_stackview.bat` (it expects the conda env at
`%USERPROFILE%\miniconda3\envs\stackview`; edit the `SV_PY` line otherwise). You can also drop an
image stack onto the bat file or onto the window.

To have `stackctl find` resolve loose words ("FOV 9 of H11C12 in project X") to an image stack, list the
folders that hold your projects in `%APPDATA%\StackView\settings.json`:

```json
{ "find_roots": ["\\\\server\\share"] }
```

## Keys

| Key | Action |
| --- | --- |
| Mouse wheel / middle-drag | zoom / pan |
| Drag | box: contrast from its pixels, zoom in around it |
| Double-click, Ctrl+0 | fit the image to the window |
| Ctrl+. / Ctrl+, | next / previous field of view |
| Ctrl+Shift+. / Ctrl+Shift+, | the same field of view in the next / previous round |
| Right-drag (or Shift+drag) | measure a distance |
| Right-click | menu: Measure Tool, Fit to Window, Rotate |
| Ctrl+G | MERFISH genes on / off |

## Documentation

- [docs/MANUAL.md](docs/MANUAL.md): everything in detail: opening and loading, the docks, presets,
  MERFISH, remote control (`stackctl`), and the layout of the code.

## Tests

```
pip install pytest
python -m pytest tests
```

The suite takes about ten minutes (slow shares are simulated; nothing outside the repo is needed).
`tests/data` holds small crops of HAL image stacks used as fixtures.
