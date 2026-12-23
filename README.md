# Breast tumours on ultrasound

[![CI](https://github.com/JacobChojnacki/RAUNet_Implementation/actions/workflows/ci.yml/badge.svg)](https://github.com/JacobChojnacki/RAUNet_Implementation/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12+-257de0)
![PyTorch Lightning](https://img.shields.io/badge/PyTorch-Lightning-6a4ce2)
[![MIT license](https://img.shields.io/badge/license-MIT-666666)](LICENSE)

Two neural networks that read a breast ultrasound image. One **outlines the tumour**, the other says whether the image is **normal, benign or malignant**.

> **Originally my BSc engineering thesis project (2022).** The models are from that time; the code was modernised in 2026.

![Animation: the network looks at an ultrasound image, outlines the tumour and names the class, for four images](docs/demo.gif)

**[Try the demo in your browser](https://huggingface.co/spaces/jacobchojnacki/breast-ultrasound)**, with the example images or your own. Images stay on your computer.

*Real results of the published networks on four test images of the classifier. The last one is a mistake: the outline is right, but a malignant tumour is called benign. The outlining network may have seen these images in training.*

> This is a student research project, not a medical device. Do not use it for diagnosis, and do not open images that show patient data.

## Results

| Task | Tested on | Score |
| --- | --- | --- |
| Normal, benign or malignant | 46 test images without copies in the training set | **accuracy 84.8%** (95% CI 74 to 93), kappa 0.75, AUROC 0.95 |
| Outline the tumour | validation images from 2022 | **IoU 0.753**, probably somewhat too high |

![Six ultrasound images with the outline drawn by radiologists, the outline from the network and a map of its attention](reports/segmentation/examples.png)

*Good, typical and poor results, chosen by rank and not by hand: the 90th, 50th and 10th percentile of Dice in each class. They come from the whole dataset, so most of these images were also used for training.*

**Repeated images.** The dataset contains many scans more than once, as [Pawłowska et al. (2023)](https://doi.org/10.1016/j.dib.2023.109247) showed. The networks were trained in 2022 on a random split, before this was known, so some test images had a copy in the training set. For the classifier, that was 32 of 78 images. They are left out of the score above; with them, the accuracy was 89.7%. For the outlines, the split was not saved, so the score cannot be corrected. In a random split of this size, about 4 in 10 test images have such a copy.

The new code finds the copies and removes them before it splits the data, and a test checks this.

<details>
<summary><b>More about the numbers</b></summary>

<br>

![Confusion matrix and ROC curves of the classifier on 46 test images](reports/classification/summary.png)

*The classifier on the 46 test images without copies.*

![Loss and IoU during training](reports/segmentation/learning_curves.png)

*Training of the segmentation network, from the original logs of December 2022.*

![Dice of each image with a tumour](reports/segmentation/dice.png)

*Dice of each image with a tumour in the whole dataset, training images included. Most outlines are close to the radiologists', but in some images the network misses the tumour completely.*

- **IoU 0.753** is the best validation epoch of the best of four training runs, which also makes it optimistic.
- The classifier's split had a fixed seed, so it can be repeated. On all 78 images this code gives exactly the original accuracy. Both scores are in [`metrics.json`](reports/classification/metrics.json).
- The 2022 code had no third, separate set, so the test images may also have been used to choose the best version of the classifier.
- All scores are in [`reports`](reports), with one row per image in `predictions.csv`.

</details>

## How it works

![The network: an encoder, a decoder and attention gates between them](docs/architecture.svg)

The segmentation network is a U-Net with three additions:

- **Residual blocks** add a shortcut around each pair of convolutions, which makes a deep network easier to train.
- **Dilated convolutions** in the deeper layers see a wider area, so a large tumour fits into view.
- **Attention gates** ([Oktay et al., 2018](https://arxiv.org/abs/1804.03999)) decide which places of the image are passed on. The small maps in the drawing are real outputs for this image.

The name follows [RAUNet by Ni et al. (2019)](https://arxiv.org/abs/1909.10360), which joined residual learning and attention for surgical instruments. This network is not a copy of theirs: the blocks and the gates are different. The classifier reuses the encoder, with two parallel first blocks for fine and wide details.

## Try it

You need [uv](https://docs.astral.sh/uv/getting-started/installation/). The trained networks are in the repository.

```bash
git clone https://github.com/JacobChojnacki/RAUNet_Implementation.git
cd RAUNet_Implementation
uv sync
uv run raunet-predict path/to/ultrasound.png --output result.png
```

This prints the probability of each class and saves the image with the outline.

The code of the [demo](demo) is here too. To run it on your own machine:

```bash
uv run scripts/export_onnx.py
python -m http.server --directory demo
```

Then go to http://localhost:8000.

## Data

[Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863) (Al-Dhabyani et al., 2020): 780 images of 600 patients, with outlines. Download it from [Kaggle](https://www.kaggle.com/datasets/aryashah2k/breast-ultrasound-images-dataset):

```bash
curl -L -o busi.zip https://www.kaggle.com/api/v1/datasets/download/aryashah2k/breast-ultrasound-images-dataset
unzip busi.zip -d data
```

182 images are copies or near-copies of others, and 8 groups of copies carry two different labels. After cleaning, 590 images are left.

## Train and evaluate

```bash
uv run raunet fit --config configs/segmentation.yaml     # or configs/classification.yaml
uv run raunet-report runs/segmentation/version_0/weights.pt \
    --history runs/segmentation/version_0/metrics.csv --output reports/new
```

Everything in a config can be changed from the command line. For example, `--data.fold 1` trains on another fold of the 5-fold cross-validation, and `--model.init_args.model.init_args.attention false` removes the attention gates. Several weights files, one for each fold, give one pooled report.

The published networks were trained in 2022 with TensorFlow and [converted](scripts/convert_keras_weights.py) to PyTorch. On all 780 images, both versions give the same outlines and the same classes. They have not been trained again with the new code.

## Project structure

```
configs/              one file for each experiment
src/raunet/
  data/               reading images, finding copies, splitting, augmentation
  models/             the networks and their blocks
  tasks/              what to optimise and measure (Lightning modules)
  evaluation/         scores with confidence intervals, figures, reports
  losses.py  weights.py  predict.py  cli.py
demo/                 the web page, which runs the networks with ONNX Runtime Web
scripts/              conversion of the weights, export for the demo, the animation
weights/              trained networks and the original training history
reports/              scores and figures of the published networks
tests/                unit tests, a full training run on synthetic images,
                      and a comparison with the TensorFlow networks
```

```bash
uv run pytest                          # tests
uv run ruff check && uv run mypy       # style and types
uv run pre-commit install              # the same checks before each commit
```

## References

- Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A. [Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863). *Data in Brief*, 2020.
- Pawłowska A., Karwat P., Żołek N. [Letter to the Editor. Re: "Dataset of breast ultrasound images"](https://doi.org/10.1016/j.dib.2023.109247). *Data in Brief*, 2023.
- Oktay O. et al. [Attention U-Net: Learning Where to Look for the Pancreas](https://arxiv.org/abs/1804.03999). 2018.
- Ni Z.-L. et al. [RAUNet: Residual Attention U-Net for Semantic Segmentation of Cataract Surgical Instruments](https://arxiv.org/abs/1909.10360). 2019.

The code is under the [MIT license](LICENSE). The ultrasound images in the figures come from the dataset above.
