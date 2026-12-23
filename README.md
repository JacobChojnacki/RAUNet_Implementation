# Breast tumours on ultrasound

Two models from my BSc thesis. One outlines a tumour on an ultrasound image. The other says whether the image shows a benign tumour, a malignant one or none. Both use a [Residual Attention U-Net](https://arxiv.org/abs/1909.10360), written in TensorFlow.

## Results on held-out images

- Classification: 89.7% accuracy, Cohen's kappa 0.83
- Segmentation: 75.3% IoU (overlap with the outline drawn by radiologists)

This is a student research project, not a medical device.

<p align="center">
  <img src="results/Classification_model/Results_1.png" alt="Six ultrasound images, each with the outline drawn by radiologists, the outline from the model and a heat map of where the model looked" width="600" />
</p>

Examples from the whole dataset. Left to right: ultrasound image, outline drawn by radiologists, outline from the model, heat map of where the model looked (Grad-CAM).

## Data

Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A., [Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863), Data in Brief, 2020. 780 images from 600 patients. The images are not included here, but can be downloaded from [Kaggle](https://www.kaggle.com/aryashah2k/breast-ultrasound-images-dataset).

## Installation

```bash
conda create --name raunet python=3.10
conda activate raunet
pip install -e ".[jupyter]"
```

Put the images in `.data`, in the folders `benign`, `malignant` and `normal`, and open `notebooks/results.ipynb`. The trained models are in `model`.

## License

[MIT](LICENSE)
