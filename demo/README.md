---
title: Breast tumours on ultrasound
emoji: 🩻
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: My BSc thesis from 2022, now in your browser
---

**Originally my BSc engineering thesis project (2022).** The models are from that time; the code was modernised in 2026.

Two neural networks read a breast ultrasound image. One outlines the tumour, the other says whether the image is normal, benign or malignant.

They run in your browser with ONNX Runtime Web, so the image is not sent anywhere.

**This is a student research project, not a medical device.** Do not use it for diagnosis, and do not open images that show patient data.

Code, results and limits: [RAUNet_Implementation](https://github.com/JacobChojnacki/RAUNet_Implementation). The example images come from the [Dataset of breast ultrasound images](https://doi.org/10.1016/j.dib.2019.104863) (Al-Dhabyani et al., 2020).
