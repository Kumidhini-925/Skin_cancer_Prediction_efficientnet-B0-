# Skin Cancer Prediction Using EfficientNet-B0 and VGG16

A deep learning project that classifies skin lesion images as **benign** or **malignant**. It combines features from two pre-trained networks, EfficientNet-B0 and VGG16, using TensorFlow and Keras in Google Colab.

> **Note:** This is a learning project. It is not a medical tool and must not be used for diagnosis.

## Results

Measured on 660 test images (360 benign, 300 malignant):

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| Benign | 0.83 | 0.89 | 0.86 |
| Malignant | 0.86 | 0.79 | 0.82 |

**Overall accuracy: 84%**

## Dataset

Images come from the ISIC (International Skin Imaging Collaboration) Archive.

| Split | Images |
|---|---|
| Train | 2,637 |
| Test | 660 |

The dataset is not included in this repository. The notebook expects this folder layout in Google Drive:

```
MyDrive/isic_dataset/
├── train/
│   ├── benign/
│   └── malignant/
└── test/
    ├── benign/
    └── malignant/
```

## How it works

1. **Preprocessing:** images are resized to 224 × 224 and pixel values are scaled to 0–1.
2. **Augmentation (training images only):** rotation, zoom, shear and horizontal flips.
3. **Feature extraction:** EfficientNet-B0 and VGG16, both pre-trained on ImageNet, with their layers frozen.
4. **Feature fusion:** global average pooling on each network, then the two outputs are joined.
5. **Classification:** dense layers (1024 and 128 units), dropout of 0.5, and one sigmoid output.
6. **Training:** 20 epochs with the Adam optimizer and binary cross-entropy loss.

## Tech stack

Python, TensorFlow/Keras, Scikit-learn, NumPy, Pandas, Matplotlib, Seaborn, Google Colab (GPU)

## How to run

1. Open `Efficientnet_ipynb.ipynb` in Google Colab.
2. Select a GPU: **Runtime → Change runtime type → GPU**.
3. Put the dataset in Google Drive using the folder layout above.
4. Run all the cells in order.

## Limitations

- The model missed about 21% of malignant images in the test set.
- The test set was also used as validation data during training, so accuracy on new images may be lower.
- It separates only benign and malignant images, not specific skin diseases.
