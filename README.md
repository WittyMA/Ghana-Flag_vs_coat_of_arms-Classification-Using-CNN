# Image Classification: Flags vs Coat of Arms

This project is a binary image classification model that distinguishes between images of **Flags** and **Coat of Arms** using TensorFlow and Keras. The dataset is structured with two directories: `flags` and `coat_of_arms`, containing image files.

---

## Project Structure

```
project/
│
├── dataset/
│   ├── ghana_flag/
│   │   └── <...>.jpg/png/jpeg
│   ├── ghana_coat_of_arms/
│       └── <...>.jpg/png/jpeg
├── model.py
├── Classification_Imaage_Model_CNN.ipynb
├── flags_vs_coatofarms_model.h5
├── requirements.txt
└── README.md
```

---

## Dataset

- **Training Set:** Contains images used to train the model.
- **Validation Set:** Contains images used to evaluate model performance.

✅ Supported image formats: PNG, JPG, JPEG  
🚫 Invalid images are skipped automatically.

---

## Data Preprocessing

- Images are resized to **128x128** pixels.
- Pixel values are normalized to the range [0, 1].
- Data augmentation techniques:
  - Random horizontal flipping
  - Random rotation (0.1 radians)
  - Random zoom (0.1x)

---

## Model Architecture

The model is a CNN built using Keras:

- Input layer: (128, 128, 3)
- Data augmentation layer
- Convolutional layers with ReLU activation and max pooling
- Flattening layer
- Dense layer with 128 neurons and dropout (50%)
- Output layer: Sigmoid activation (binary classification)

---

## Training and Validation

- The model is compiled with:
  - Optimizer: **Adam**
  - Loss function: **Binary Crossentropy**
  - Metric: **Accuracy**

- The model is trained for **10 epochs**.

---

## Output

- After training, the model is saved as:

```
flags_vs_coatofarms_model.h5
```

- Training and validation accuracy are plotted over epochs.
- Test accuracy is printed.

---

## Usage

1. Clone the repository:

```bash
$ git clone https://github.com/WittyMA/Deep_Learning_Image_Classification_Using_CNN.git
$ cd project
```

2. Install dependencies:

```bash
$ pip install -r requirements.txt
```

3. Run the training script:

```bash
$ python model.py
```

---

## Troubleshooting

✅ Unknown image format error: 
Make sure all images are PNG, JPG, or JPEG. Invalid images are skipped, and warnings are displayed.

✅ Dataset directory structure: 
Ensure your `dataset` directory contains two subdirectories: `flags` and `coat_of_arms`, each with valid image files.

---

## Author

Wisdom K. Anyizah.

---

