# Cassava Leaf Disease Classification

> A GPU-accelerated deep learning solution for classifying cassava leaf diseases using a custom CNN architecture built from scratch.

[![Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://www.kaggle.com/code/invalizare/cassava-gpu)

## 📋 Overview

This project implements a complete pipeline for the **Cassava Leaf Disease Classification** competition on Kaggle. It uses a custom Convolutional Neural Network (CNN) architecture built from scratch with PyTorch, achieving ~80% cross-validation accuracy.

### Key Features
- 🧠 **Custom CNN Architecture** - Built from scratch with residual blocks (No pre-trained models)
- 🔄 **K-Fold Cross-Validation** - 5-fold training for robust performance
- 🎯 **Advanced Training Techniques** - Mixup augmentation, Label Smoothing, Gradient Accumulation
- 🚀 **GPU Acceleration** - Optimized for CUDA with Automatic Mixed Precision (AMP)
- 🔬 **Test Time Augmentation (TTA)** - Ensembling predictions with multiple augmentations

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| **Average CV Accuracy** | 80.68% ± 0.71% |
| **Best Fold Accuracy** | 81.46% |
| **Number of Classes** | 5 |
| **Image Size** | 384×384 |

### Model Architecture
- Input: 3×384×384 RGB images
- Custom residual blocks with skip connections
- Batch Normalization and ReLU activations
- Global Average Pooling + Dropout (0.5)
- 5-class classification head

---

## 🗂️ Dataset

The model is trained on the [Cassava Leaf Disease Classification](https://www.kaggle.com/competitions/cassava-leaf-disease-classification) dataset:

- **Training samples**: 15,000+ images
- **Test samples**: ~15,000 images  
- **Classes**: 5 diseases affecting cassava plants
- **Image format**: JPG
- **Classes**:
  - 0: Cassava Mosaic Disease (CMD)
  - 1: Cassava Brown Streak Disease (CBSD)
  - 2: Cassava Green Mite (CGM)
  - 3: Cassava Mealybug (CMB)
  - 4: Healthy

---

## 🏗️ Project Structure

```
cassava-gpu/
├── cassava-gpu.ipynb          # Main Jupyter Notebook
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── cassava_fold{X}_best.pth   # Trained model checkpoints (5 folds)
├── submission.csv             # Submission file for Kaggle
└── LICENSE                    # MIT License
```

---

## ⚙️ Configuration

The project is highly configurable through the `Config` class:

```python
class Config:
    # Model
    IMG_SIZE = 384
    N_CLASSES = 5
    
    # Training
    N_FOLDS = 5
    N_EPOCHS = 15
    BATCH_SIZE = 16
    ACCUMULATION_STEPS = 2
    
    # Optimizer
    LR = 1e-3
    WEIGHT_DECAY = 1e-4
    SCHEDULER = "cosine"
    
    # Augmentation
    MIXUP_ALPHA = 0.2
    LABEL_SMOOTHING = 0.1
    
    # Hardware
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    USE_AMP = True  # Mixed precision training
```

---

## 🚀 Getting Started

### Prerequisites

```bash
Python >= 3.8
CUDA-capable GPU (recommended)
```

### Installation

1. **Clone the repository**

```bash
git clone https://github.com/yourusername/cassava-gpu.git
cd cassava-gpu
```

2. **Install dependencies**

```bash
pip install -r requirements.txt
```

3. **Download the dataset** (if running locally)

```bash
# From Kaggle or use the Kaggle API
kaggle competitions download -c cassava-leaf-disease-classification
```

### Running the Notebook

The notebook is designed to run in **two modes**:

#### 1. Training Mode

```python
# In the notebook, set:
cfg.MODE = "train"
```
This will:
- Load the dataset
- Perform 5-fold cross-validation
- Save the best model for each fold
- Display training metrics

#### 2. Inference Mode

```python
# After training, set:
cfg.MODE = "inference"
```
This will:
- Load all 5 trained models
- Perform TTA (Test Time Augmentation)
- Create an ensemble prediction
- Generate `submission.csv`

---

## 🔬 Data Augmentation

The pipeline uses **Albumentations** for comprehensive data augmentation:

| Augmentation | Description | Probability |
|--------------|-------------|-------------|
| RandomResizedCrop | Random crop and resize | 100% |
| HorizontalFlip | Mirror horizontally | 50% |
| VerticalFlip | Mirror vertically | 50% |
| ShiftScaleRotate | Random affine transforms | 50% |
| HueSaturationValue | Color jittering | 50% |
| RandomBrightnessContrast | Lighting variations | 50% |
| CoarseDropout | Cutout regularization | 50% |

### Test Time Augmentation (TTA)
- Original image
- Horizontal flip
- Vertical flip
- 15° rotation

---

## 🧠 Model Architecture

### CassavaNet - Custom CNN

```python
Input (3×384×384)
    ↓
ConvBlock (3→64, 7×7, stride=2)
    ↓
MaxPool (3×3, stride=2)
    ↓
Residual Block ×2 (64→64)
    ↓
Residual Block ×2 (64→128, stride=2)
    ↓
Residual Block ×2 (128→256, stride=2)
    ↓
Residual Block ×2 (256→512, stride=2)
    ↓
AdaptiveAvgPool (1×1)
    ↓
Dropout (0.5)
    ↓
Linear (512→5)
    ↓
Output (5 classes)
```

### Residual Block Structure
```python
Input → ConvBlock → Conv2D + BN → Add → ReLU
                    ↑
                    └── Skip Connection ──┘
```

---

## 📈 Training Pipeline

### Techniques Used

1. **Mixup Augmentation** (`alpha=0.2`)
   - Creates virtual training examples by linearly interpolating pairs of images and labels
   - Improves generalization and robustness

2. **Label Smoothing** (`epsilon=0.1`)
   - Prevents overconfidence in predictions
   - Encourages better generalization

3. **Gradient Accumulation** (`steps=2`)
   - Simulates larger batch sizes on limited GPU memory
   - Effective batch size = 16 × 2 = 32

4. **Cosine Annealing Scheduler**
   - Smoothly decreases learning rate over epochs
   - Better convergence than step decay

5. **Automatic Mixed Precision (AMP)**
   - Faster training and lower memory usage
   - Uses `torch.cuda.amp`

6. **Early Stopping**
   - Saves best model based on validation accuracy

### Loss Function
- **CrossEntropyLoss** with label smoothing

### Optimizer
- **AdamW** with weight decay (`1e-4`)

---

## 📊 Results

### Cross-Validation Results

| Fold | Best Accuracy | Loss |
|------|---------------|------|
| 1 | 80.72% | 0.7997 |
| 2 | 80.77% | 0.8068 |
| 3 | 81.11% | 0.7898 |
| 4 | 79.35% | 0.8115 |
| 5 | 81.46% | 0.7759 |

### Summary
- **Average Validation Accuracy**: 80.68%
- **Standard Deviation**: 0.71%

### Submission Format
```csv
image_id,label
2133131488.jpg,0
...
```

---

## 🛠️ Dependencies

```txt
torch>=1.9.0
torchvision>=0.10.0
numpy>=1.19.0
pandas>=1.1.0
Pillow>=8.0.0
scikit-learn>=0.24.0
albumentations>=1.0.0
tqdm>=4.50.0
```

---

## 💻 Hardware Requirements

- **Training**: NVIDIA GPU with ≥8GB VRAM (Tesla T4, RTX 2080, etc.)
- **Inference**: CPU or GPU
- **Memory**: ≥16GB RAM

### Training Time
- **GPU (Tesla T4)**: ~2-3 minutes per epoch × 15 epochs × 5 folds = ~2.5-3.5 hours total
- **CPU**: Significantly slower, not recommended

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgements

- [Kaggle](https://www.kaggle.com/) for hosting the competition and providing the dataset
- [PyTorch](https://pytorch.org/) for the deep learning framework
- [Albumentations](https://albumentations.ai/) for data augmentation
- The Cassava Leaf Disease Classification competition community

---

## 📧 Contact

For questions or suggestions, please open an issue on GitHub or reach out via Kaggle.

---

## 📖 Citation

If you use this code in your research, please cite:

```bibtex
@misc{cassava-gpu,
  author = {Alireza Babazadeh Zarei},
  title = {Cassava Leaf Disease Classification with Custom CNN},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/yourusername/cassava-gpu}
}
```

---

## 🔮 Future Improvements

- [ ] Experiment with deeper architectures
- [ ] Implement mixup with CutMix
- [ ] Add more TTA strategies
- [ ] Hyperparameter optimization
- [ ] Model distillation for faster inference
- [ ] Web app deployment

---

**⭐ Don't forget to star the repository if you find it useful!**