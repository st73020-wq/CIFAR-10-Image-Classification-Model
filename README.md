# CIFAR-10-Image-Classification-Model

An end-to-end deep learning project for multi-class image classification using **PyTorch**, **transfer learning**, and a pretrained **ResNet-18** model.

The project covers stratified dataset splitting, a custom PyTorch `Dataset`, image preprocessing and augmentation, partial fine-tuning, controlled hyperparameter experiments, early stopping, and held-out test-set evaluation. The final documented training run achieved **93.38% test accuracy** and a **0.93 macro F1-score** on 5,000 CIFAR-10 images.

> **Data Availability & Academic Integrity:**
> The raw CIFAR-10 dataset used in this project was provided exclusively through Western Governors University (WGU) coursework. In accordance with the applicable coursework restrictions, this repository does not include the raw dataset (`cifar-10/`), generated split files (`processed_data/`), or trained model checkpoints (`experiments/`). Only the project source files are included.

---

## Project Structure
### Repository Files
```
├── model.py                   # Image transforms, CIFAR10Dataset, and ResNet-18 builder
├── training.ipynb             # Full training, hyperparameter tuning, and evaluation notebook
└── README.md                  # Project documentation
```

### Local Runtime Directories
The notebook expects the dataset to be available locally and creates or uses the following directories during execution:
```
├── cifar-10/                  # Local dataset directory (excluded per WGU policy)
│   ├── train/                 # Training images (<id>.png)
│   └── trainLabels.csv        # Image IDs and ground-truth class labels
├── processed_data/            # Generated at runtime: stratified split indices and labels
│   └── task3_processed_data.npz
└── experiments/               # Generated at runtime: saved model checkpoints
    ├── lr1e-3_best.pth
    ├── lr1e-4_best.pth
    └── lr1e-4_reduced_colorjitter_best.pth
```

---

## Dataset & Preprocessing
### 1. Dataset Overview & Splitting
The project uses 50,000 labeled images from the CIFAR-10 dataset across 10 balanced object categories: `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`.

To ensure reproducible and unbiased evaluation (`SEED = 42`), the dataset is partitioned using stratified sampling to preserve class proportions across all subsets:

| Split | Ratio | Sample Count | Purpose |
| :--- | :--- | :--- | :--- |
| **Training Set** | 80% | 40,000 | Model parameter updates with data augmentation |
| **Validation Set** | 10% | 5,000 | Hyperparameter selection & early stopping |
| **Test Set** | 10% | 5,000 | Held-out final performance evaluation |

### 2. Image Transformations (`model.py`)
Because the pretrained ResNet-18 model expects 224 × 224 RGB inputs normalized to ImageNet statistics, the following pipelines are applied:
* **Training Transforms (`train_transforms`):**
  - `RandomCrop(32, padding=4)`
  - `Resize((224, 224))`
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomRotation(10)`
  - `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)`
  - `ToTensor()` & `Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])`
* **Validation / Test Transforms (`eval_transforms`):**
  - Deterministic `Resize((224, 224))`, `ToTensor()`, and ImageNet normalization without random augmentations.
 
---

## Model Architecture
The classifier (`build_resnet18` in `model.py`) leverages a ResNet-18 model initialized with `ResNet18_Weights.IMAGENET1K_V1` weights:
1. **Frozen Early Layers (`conv1`, `bn1`, `layer1`–`layer3`):** Their pretrained parameters have `requires_grad=False` and are not updated through gradient-based optimization.
2. **Fine-Tuned High-Level Block (`layer4`):** Unfrozen to adapt high-level semantic features to CIFAR-10 objects.
3. **Custom Classification Head (`fc`):** Replaces the original 1,000-class fully connected layer with `nn.Linear(512, 10)`.

| Parameter Category | Count | Percentage |
| :--- | :--- | :--- |
| **Total Parameters** | 11,181,642 | 100.0% |
| **Trainable Parameters (`layer4` + `fc`)** | 8,398,858 | 75.1% |
| **Non-Trainable Parameters (Frozen)** | 2,782,784 | 24.9% |

---

## Hyperparameter Tuning & Training
### Training Configuration
* **Loss Function:** `nn.CrossEntropyLoss()`
* **Optimizer:** `torch.optim.Adam` (updating trainable parameters only)
* **Batch Size:** 64
* **Max Epochs & Early Stopping:** Up to 15 epochs with `patience = 2` monitoring validation accuracy

### Controlled Experiments
Three controlled experiments were conducted to evaluate the impact of learning rate and `ColorJitter` intensity:

| Experiment | Learning Rate | ColorJitter (`B / C / S / H`) | Best Val Accuracy | Test Accuracy | Macro F1 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Baseline** | `0.0010` | `0.4 / 0.4 / 0.4 / 0.20` | 92.92% | 92.42% | 0.92 |
| **2. Lower Learning Rate** | `0.0001` | `0.4 / 0.4 / 0.4 / 0.20` | 94.44% | 93.68% | 0.94 |
| **3. Reduced ColorJitter (Selected)** | `0.0001` | `0.2 / 0.2 / 0.2 / 0.05` | 93.44% | 93.38% | 0.93 |

The lower-learning-rate experiment recorded the highest validation accuracy and test accuracy among the three configurations. The reduced-ColorJitter configuration is the final training run documented in the notebook and is the configuration implemented by the committed `model.py`; it should not be interpreted as the top-scoring experiment in the comparison table.

For this final documented run, validation accuracy reached **93.44% at epoch 9**, with a training loss of `0.1554` and validation loss of `0.2030`. Early stopping was triggered at epoch 11 after two consecutive epochs without an improvement over the best validation accuracy.

---

## Evaluation Results
Evaluated on the held-out test set of 5,000 images, the saved checkpoint (`lr1e-4_reduced_colorjitter_best.pth`) achieved an overall **Test Accuracy of 93.38%** (4,669 / 5,000 correct predictions).

### Per-Class Classification Report
| Class | Precision | Recall | F1-Score | Support |
| :--- | :--- | :--- | :--- | :--- |
| **airplane** | 0.94 | 0.94 | 0.94 | 500 |
| **automobile** | 0.98 | 0.95 | 0.97 | 500 |
| **bird** | 0.91 | 0.92 | 0.92 | 500 |
| **cat** | 0.90 | 0.84 | 0.87 | 500 |
| **deer** | 0.95 | 0.91 | 0.93 | 500 |
| **dog** | 0.87 | 0.91 | 0.89 | 500 |
| **frog** | 0.93 | 0.97 | 0.95 | 500 |
| **horse** | 0.95 | 0.96 | 0.95 | 500 |
| **ship** | 0.96 | 0.96 | 0.96 | 500 |
| **truck** | 0.95 | 0.97 | 0.96 | 500 |
| **Accuracy** |  |  | **0.93** | **5,000** |
| **Macro Avg** | **0.93** | **0.93** | **0.93** | **5,000** |
| **Weighted Avg** | **0.93** | **0.93** | **0.93** | **5,000** |

### Confusion Matrix and Error Analysis
The confusion matrix shows that the most notable errors occurred between visually similar categories:
* **Cat / dog:** 41 cat images were classified as dogs, and 28 dog images were classified as cats.
* **Automobile / truck:** 19 automobile images were classified as trucks, while 7 truck images were classified as automobiles.
The model performed particularly well on `automobile` (F1: 0.97), `ship` (F1: 0.96), `truck` (F1: 0.96), `frog` (F1: 0.95), and `horse` (F1: 0.95). The cat class had the lowest recall (0.84) and F1-score (0.87) in the reported classification results.

## Project Takeaways
- Built a reproducible, stratified train/validation/test split for a 50,000-image dataset.
- Implemented a custom PyTorch `Dataset` and separate training and evaluation transforms.
- Applied transfer learning with a pretrained ResNet-18, fine-tuning `layer4` and a task-specific classification head.
- Compared learning rates and augmentation strengths through controlled experiments.
- Used validation accuracy for checkpointing and early stopping.
- Evaluated class-level performance using precision, recall, F1-score, and a confusion matrix.

The final documented training run achieved **93.38% test accuracy** and a **0.93 macro F1-score**, with the confusion matrix identifying cat/dog and automobile/truck classification as notable areas of error.
