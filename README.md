# Smart Waste Classification

An AI-powered waste classification system using Deep Learning, PyTorch, Transfer Learning, and Streamlit to classify waste into 12 categories and promote sustainable waste management.

## Project Status

- v1: MobileNetV2 + ANN and Streamlit deployment
- v2: Five-model training framework
- v3: Advanced model evaluation and performance comparison (released)
- v4: Multi-model Streamlit integration (implemented and locally tested; release pending)

## Live Application

[Launch Smart Waste Classification](https://smart-waste-classification-phsdnkhb57ugb8x2lepbt2.streamlit.app/)

The previously verified cloud deployment uses MobileNetV2 with an ANN classification head. The v4 application supports all five trained models locally. Cloud deployment and automatic remote checkpoint downloading still require verification.

## 1. Project Objectives

- Automatically classify waste using deep learning.
- Compare multiple neural network architectures.
- Evaluate classification accuracy, precision, recall, and F1-score.
- Analyze inference speed, model size, and computational complexity.
- Provide waste disposal and recycling recommendations.
- Develop an accessible AI-powered waste management application.

## 2. Technologies Used

| Category | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Computer Vision | Torchvision |
| Web Application | Streamlit |
| Data Analysis | Pandas, NumPy |
| Model Evaluation | Scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Image Processing | Pillow |
| Development Environment | PyCharm |
| Version Control | Git and GitHub |
| GPU Acceleration | NVIDIA CUDA |

## 3. Dataset

Dataset: [Garbage Classification - Kaggle](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

| Dataset Property | Value |
|---|---:|
| Total Images | 15,515 |
| Training Images | 12,412 |
| Validation Images | 3,103 |
| Waste Categories | 12 |
| Training Split | 80% |
| Validation Split | 20% |
| Input Image Size | 224 x 224 |
| Random Seed | 42 |

### Waste Categories

| Category | Images |
|---|---:|
| Battery | 945 |
| Biological | 985 |
| Brown Glass | 607 |
| Cardboard | 891 |
| Clothes | 5,325 |
| Green Glass | 629 |
| Metal | 769 |
| Paper | 1,050 |
| Plastic | 865 |
| Shoes | 1,977 |
| Trash | 697 |
| White Glass | 775 |
| **Total** | **15,515** |

### Dataset Distribution

![Waste Distribution](static/charts/waste_distribution.png)

### Dataset Directory

Download and extract the dataset into the following structure:

```text
data/garbage/
    battery/
    biological/
    brown-glass/
    cardboard/
    clothes/
    green-glass/
    metal/
    paper/
    plastic/
    shoes/
    trash/
    white-glass/
```

Each class folder must contain its corresponding images.

The dataset is not included in the GitHub repository and must be downloaded separately.

## 4. Deep Learning Architectures

### 4.1 ANN - MobileNetV2 + MLP

A hybrid transfer learning architecture combining MobileNetV2 feature extraction with an Artificial Neural Network classification head.

Classification head:

```text
MobileNetV2 Feature Extractor
            |
      1280 Features
            |
       Dropout 0.3
            |
    Fully Connected 512
            |
           ReLU
            |
       Dropout 0.3
            |
    Fully Connected 12
            |
        Prediction
```

### 4.2 Convolutional Neural Network (CNN)

A custom CNN trained as a baseline model using convolutional layers, batch normalization, ReLU activation, pooling, dropout, and a fully connected classification layer.

### 4.3 ResNet18

A pretrained residual neural network adapted to classify 12 waste categories.

### 4.4 EfficientNet-B0

A pretrained architecture designed to balance model efficiency and classification performance.

### 4.5 ConvNeXt-Tiny

A modern convolutional neural network adapted through transfer learning for waste classification.

## 5. Model Evaluation Results

All five saved models were evaluated using the same validation data loader containing 3,103 images.

### Classification Performance

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
|---|---:|---:|---:|---:|
| MobileNetV2 + ANN | **96.36%** | 94.80% | **94.99%** | 94.84% |
| CNN | 65.74% | 61.23% | 57.44% | 57.12% |
| ResNet18 | 94.88% | 92.89% | 93.36% | 93.03% |
| EfficientNet-B0 | 95.36% | 93.36% | 94.14% | 93.70% |
| ConvNeXt-Tiny | 96.26% | **95.21%** | 94.68% | **94.85%** |

### Computational Performance

| Model | Inference Time (ms/image) | Parameters | Checkpoint Size (MiB) |
|---|---:|---:|---:|
| MobileNetV2 + ANN | 8.512 | 2,885,900 | 11.25 |
| CNN | **2.883** | **392,460** | **1.51** |
| ResNet18 | 3.927 | 11,182,668 | 42.73 |
| EfficientNet-B0 | 12.029 | 4,022,920 | 15.63 |
| ConvNeXt-Tiny | 9.048 | 27,829,356 | 106.23 |

### Evaluation Environment

- GPU: NVIDIA GeForce GTX 1650
- GPU Memory: 4 GB
- Framework: PyTorch
- Device: CUDA
- Evaluation Batch Size: 2
- Validation Images: 3,103
- Number of Classes: 12

Inference time represents average model forward-pass time per image at batch size 2. It excludes image preprocessing, data loading, and transfer to the GPU.

### Performance Summary

- Highest validation accuracy: MobileNetV2 + ANN
- Highest macro precision: ConvNeXt-Tiny
- Highest macro recall: MobileNetV2 + ANN
- Highest macro F1-score: ConvNeXt-Tiny
- Fastest measured inference: CNN
- Smallest checkpoint: CNN
- Recommended default deployment model: MobileNetV2 + ANN

MobileNetV2 + ANN provides a strong balance between classification accuracy, model size, and inference performance.

## 6. Performance Visualizations

### Classification Metrics Comparison

![Performance Comparison](outputs/evaluation/performance_comparison.png)

### Inference Time Comparison

![Inference Comparison](outputs/evaluation/inference_comparison.png)

### Model Size Comparison

![Model Size Comparison](outputs/evaluation/model_size_comparison.png)

### Parameter Comparison

![Parameter Comparison](outputs/evaluation/parameter_comparison.png)

## 7. Confusion Matrices

### MobileNetV2 + ANN

![ANN Confusion Matrix](outputs/evaluation/ANN/confusion_matrix.png)

### CNN

![CNN Confusion Matrix](outputs/evaluation/CNN/confusion_matrix.png)

### ResNet18

![ResNet18 Confusion Matrix](outputs/evaluation/ResNet18/confusion_matrix.png)

### EfficientNet-B0

![EfficientNet Confusion Matrix](outputs/evaluation/EfficientNet-B0/confusion_matrix.png)

### ConvNeXt-Tiny

![ConvNeXt Confusion Matrix](outputs/evaluation/ConvNeXt-Tiny/confusion_matrix.png)

## 8. Project Structure

```text
Smart_Waste_Classification/
|
|-- data/
|   `-- garbage/
|
|-- models/
|   |-- architectures/
|   |   |-- __init__.py
|   |   |-- cnn_model.py
|   |   |-- resnet_model.py
|   |   |-- efficientnet_model.py
|   |   `-- convnext_model.py
|   |
|   |-- checkpoints/
|   |   |-- cnn.pth
|   |   |-- resnet18.pth
|   |   |-- efficientnet_b0.pth
|   |   `-- convnext_tiny.pth
|   |
|   `-- waste_classifier.pth
|
|-- outputs/
|   |-- cnn/
|   |-- resnet18/
|   |-- efficientnet_b0/
|   |-- convnext_tiny/
|   `-- evaluation/
|
|-- static/
|   |-- charts/
|   |   `-- waste_distribution.png
|   `-- style.css
|
|-- templates/
|   |-- index.html
|   `-- Waste_Explore.html
|
|-- app.py
|-- model_loader.py
|-- load_data.py
|-- train.py
|-- train_multi.py
|-- evaluate_models.py
|-- Waste_Explore.py
|-- requirements.txt
|-- README.md
`-- .gitignore
```

The structure above represents the local project after downloading the dataset and all required model checkpoints.

## 9. Installation and Setup

### Requirements

- Python 3.10 or 3.11 recommended
- Git
- PyCharm or another Python IDE
- Internet connection for initial setup
- NVIDIA CUDA-compatible GPU recommended for training

### Clone Repository

```bash
git clone https://github.com/SasiGowthu/Smart-Waste-Classification.git
cd Smart-Waste-Classification
```

### Create Virtual Environment

```powershell
python -m venv .venv
```

### Activate Virtual Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, use:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Select `.venv` as the Python interpreter in PyCharm.

For GPU acceleration, install a CUDA-compatible PyTorch build using the instructions at https://pytorch.org/get-started/locally/.

### Verify CUDA

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## 10. Pretrained Model Checkpoints

The repository includes the following trained inference checkpoints:

- MobileNetV2 + ANN
- CNN
- ResNet18
- EfficientNet-B0

The ConvNeXt-Tiny checkpoint exceeds GitHub's regular 100 MiB file limit and is distributed as a GitHub Release asset.

The v4 Streamlit application automatically downloads the checkpoint when ConvNeXt-Tiny is selected for classification and the local checkpoint is missing. Downloads are saved through a temporary file and checked for the expected file size (111,385,595 bytes) and SHA256 hash before being installed. Existing local checkpoints are reused.

Expected SHA256:

```text
2103945c7a0f46da03d62e84de977e8697d56e2b7784ca15f0ea6525ddae548a
```

For offline use or standalone evaluation, download it manually from:

[ConvNeXt-Tiny Checkpoint - v2 Release](https://github.com/SasiGowthu/Smart-Waste-Classification/releases/download/v2/convnext_tiny.pth)

Place the downloaded file at:

```text
models/checkpoints/convnext_tiny.pth
```

Training-resume checkpoints, model backups, and datasets are excluded from version control.

## 11. Model Training

Training is optional when using the existing pretrained checkpoints.

Back up existing checkpoints before starting a new training run.

### Train MobileNetV2 + ANN

```powershell
python train.py --epochs 5 --batch_size 8
```

### Train CNN

```powershell
python train_multi.py --model cnn --epochs 5 --batch_size 8
```

### Train ResNet18

```powershell
python train_multi.py --model resnet18 --epochs 5 --batch_size 8
```

### Train EfficientNet-B0

```powershell
python train_multi.py --model efficientnet_b0 --epochs 5 --batch_size 4
```

### Train ConvNeXt-Tiny

```powershell
python train_multi.py --model convnext_tiny --epochs 5 --batch_size 2
```

The multi-model training framework saves the best inference checkpoint, latest training checkpoint, epoch history, accuracy graph, and loss graph.

Existing checkpoint files must be backed up and moved before starting fresh multi-model training.

### Resume Interrupted Training

```powershell
python train_multi.py --model convnext_tiny --epochs 5 --batch_size 2 --resume
```

Resume requires a compatible latest training checkpoint and the original batch size.

The epochs argument represents the total target number of epochs, not additional epochs.

Older inference-only checkpoints cannot be used for full optimizer-state recovery.

## 12. Evaluate All Models

Ensure that the dataset and all five model checkpoints are available.

Run:

```powershell
python evaluate_models.py
```

The evaluation framework generates:

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Class-wise classification reports
- Confusion matrices
- Inference time
- Parameter counts
- Checkpoint size
- Combined model comparison charts

Evaluation results are saved in:

```text
outputs/evaluation/
```

### Evaluation Reports

- [Model Comparison CSV](outputs/evaluation/model_comparison.csv)
- [Model Comparison JSON](outputs/evaluation/model_comparison.json)
- [ANN Classification Report](outputs/evaluation/ANN/classification_report.csv)
- [CNN Classification Report](outputs/evaluation/CNN/classification_report.csv)
- [ResNet18 Classification Report](outputs/evaluation/ResNet18/classification_report.csv)
- [EfficientNet Classification Report](outputs/evaluation/EfficientNet-B0/classification_report.csv)
- [ConvNeXt Classification Report](outputs/evaluation/ConvNeXt-Tiny/classification_report.csv)

The evaluation process does not retrain or modify the model checkpoints.

## 13. Run the Streamlit Application

```powershell
python -m streamlit run app.py
```

Open:

http://localhost:8501

### Application Features

- Waste image upload
- Camera-based classification
- Top-three predictions
- Prediction confidence
- Waste disposal recommendations
- Model-specific classification history and CSV export
- Selection of any of the five trained models
- Selected-model validation accuracy, parameter count and checkpoint size
- Model name displayed in classification results
- Interactive About Model page with architecture details and evaluation metrics
- Analytics dashboard
- Recycling guide
- Project information

MobileNetV2 + ANN remains the default model. Models are loaded on demand, using CUDA when available and CPU otherwise. Prediction history is stored in the current Streamlit session. No retraining or dataset download is required for inference with the saved checkpoints.

### Local Verification

```powershell
python -m py_compile app.py model_loader.py
python model_loader.py
```

All five checkpoints successfully loaded and completed a forward pass on CUDA, with input size 224 x 224 and output shape `[1, 12]`. All five models also generated predictions through the local Streamlit interface. The local ConvNeXt checkpoint SHA256 check passed. These smoke tests verify execution, not classification accuracy on an independent test set. Remote downloading and cloud runtime compatibility remain to be verified.

## 14. Troubleshooting

| Problem | Solution |
|---|---|
| Missing Python packages | Run `python -m pip install -r requirements.txt` |
| Dataset not found | Verify the `data/garbage/` directory |
| No images found | Check the class folder structure |
| CUDA unavailable | Verify NVIDIA drivers and CUDA-compatible PyTorch |
| CUDA out of memory | Reduce training batch size |
| ConvNeXt checkpoint missing | Classify with ConvNeXt to trigger automatic download, or manually download the v2 release asset |
| ConvNeXt download verification fails | Check the network connection and verify the release asset against the expected size and SHA256 |
| Existing checkpoint detected | Back up and move existing checkpoints before fresh training |
| Pretrained weights fail to download | Check the internet connection |
| Resume checkpoint missing | Start fresh training or restore a compatible latest checkpoint |

## 15. Evaluation Limitations

- Results represent validation performance, not independent test-set performance.
- The best checkpoints were selected using validation accuracy.
- Duplicate or near-duplicate images may produce optimistic validation results.
- Dataset classes are imbalanced.
- Macro averaging gives equal importance to each class.
- Inference timings depend on hardware, batch size, and runtime conditions.
- The ANN model is a hybrid MobileNetV2 + MLP architecture, not a standalone fully connected neural network.
- Prediction confidence does not guarantee correctness.
- Unrelated images may receive incorrect waste labels because the classifier predicts among its 12 supported categories.

Future evaluation should include duplicate removal, an independent test dataset, and real-world waste images.

## 16. Version History and Development Roadmap

| Version | Description | Status |
|---|---|---|
| v1 | MobileNetV2 + ANN and Streamlit deployment | Released |
| v2 | Five-model training framework | Released |
| v3 | Advanced model evaluation and comparison | Released |
| v4 | Multi-model Streamlit integration | Implemented and locally tested; release pending |
| v5 | FastAPI backend | Planned |
| v6 | React + TypeScript frontend | Planned |
| v7 | Full-stack integration | Planned |
| v8 | Full-stack deployment | Planned |

### GitHub Releases

- [v1 - ANN and Streamlit](https://github.com/SasiGowthu/Smart-Waste-Classification/releases/tag/v1)
- [v2 - Five-Model Training Framework](https://github.com/SasiGowthu/Smart-Waste-Classification/releases/tag/v2)
- [v3 - Advanced Model Evaluation](https://github.com/SasiGowthu/Smart-Waste-Classification/releases/tag/v3)

## 17. Future Enhancements

- Advanced side-by-side model comparison in the web application
- Improved custom CNN architecture
- FastAPI REST API
- React, TypeScript, Vite, and Tailwind CSS frontend
- Real-time waste classification
- Independent test-set evaluation
- Explainable AI using Grad-CAM
- Model optimization for edge devices
- Full-stack cloud deployment

## 18. Suggested Academic Report Chapters

1. Abstract
2. Introduction
3. Problem Statement and Objectives
4. Literature Review
5. Dataset Description and Preprocessing
6. Deep Learning Architectures and Methodology
7. System Design and Implementation
8. Model Evaluation and Comparative Analysis
9. Results and Discussion
10. Conclusion and Future Scope
11. References

## 19. References

- [PyTorch](https://pytorch.org/)
- [Torchvision](https://pytorch.org/vision/)
- [Streamlit](https://streamlit.io/)
- [Scikit-learn](https://scikit-learn.org/)
- [Garbage Classification Dataset](https://www.kaggle.com/datasets/mostafaabla/garbage-classification)

## Author

**Sasi Gowthu**

GitHub: [SasiGowthu](https://github.com/SasiGowthu)

## Project Purpose

This project was developed for academic and educational purposes to demonstrate the application of artificial intelligence and deep learning in sustainable waste management.
