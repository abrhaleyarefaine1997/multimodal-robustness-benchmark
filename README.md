# Robust Multimodal Representation Learning Under Corruption and Modality Failure

This repository implements a reproducible experimental framework for investigating the robustness of deep neural representations under input corruption, sensor degradation, and modality failure.

The project explores how different architectures respond when the assumptions of clean and fully available data are violated. The current implementation focuses on image classification and multimodal fusion experiments using the EuroSAT dataset, with extensions for robustness evaluation and representation analysis.

---

## Research Motivation

Machine learning models are typically trained and evaluated on clean datasets. In real-world environments, however, data is frequently affected by:

* sensor noise
* environmental corruption
* missing modalities
* distribution shifts
* incomplete observations

Understanding how learned representations behave under such conditions is important for building reliable AI systems in remote sensing, healthcare, robotics, and multimodal perception.

This project investigates:

* classification performance under corruption
* robustness degradation caused by noisy inputs
* effects of modality dropout
* representation stability across perturbations
* architectural differences between CNNs, Transformers, and fusion models

---

## Implemented Models

### Single-Modal Models

* ResNet18
* Vision Transformer (ViT)

### Multimodal Models

* Gated Fusion Network

### Planned Extensions

* Graph Neural Networks
* Contrastive multimodal learning
* Self-supervised pretraining
* Uncertainty-aware robustness evaluation

---

## Robustness Framework

The framework supports controlled perturbation experiments through:

* sensor degradation
* image corruption
* modality dropout
* clean versus degraded evaluation pipelines

Performance is measured using:

* Accuracy
* Precision
* Recall
* F1 Score
* Robustness Gap

---

## Project Architecture

src/
├── data/
├── models/
├── training/
├── robustness/
├── evaluation/
├── utils/

experiments/
scripts/
configs/

outputs/
└── results/
└── <experiment_name>/
└── <run_id>/

Each experiment automatically stores:

* model checkpoints
* training history
* evaluation metrics
* configuration snapshots
* generated visualizations

---

## Reproducibility

All experiments are configuration-driven through:

configs/config.yaml

This includes:

* dataset configuration
* model selection
* optimizer settings
* training hyperparameters
* robustness settings

Random seeds are fixed to ensure reproducible runs.

---

## Example Results

Current benchmark experiments on EuroSAT show:

| Model              | Validation Accuracy |
| ------------------ | ------------------- |
| ResNet18           | 72.2%               |
| Vision Transformer | 66.8%               |
| Gated Fusion       | 52.7%               |

These results establish baseline performance for future robustness and multimodal studies.

---

## Research Applications

This framework is intended for:

* Robust Machine Learning
* Representation Learning
* Remote Sensing Analysis
* Multimodal Learning
* AI Reliability Research

---

## Future Work

* Cross-modal contrastive learning
* Self-supervised representation learning
* Real multimodal satellite datasets
* Graph-based multimodal reasoning
* Distribution shift analysis
* Uncertainty estimation under corruption

---

## Author

Abrhaley

MSc Student
Warsaw University of Technology

Research Interests

* Robust Machine Learning
* Multimodal Representation Learning
* Representation Robustness
* AI under Distribution Shift
* Trustworthy Machine Learning
