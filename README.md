# RetinaAI: Deep Learning Framework for Automated Diabetic Retinopathy Grading

[![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-PyTorch%202.0%2B-ee4c2c)](https://pytorch.org/)
[![Interface](https://img.shields.io/badge/Interface-Streamlit-ff4b4b)](https://streamlit.io/)

RetinaAI is an end-to-end computer vision pipeline engineered to detect and classify Diabetic Retinopathy (DR) severity levels from digital retinal fundus photography. Leveraging a modified **ResNet50 Deep Convolutional Neural Network**, the system automates feature extraction of microaneurysms, intraretinal hemorrhages, and hard exudates to map inputs to the International Clinical Diabetic Retinopathy severity scale.

The framework addresses two critical medical imaging challenges under the hood: **Class Imbalance Optimization** via downsampled uniform subset constraints, and **Data-App Pipeline Alignment** to eliminate domain-shifting distribution errors during real-time inference.

---

## 🏗️ System Architecture & Execution Flow

1. **Dataset Ingestion:** Ingests high-resolution retinal fundus scans alongside tabular clinical labels.
2. **Deterministic Data Balancing:** Analyzes global metadata frequency distributions and builds a downsampled, multi-class dataset of uniform subset arrays to isolate the network from majority-class selection bias.
3. **Clinical Image Preprocessing:** Translates raw RGB images using targeted localized contrast adjustments and circular masking to isolate the optic disc and macular structures.
4. **Feature Extraction & Deep Learning:** Backpropagates tensors through a ResNet50 core initialized with ImageNet parameters, optimizing final fully connected dense layers to calculate multi-class cross-entropy loss functions.
5. **Decoupled Application Layer:** Serves optimized model checkpoints directly into a lightweight Streamlit interface for low-latency diagnostic assessment.

---

## 📊 Pipeline & Diagnostic Performance

The network architecture enforces explicit validation steps during model tuning to capture discrete localized lesions.

| Clinical Severity Grade | Diagnostic Label | Operational Management Protocol |
| :--- | :--- | :--- |
| **Level 0** | No DR | Routine annual dilated fundus evaluation |
| **Level 1** | Mild NPDR | Systemic risk parameter optimization; review in 12 months |
| **Level 2** | Moderate NPDR | Clinical ophthalmologist referral within 3–6 months |
| **Level 3** | Severe NPDR | Urgent specialist referral within 30 days |
| **Level 4** | Proliferative PDR | High-priority immediate emergency intervention (24–48 Hours) |

### Technical Training Configuration
* **Core Architecture:** ResNet50 (Residual Network) Backbone
* **Loss Optimization Function:** Cross-Entropy Loss
* **Optimization Algorithm:** Adam Optimizer
* **Input Resolution Vector:** Unified $224 \times 224 \times 3$ RGB spatial matrix
* **Normalization Coefficients:** Mean: `[0.485, 0.456, 0.406]`, Std Dev: `[0.229, 0.224, 0.225]`

---

## 🛠️ Project Directory Structure

```text
├── data/
│   └── raw/
│       ├── train.csv          # Patient clinical metadata manifest
│       └── train_images/      # Retinal fundus image storage directory
├── src/
│   ├── dataset.py             # Custom PyTorch Dataset mapping pipelines
│   └── train.py               # Balanced optimization loop and weight serialization
├── app.py                     # Non-cached production web interface dashboard
├── retina_resnet50.pth        # Serialized target model checkpoint weights
└── README.md                  # System infrastructure documentation
