# Weather4cast 2025: Complementary Pollution Task - Code Submission

**Repository:** [flame-cai/w4c25_pollution](https://github.com/flame-cai/w4c25_pollution)

This is the code submission repository for the Weather4cast 2025 complementary pollution forecasting task. The implementation predicts particulate matter concentrations (PM1, PM2.5, PM10) with a 6-hour lead time using ConvLSTM, ConvGRU, and U-Net architectures.

## Overview

This repository processes CAMS (Copernicus Atmosphere Monitoring Service) data and applies sequence-to-sequence deep learning models for spatiotemporal air quality forecasting.

**Key Features:**
- Preprocessing pipeline for CAMS NetCDF data
- Multiple model architectures (ConvLSTM, ConvGRU, U-Net variants)
- Pre-trained checkpoints for immediate evaluation
- Automated evaluation with metrics (NRMSE, SSIM, MAE, bias)

## Repository Structure

```
├── preprocess.py           # CAMS data preprocessing
├── metrics.py              # Evaluation metrics (used by test scripts)
├── environment.yaml        # Conda environment specification
├── requirements.txt        # Pip dependencies
├── ConvGRU1/              # ConvGRU variant 1 (train/test scripts, checkpoints)
├── ConvGRU2/              # ConvGRU variant 2 (train/test scripts, checkpoints)
├── ConvLSTM1/             # ConvLSTM variant 1 (train/test scripts, checkpoints)
├── ConvLSTM2/             # ConvLSTM variant 2 (train/test scripts, checkpoints)
└── U-Net/                 # U-Net architecture
```

## Installation

### Option 1: Conda (Recommended)

```bash
git clone https://github.com/flame-cai/w4c25_pollution.git
cd w4c25_pollution
conda env create -f environment.yaml
conda activate pollution-forecast
```

### Option 2: Python Virtual Environment

```bash
git clone https://github.com/flame-cai/w4c25_pollution.git
cd w4c25_pollution
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Data Preparation

### 1. Obtain CAMS Data
Download daily CAMS NetCDF files (`.nc.zip` format) and place them in the `downloads/cams/` directory.

### 2. Preprocess Data
Run the preprocessing script to generate model-ready `.npz` files:

```bash
python preprocess.py
```

This creates timestamped files in the `data/` directory for the four target times (00:00, 06:00, 12:00, 18:00 UTC).

## Training

To train a model, execute the corresponding training script:

```bash
# Example: Train ConvGRU1 model
python ConvGRU1/conv_gru1_train.py
```

**Training Configuration:**
- Hyperparameters and dataset paths are defined at the top of each training script
- Modify these parameters as needed for your experiments

### Available Models
- `ConvGRU1/conv_gru1_train.py`
- `ConvGRU2/conv_gru2_train.py`
- `ConvLSTM1/convlstm1_train.py`
- `ConvLSTM2/convlstm2_train.py`
- `U-Net/unet_train.py`

## Evaluation

To evaluate a trained model and generate predictions:

```bash
# Example: Test ConvGRU1 model
python ConvGRU1/conv_gru1_test.py
```

**Evaluation Output:**
- Quantitative metrics computed using `metrics.py` (NRMSE, SSIM, MAE, bias)
- CSV summaries of model performance

## Pre-trained Checkpoints

Each model directory contains pre-trained checkpoints (e.g., `conv_gru1_pm*_6.pt`) that can be used directly for evaluation without training from scratch.

## Quick Start Example

```bash
# 1. Clone and set up environment
git clone https://github.com/flame-cai/w4c25_pollution.git
cd w4c25_pollution
conda env create -f environment.yaml
conda activate pollution-forecast

# 2. Preprocess data
python preprocess.py

# 3. Train a model
python ConvGRU1/conv_gru1_train.py

# 4. Evaluate the model
python ConvGRU1/conv_gru1_test.py
```