# EEG Sleep Disorder Classification

A hybrid PyTorch model for seven-class EEG classification. A 1D convolutional branch learns from the EEG signal and a second branch processes handcrafted features, including multifractal detrended fluctuation analysis (MF-DFA). The archived experiment compares a single model with a seven-model ensemble.

[Run the project](#run-the-project) · [Input data format](data/README.md) · [Results and evaluation notes](results/README.md)

## Archived experiment results

| Metric | Single model | Seven-model ensemble |
| --- | ---: | ---: |
| Accuracy | 45.33% | 83.54% |
| Balanced accuracy | 45.33% | 83.54% |
| Macro F1 | 44.64% | 83.41% |

**Evaluation status.** These are recorded outputs from the original experiment. The ensemble split can overlap with its evaluation set, and feature scaling and resampling occur before the main split. The scores are preliminary and should be rerun with a held-out subject split before being used as evidence of generalization.

![Confusion matrices from the archived single-model and ensemble runs](results/figures/confusion_matrices.png)

## Run the project

1. Create a Python virtual environment and install the dependencies.

   ```bash
   python -m venv .venv
   ```

   On Windows PowerShell, run `.\.venv\Scripts\Activate.ps1`. On macOS or Linux, run `source .venv/bin/activate`. Then install the dependencies.

   ```bash
   python -m pip install -r requirements.txt
   ```

2. Put the seven prepared, headerless EEG CSV files in `data/`. Use the [filename and row format guide](data/README.md). This repository contains no input EEG recordings or raw-to-CSV preprocessing pipeline.

3. Run from the repository root, or open the [Jupyter notebook](notebooks/eeg_sleep_disorder_classification.ipynb).

   ```bash
   python -X utf8 src/train.py --data-dir data --output-dir runs/eeg-experiment
   ```

New training outputs are written under `runs/`. The archived experiment used CUDA. The script detects CUDA availability and can select CPU, but the training environment and hardware used for the original run were not recreated for this release.

## Repository layout

| Location | Contents |
| --- | --- |
| [`src/train.py`](src/train.py) | Training, feature extraction, evaluation and plotting |
| [`notebooks/`](notebooks/) | Jupyter walkthrough that calls the same training script |
| [`data/`](data/) | Input schema and dataset preparation notes |
| [`results/`](results/) | Archived metrics, confusion matrices, figures and training histories |
| [`requirements.txt`](requirements.txt) | Python package dependencies |
