# Advanced Algorithms ROC-AUC Demo

This project demonstrates how to compute and plot the ROC curve and calculate the ROC-AUC metric for binary classification tasks using Python. It is designed for educational use.

## Features
- Compute ROC curve (FPR, TPR) and ROC-AUC
- Plot ROC curve using matplotlib
- Demo with synthetic data

## File Structure
- `src/main.py`: Main entry point
- `src/MetricHandler.py`: Contains ROC-AUC computation and plotting functions
- `src/Modelhandler.py`, `src/PreProcess.py`: Model and preprocessing utilities

## Usage
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the demo:
   ```bash
   python src/MetricHandler.py
   ```
   This will print the AUC value and save a ROC curve plot as `roc_curve.png`.

## Requirements
See `requirements.txt` for required packages.

## License
MIT License
