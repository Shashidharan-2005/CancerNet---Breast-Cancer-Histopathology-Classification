# CancerNet - Breast Cancer Histopathology Classification

This project implements a Convolutional Neural Network (CNN) called CancerNet to classify breast cancer histopathology images as benign or malignant.

## Contents
- CancerNet_Breast_Cancer_Classification_Project.py : Full training & evaluation script
- CancerNet_Breast_Cancer_Classification_Project.ipynb : Jupyter notebook (same content)
- splits/ : Train/Val/Test CSV splits (generated after running the script)
- requirements.txt : Dependencies required to run the project
- project_answers.json : Auto-generated answers to project prompt questions (generated after training)
- training_curves.png : Loss & Accuracy curves during training (generated after training)
- confusion_matrix.png : Confusion matrix on test set (generated after training)
- best_cancernet.h5 : Best model saved during training (generated after training)
- cancernet_final.h5 : Final trained model (generated after training)

## How to Run
1. Install requirements:
   ```bash
   pip install -r output_model/requirements.txt
   ```
2. Run the script (Jupyter Notebook recommended) or directly as Python:
   ```bash
   python CancerNet_Breast_Cancer_Classification_Project.py
   ```
3. The dataset will be downloaded automatically via kagglehub.

## Notes
- Dataset: IDC Regular (Breast Histopathology Images) from Kaggle.
- Requires ~3GB free disk space.
- Adjust EPOCHS in the script to control training length.
