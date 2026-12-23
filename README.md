# Fraud Detection with Machine Learning

Comparing logistic regression and random forest for detecting fraudulent e-commerce transactions on a synthetic, highly imbalanced dataset.

This project was originally done as pair work for the Machine Learning course at Aalto University. The code and report have since been revised, and the results come from a rerun of the corrected code.

## Contents

- `Fraud_Detection_Report.pdf`: full report covering the methods, results and discussion
- `fraud_detection.ipynb`: code, output and plots

## Data

[Fraudulent E-Commerce Transactions](https://www.kaggle.com/datasets/shriyashjagtap/fraudulent-e-commerce-transactions) by Shriyash Jagtap on Kaggle. It has 1,472,952 synthetic transactions, about 5% of them fraudulent. The dataset is not included in this repository.

## Method

- Added a feature for whether the shipping and billing addresses match
- One-hot encoded the categorical features and standardized the numerical ones
- Split the data 70/15/15 into training, validation and test sets
- Trained both models with scikit-learn, using the default 0.5 decision threshold

## Results

Test set results. Precision, recall and F1-score are for the fraudulent class.

| Model | Precision | Recall | F1-score | Test error |
|---|---|---|---|---|
| Logistic regression | 0.89 | 0.12 | 0.21 | 0.0449 |
| Random forest | 0.74 | 0.16 | 0.27 | 0.0446 |

Random forest was chosen for its higher F1-score. For comparison, labeling every transaction as legitimate would give a test error of about 0.050, so accuracy says little here.

## Limitations

- Both models miss most fraud: even random forest catches only about 16% of it.
- The data is synthetic, so the results may not carry over to real transactions.
- Real-world fraud is much rarer than 5%, which would lower the precision of both models considerably.
- Hyperparameters, class weights and decision thresholds were not tuned.

## Running the notebook

1. Install the dependencies:
   ```
   pip install numpy pandas seaborn matplotlib scikit-learn jupyter
   ```
2. Download `Fraudulent_E-Commerce_Transaction_Data.csv` from Kaggle, rename it to `Data.csv` and place it next to the notebook.
3. Open `fraud_detection.ipynb` and run it. Training on the full dataset can take several minutes.