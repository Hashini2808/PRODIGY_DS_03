# PRODIGY_DS_03

Decision tree classifier that predicts whether a bank customer
will subscribe to a term deposit.

## Files
- task03_decision_tree.py: cleaning, training, tuning, evaluation
- bank.csv: Bank Marketing sample data

## Method
- One-hot encoding of categorical features
- Dropped `duration` to avoid data leakage
- Balanced class weights and 5-fold grid search

## Run
```bash
pip install pandas scikit-learn matplotlib
python task03_decision_tree.py
```

## Results
- Accuracy: 77%
- ROC AUC: 0.71
- Subscriber recall: 48%, precision: 24%
