# Task-03: Predict whether a bank customer will subscribe to a term deposit
# Upload bank.csv (Prodigy Task 3 folder) to Colab before running

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

# 1. Load the Prodigy sample file (separator is detected automatically)
df = pd.read_csv("bank.csv", sep=None, engine="python")
X = df.drop(columns=["y"])
y = (df["y"] == "yes").astype(int)

# 2. Clean
# 'duration' is only known after the call ends, so using it leaks the answer
X = X.drop(columns=["duration"], errors="ignore")
cat_cols = X.select_dtypes(exclude="number").columns.tolist()
X[cat_cols] = X[cat_cols].fillna("unknown")

print("Shape:", X.shape)
print("Share who subscribed:", round(y.mean(), 3))

# 3. Split, keeping the same yes/no ratio in both parts
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# 4. Encode text columns and build the model
prep = ColumnTransformer(
    [("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
    remainder="passthrough")

model = Pipeline([
    ("prep", prep),
    ("tree", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
])

# 5. Tune to limit overfitting
grid = GridSearchCV(
    model,
    {"tree__max_depth": [3, 5, 7, 10],
     "tree__min_samples_leaf": [20, 50, 100]},
    scoring="roc_auc", cv=5, n_jobs=-1)
grid.fit(X_train, y_train)
best = grid.best_estimator_

# 6. Evaluate
pred = best.predict(X_test)
proba = best.predict_proba(X_test)[:, 1]
print("Best settings:", grid.best_params_)
print(classification_report(y_test, pred, target_names=["no", "yes"]))
print("ROC AUC:", round(roc_auc_score(y_test, proba), 3))

ConfusionMatrixDisplay.from_predictions(
    y_test, pred, display_labels=["no", "yes"])
plt.title("Confusion matrix")
plt.show()

# 7. Visualize the tree and the most important features
names = best.named_steps["prep"].get_feature_names_out()
tree = best.named_steps["tree"]

plt.figure(figsize=(22, 10))
plot_tree(tree, max_depth=3, feature_names=list(names),
          class_names=["no", "yes"], filled=True, fontsize=9)
plt.title("Decision tree (top 3 levels)")
plt.show()

pd.Series(tree.feature_importances_, index=names).nlargest(10).sort_values().plot.barh()
plt.title("Top 10 features")
plt.tight_layout()
plt.show()
