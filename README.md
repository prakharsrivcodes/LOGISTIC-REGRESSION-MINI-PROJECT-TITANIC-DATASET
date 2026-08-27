# Titanic Survival Prediction — Logistic Regression

Predicting passenger survival on the Titanic using Logistic Regression, built as a hands-on ML project after completing the Logistic Regression module of CampusX's 100 Days of Machine Learning.

## Dataset

Source: [Kaggle - Titanic: Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)

| Column | Description |
|---|---|
| Survived | Target: 0 = died, 1 = survived |
| Pclass | Ticket class (1st, 2nd, 3rd) |
| Sex | Passenger gender |
| Age | Passenger age |
| SibSp | # siblings/spouses aboard |
| Parch | # parents/children aboard |
| Fare | Ticket fare |
| Embarked | Port of embarkation (C/Q/S) |

## Workflow

1. **Data Loading** — loaded `train.csv` directly from GitHub raw URL
2. **Missing Value Handling**
   - `Age` (177 missing) → filled with median
   - `Embarked` (2 missing) → filled with mode
   - `Cabin` (687 missing, ~77%) → dropped entirely
   - `Name`, `Ticket`, `PassengerId` → dropped (not predictive)
3. **Encoding Categorical Variables**
   - `Sex` → binary mapped (male=0, female=1)
   - `Embarked` → one-hot encoded (`drop_first=True` to avoid dummy variable trap)
4. **Train/Test Split** — 80/20 split (`random_state=42`)
5. **Model** — `LogisticRegression(max_iter=1000)` from scikit-learn
6. **Evaluation** — Accuracy, Confusion Matrix, Classification Report (Precision/Recall/F1)
7. **Feature Importance** — inspected model coefficients

## Results

- **Accuracy:** 81%
- **Key insight:** `Sex` had by far the strongest positive coefficient (+2.59) — being female greatly increased survival odds, consistent with the "women and children first" evacuation policy. `Pclass` had the strongest negative coefficient (-0.94) — lower class (3rd class) passengers had lower survival odds. Other features (Age, Fare, SibSp, Embarked) had comparatively minor effects.

### ROC Curve & AUC

Plotted the ROC curve (True Positive Rate vs False Positive Rate across thresholds) using `predict_proba` instead of hard 0/1 predictions.

- **AUC Score: 0.88** — well above the 0.5 random-guess baseline, indicating strong separability between the two classes.
- The curve rises steeply at low FPR (~0.85 TPR reached by FPR = 0.2), meaning the model catches most true survivors while keeping false positives relatively low.

## Tech Stack

- Python, Pandas, NumPy
- scikit-learn (LogisticRegression, train_test_split, metrics)
- Google Colab

## Learnings

This project connected the theoretical concepts (perceptron trick, sigmoid function, gradient descent, loss/maximum likelihood) to practical implementation — data cleaning, encoding strategy (binary map vs one-hot), and model evaluation metrics.
