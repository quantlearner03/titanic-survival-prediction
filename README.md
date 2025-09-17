🚢 Titanic Survival Prediction

This project uses the Kaggle Titanic dataset to build a machine learning
pipeline that predicts passenger survival. It includes EDA (Exploratory
Data Analysis), feature engineering, and a scikit-learn pipeline with
preprocessing and model training.

------------------------------------------------------------------------

📂 Project Structure

    titanic-survival-prediction/
    │
    ├── data/                     # Raw & processed datasets
    │   ├── train.csv
    │   ├── test.csv
    │
    ├── notebooks/
    │   └── 01_eda.ipynb          # Exploratory Data Analysis
    │
    ├── src/
    │   ├── __init__.py
    │   ├── features.py           # Feature engineering (FamilySize, IsAlone)
    │   ├── model.py              # Training pipeline & evaluation
    │
    ├── reports/
    │   └── figures/              # Visualizations from EDA
    │
    ├── requirements.txt          # Python dependencies
    ├── README.md                 # Project documentation
    └── .gitignore                # Ignore unnecessary files

------------------------------------------------------------------------

Features Engineered

-   FamilySize → SibSp + Parch + 1
-   IsAlone → 1 if FamilySize == 1 else 0

These features capture family dynamics that strongly affect survival
probability.

------------------------------------------------------------------------

Pipeline

-   Numerical features (Age, Fare, FamilySize): imputation (median) +
    scaling
-   Categorical features (Pclass, Sex, Embarked, IsAlone): imputation
    (mode) + one-hot encoding
-   Model: Logistic Regression (baseline, extendable to ensemble
    methods)

------------------------------------------------------------------------

EDA Highlights

The notebook (01_eda.ipynb) explores: - Age distribution of survivors vs
non-survivors
- Fare distribution by survival
- Family size impact on survival
- Crosstab: Passenger class & gender vs survival
- Pairplots of key features

------------------------------------------------------------------------

Usage

1. Install dependencies

    pip install -r requirements.txt

2. Run EDA

Open the Jupyter notebook:

    jupyter notebook notebooks/01_eda.ipynb

3. Train Model from Command Line

Run the training script:

    python -m src.model --train data/train.csv --test data/test.csv

✅ Outputs validation accuracy and saves predictions to submission.csv.

------------------------------------------------------------------------

Example Output

    Validation Accuracy: 0.8045
    Predictions saved to submission.csv

------------------------------------------------------------------------