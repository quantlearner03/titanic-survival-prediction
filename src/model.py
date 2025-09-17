import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from src.features import add_family_features

def load_data(train_path: str, test_path:str):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    return train, test

def preprocess_and_train(train: pd.DataFrame, test: pd.DataFrame):
    # Feature Engineering
    train = add_family_features(train)
    test = add_family_features(test)

    # Define features and target
    X = train[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'FamilySize', 'IsAlone']]
    y = train['Survived']
    X_test = test[['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked', 'FamilySize', 'IsAlone']]

    # Preprocessing pipelines
    numeric_features = ['Age', 'Fare', 'FamilySize']
    numeric_transformer = Pipeline(steps = [
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    categorical_features = ['Pclass', 'Sex', 'Embarked', 'IsAlone']
    categorical_transformer = Pipeline(steps = [
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer(
        transformers = [
            ('num', numeric_transformer, numeric_features),
            ('cat',  categorical_transformer, categorical_features)
        ]
    )

    # Model
    clf = Pipeline(steps = [
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter = 1000))
    ])

    # Train-  Validation Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size = 0.2, random_state = 42, stratify = y)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    print(f'Validation Accuracy: {acc:.4f}')

    clf.fit(X, y)
    test_preds = clf.predict(X_test)

    return clf, test_preds

import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Titanic Survival Model")
    parser.add_argument("--train", type=str, default="data/train.csv", help="Path to train.csv")
    parser.add_argument("--test", type=str, default="data/test.csv", help="Path to test.csv")
    args = parser.parse_args()

    train, test = load_data(args.train, args.test)
    clf, test_preds = preprocess_and_train(train, test)


    submission = test[["PassengerId"]].copy()
    submission["Survived"] = test_preds
    submission.to_csv("submission.csv", index=False)
    print("Predictions saved to submission.csv")
