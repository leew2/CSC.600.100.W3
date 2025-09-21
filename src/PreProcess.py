from sklearn.datasets import load_breast_cancer as breast_cancer
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

def PreprocessHandler():
    data = breast_cancer()
    x = data.data
    y = data.target
    X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test

def get_data():
    data = breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    return df

def EDA():
    df = get_data()
    print("First 5 rows of the dataset:")
    print(df.head())
    print("\nDataset Info:")
    print(df.info())
    print("\nStatistical Summary:")
    print(df.describe())
    print("\nMissing Values in Each Column:")
    print(df.isnull().sum())

    print(f"Data Preprocessed, Getting Features(X): \n{breast_cancer().data}")



