import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


class DataHandler:


    def __init__(self, csv_path="features_30_sec.csv", seed=42):
        self.csv_path = csv_path
        self.seed = seed
        self.encoder = LabelEncoder()   # genre name <-> class number
        self.scaler = StandardScaler()  # fitted on the training set only

    def load(self):
        df = pd.read_csv(self.csv_path)
        df = df.drop(columns=["filename", "length"])

        features = df.drop(columns=["label"])
        self.feature_names = list(features.columns)

        X = features.to_numpy(dtype=np.float32)
        y = self.encoder.fit_transform(df["label"])
        self.class_names = list(self.encoder.classes_)
        self.class_num = len(self.class_names)
        return X, y

    def split(self, X, y):
        X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

        # 2. Split the remaining 85% into train (70% total) and validation (15% total)
        # Calculation: 0.15 / (1 - 0.15) ≈ 0.1765
        X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1765, random_state=42)
        return (X_train, y_train), (X_val, y_val), (X_test, y_test)

    def one_hot(self, y):
        return np.eye(self.class_num, dtype=np.float32)[y].T

    def prepare(self):
        X, y = self.load()
        (X_train, y_train), (X_val, y_val), (X_test, y_test) = self.split(X, y)

        # mean and std come from the training set only
        X_train = self.scaler.fit_transform(X_train)
        X_val = self.scaler.transform(X_val)
        X_test = self.scaler.transform(X_test)

        self.train_x, self.train_y = X_train.T, self.one_hot(y_train)
        self.valid_x, self.valid_y = X_val.T, self.one_hot(y_val)
        self.test_x, self.test_y = X_test.T, self.one_hot(y_test)
        return self