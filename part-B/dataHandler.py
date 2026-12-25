import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


class DataHandler:
    """Loads GTZAN features_30_sec.csv and prepares it for the network.

    X arrays have shape (features, samples).
    Y arrays are one-hot with shape (classes, samples).
    """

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
        # 70% train, 30% held out
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=0.30, stratify=y, random_state=self.seed
        )
        # split the held-out part in half: 15% validation, 15% test
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=self.seed
        )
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