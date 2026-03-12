import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer


class FeatureEngineering:

    def __init__(self):

        self.vectorizer = TfidfVectorizer()

    def run(self):

        os.makedirs("artifacts", exist_ok=True)

        train = pd.read_csv("data/processed/train_clean.csv")
        test = pd.read_csv("data/processed/test_clean.csv")

        # fix NaN values
        train["text"] = train["text"].fillna("")
        test["text"] = test["text"].fillna("")

        X_train = self.vectorizer.fit_transform(train["text"])
        X_test = self.vectorizer.transform(test["text"])

        pickle.dump(X_train, open("data/processed/X_train.pkl", "wb"))
        pickle.dump(X_test, open("data/processed/X_test.pkl", "wb"))

        pickle.dump(self.vectorizer, open("artifacts/vectorizer.pkl", "wb"))


if __name__ == "__main__":

    fe = FeatureEngineering()

    fe.run()