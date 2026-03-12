import pickle
import pandas as pd
from sklearn.linear_model import LogisticRegression


class ModelTraining:

    def __init__(self):

        self.model = LogisticRegression()

    def run(self):

        X_train = pickle.load(open("data/processed/X_train.pkl", "rb"))

        train = pd.read_csv("data/processed/train_clean.csv")

        y_train = train["label"]

        self.model.fit(X_train, y_train)

        pickle.dump(self.model, open("artifacts/model.pkl", "wb"))


if __name__ == "__main__":

    trainer = ModelTraining()

    trainer.run()