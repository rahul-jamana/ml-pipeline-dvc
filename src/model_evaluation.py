import os
import pickle
import pandas as pd
import json
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class ModelEvaluation:

    def __init__(self):

        self.model_path = "artifacts/model.pkl"
        self.test_features_path = "data/processed/X_test.pkl"
        self.test_data_path = "data/processed/test_clean.csv"

        self.metrics_path = "artifacts/metrics.json"

    def evaluate(self):

        # load model
        with open(self.model_path, "rb") as f:
            model = pickle.load(f)

        # load test features
        with open(self.test_features_path, "rb") as f:
            X_test = pickle.load(f)

        # load test labels
        test = pd.read_csv(self.test_data_path)

        y_test = test["label"]

        # predictions
        pred = model.predict(X_test)

        metrics = {
            "model_name": type(model).__name__,
            "accuracy": accuracy_score(y_test, pred),
            "precision": precision_score(y_test, pred, pos_label="spam", zero_division=0),
            "recall": recall_score(y_test, pred, pos_label="spam", zero_division=0),
            "f1_score": f1_score(y_test, pred, pos_label="spam", zero_division=0)
        }

        return metrics

    def save_metrics(self, metrics):

        os.makedirs("artifacts", exist_ok=True)

        with open(self.metrics_path, "w") as f:
            json.dump(metrics, f, indent=4)

    def run(self):

        metrics = self.evaluate()

        self.save_metrics(metrics)

        print("Model Evaluation Metrics:")
        print(metrics)


if __name__ == "__main__":

    evaluator = ModelEvaluation()

    evaluator.run()