import os
import pandas as pd
from sklearn.model_selection import train_test_split


class DataIngestion:

    def __init__(self, url):

        self.url = url

        self.raw_path = "data/raw/data.csv"
        self.train_path = "data/processed/train.csv"
        self.test_path = "data/processed/test.csv"

    def download_data(self):

        os.makedirs("data/raw", exist_ok=True)

        # read dataset correctly
        data = pd.read_csv(
            self.url,
            sep="\t",
            header=None,
            names=["label", "text"]
        )

        data.to_csv(self.raw_path, index=False)

        return data

    def split_data(self, data):

        os.makedirs("data/processed", exist_ok=True)

        train, test = train_test_split(
            data,
            test_size=0.2,
            random_state=42,
            stratify=data["label"]
        )

        train.to_csv(self.train_path, index=False)
        test.to_csv(self.test_path, index=False)

    def run(self):

        data = self.download_data()

        self.split_data(data)


if __name__ == "__main__":

    url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"

    ingestion = DataIngestion(url)

    ingestion.run()