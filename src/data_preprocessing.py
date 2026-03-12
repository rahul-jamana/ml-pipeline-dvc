import pandas as pd
import re


class DataPreprocessing:

    def clean_text(self, text):

        text = text.lower()

        text = re.sub(r"[^a-zA-Z ]", "", text)

        return text

    def preprocess(self, df):

        df["text"] = df["text"].apply(self.clean_text)

        return df

    def run(self):

        train = pd.read_csv("data/processed/train.csv")
        test = pd.read_csv("data/processed/test.csv")

        train = self.preprocess(train)
        test = self.preprocess(test)

        train.to_csv("data/processed/train_clean.csv", index=False)
        test.to_csv("data/processed/test_clean.csv", index=False)


if __name__ == "__main__":

    processor = DataPreprocessing()

    processor.run()