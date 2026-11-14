
import re
import sys
from pathlib import Path

import gensim.downloader as api
import numpy as np
import pandas as pd


HERE = Path(__file__).parent
TRAIN_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "train.csv"
TEST_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "test.csv"
OUT_PATH = Path(sys.argv[3]) if len(sys.argv) > 3 else HERE / "submission.csv"


LABEL_ORDER = ["negative", "neutral", "positive"]
MODEL_NAME = "glove-wiki-gigaword-100"



def main() -> None:
    train = pd.read_csv(TRAIN_PATH, dtype=str, keep_default_na=False)
    test = pd.read_csv(TEST_PATH, dtype=str, keep_default_na=False)
    train_texts = train["text"].tolist()
    out = []  # (subtaskID, datapointID, answer)

    # Subtask 1


    # Subtask 2: distributia etichetelor din train
    
    # Subtask 3: numarul de cuvinte al fiecarui tweet din test
   

    # Subtask 4: clasificare de sentiment (TF-IDF + regresie logistica)
    

    # Subtaskurile 5-7: vectori de cuvinte
    kv = api.load(MODEL_NAME)

    analogies = [(["king", "woman"], ["man"]), (["paris", "italy"], ["france"]),
                 (["walking", "swam"], ["walked"]), (["bigger", "cold"], ["big"])]
   
    pd.DataFrame(out, columns=["subtaskID", "datapointID", "answer"]).to_csv(OUT_PATH, index=False)

if __name__ == "__main__":
    main()
