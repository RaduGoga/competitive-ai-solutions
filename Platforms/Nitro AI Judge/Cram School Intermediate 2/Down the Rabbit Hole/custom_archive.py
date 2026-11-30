import io
import base64
import numpy as np
import pandas as pd
from PIL import Image

TRAIN_CSV = "train_data/train_base64_small.csv"
TEST_CSV = "test_data/test_base64_small.csv"
IMAGE_SIZE = (64, 64)


def load_images_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    images = []
    for b64 in df["image"].values:
        image = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        image = image.resize(IMAGE_SIZE)
        images.append(np.array(image, dtype=np.uint8))
    labels = df["label"].values if "label" in df.columns else None
    return df["id"].values, np.array(images), labels


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------
_, X_train, y_train = load_images_from_csv(TRAIN_CSV)
test_ids, X_test, _ = load_images_from_csv(TEST_CSV)

print("Train images:", X_train.shape)   # (N, 64, 64, 3), uint8
print("Test images:", X_test.shape)
print("Classes:", np.unique(y_train))


# ------------------------------------------------------------
# YOUR MODEL GOES HERE
# ------------------------------------------------------------
# Train on X_train / y_train and predict a label for every test image.
# Placeholder baseline: predict the most frequent class.
most_common = pd.Series(y_train).mode()[0]
test_pred = np.full(len(test_ids), most_common)


# ------------------------------------------------------------
# SUBMISSION
# ------------------------------------------------------------
submission_df = pd.DataFrame({
    "subtaskID": 1,
    "datapointID": test_ids,
    "answer": test_pred,
})

submission_df.to_csv("submission.csv", index=False)
print("Saved submission.csv with", len(submission_df), "rows")
