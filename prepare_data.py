import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split

# Paths
csv_path = "styles.csv"
images_path = "images"
output_path = "data"

# Classes we want
selected_classes = ["Shirts", "Handbags", "Sandals", "Tshirts", "Heels"]
label_column = "articleType"

# Load CSV
df = pd.read_csv(csv_path, on_bad_lines="skip")

# Keep only needed columns and drop missing rows
df = df[[label_column, "id"]].dropna()

# Filter required classes
df = df[df[label_column].isin(selected_classes)]

# Keep only rows where image exists
df["image_path"] = df["id"].astype(str) + ".jpg"
df = df[df["image_path"].apply(lambda x: os.path.exists(os.path.join(images_path, x)))]

print("Total usable images:", len(df))
print(df[label_column].value_counts())

# Create folders
for split in ["train", "val"]:
    for cls in selected_classes:
        os.makedirs(os.path.join(output_path, split, cls), exist_ok=True)

# Split data
train_df, val_df = train_test_split(
    df,
    test_size=0.2,
    stratify=df[label_column],
    random_state=42
)

# Copy function
def copy_images(dataframe, split):
    for _, row in dataframe.iterrows():
        src = os.path.join(images_path, row["image_path"])
        dst = os.path.join(output_path, split, row[label_column], row["image_path"])
        shutil.copy(src, dst)

# Copy files
copy_images(train_df, "train")
copy_images(val_df, "val")

print("Data prepared successfully!")