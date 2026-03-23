import pandas as pd
import os

# Create data folder if not exists
if not os.path.exists("data"):
    os.makedirs("data")

# Load datasets
fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

# Add labels
fake['label'] = 'FAKE'
true['label'] = 'REAL'

# Combine datasets
df = pd.concat([fake, true], axis=0)

# 🔥 IMPORTANT: Keep title + text + label
df = df[['title', 'text', 'label']]

# Shuffle dataset
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Save final dataset
df.to_csv("data/news.csv", index=False)

print("✅ news.csv created successfully!")
print("Columns:", df.columns)
print("Shape:", df.shape)