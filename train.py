import pandas as pd

# Load training data
df = pd.read_csv("../data/train.csv", header=None)
df.columns = ["rating", "summary", "review"]
