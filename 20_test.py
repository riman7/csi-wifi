import pandas as pd
import numpy as np
import ast

df = pd.read_csv("./dataset/20cm.csv")

amp = np.stack(
    df["amplitude"].apply(
        lambda x: np.array(ast.literal_eval(x))
    )
)

print("Training 20cm")
print("mean:", amp.mean())
print("std :", amp.std())
print("min :", amp.min())
print("max :", amp.max())