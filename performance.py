import time
import pandas as pd

import Lab3
import Lab4


data = pd.read_excel(
    "Lab Session Data (1).xlsx",
    sheet_name="marketing_campaign"
)

encoded3, _, _ = Lab3.encodedataset(data)
matrix3 = encoded3.fillna(0).values.tolist()

encoded4, _, _ = Lab4.encode_dataset(data)
matrix4 = encoded4.fillna(0).values.tolist()

k = 3


start = time.perf_counter()
centroids3, labels3 = Lab3.kmeans(matrix3, k)
time3 = time.perf_counter() - start


start = time.perf_counter()
centroids4, labels4 = Lab4.kmeans(matrix4, k)
time4 = time.perf_counter() - start


print("K-Means Performance Comparison")
print("--------------------------------")
print("My implementation time:", time3, "seconds")
print("ChatGPT implementation time:", time4, "seconds")

if time3 < time4:
    print("My implementation was faster.")
elif time4 < time3:
    print("ChatGPT implementation was faster.")
else:
    print("Both implementations took the same time.")