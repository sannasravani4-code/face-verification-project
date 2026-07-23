import numpy as np
from PIL import Image
import os
from deepface import DeepFace
import pandas as pd
import traceback

pairs = np.load('data/lfw_pairs.npy')
labels = np.load('data/lfw_target.npy')

np.random.seed(42)
sample_size = 150
indices = np.random.choice(len(pairs), sample_size, replace=False)

os.makedirs('data/temp_images', exist_ok=True)

results = []

for i, idx in enumerate(indices):
    img1_arr = pairs[idx][0]
    img2_arr = pairs[idx][1]
    true_label = labels[idx]

    img1 = Image.fromarray((img1_arr * 255).astype('uint8'))
    img2 = Image.fromarray((img2_arr * 255).astype('uint8'))

    path1 = f'data/temp_images/img1_{i}.jpg'
    path2 = f'data/temp_images/img2_{i}.jpg'
    img1.save(path1)
    img2.save(path2)

    try:
        result = DeepFace.verify(path1, path2, model_name="ArcFace", detector_backend="skip")
        predicted = 1 if result['verified'] else 0
        distance = result['distance']
    except Exception as e:
        predicted = None
        distance = None
        print(f"Error on pair {i}:")
        traceback.print_exc()

    results.append({
        'pair_index': int(idx),
        'true_label': int(true_label),
        'predicted_label': predicted,
        'distance': distance
    })

    if i % 10 == 0:
        print(f"Processed {i}/{sample_size} pairs...")

df = pd.DataFrame(results)
df.to_csv('results/verification_results.csv', index=False)
print("Done. Results saved to results/verification_results.csv")