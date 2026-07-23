from sklearn.datasets import fetch_lfw_pairs
import numpy as np

print("Downloading LFW pairs dataset...")
lfw_pairs = fetch_lfw_pairs(subset='train', color=True, resize=1.0)

print("Pairs shape:", lfw_pairs.pairs.shape)
print("Target shape:", lfw_pairs.target.shape)
print("Target labels (1=same person, 0=different):", np.unique(lfw_pairs.target))

# Save to disk so we don't have to re-download
np.save('data/lfw_pairs.npy', lfw_pairs.pairs)
np.save('data/lfw_target.npy', lfw_pairs.target)

print("Saved to data/ folder.")