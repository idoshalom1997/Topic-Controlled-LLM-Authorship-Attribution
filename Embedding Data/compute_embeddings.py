# Compute the document embeddings for BERTopic.
# Input:  train_docs.pkl and test_docs.pkl, saved in this folder by the notebook "BERTopic - RAID for Thesis".
# Output: train_embeddings.npy and test_embeddings.npy, saved in this folder and loaded back by the BERTopic notebooks.
# Embedding model: all-MiniLM-L6-v2 (SentenceTransformers).

import pickle
import numpy as np
import os
from sentence_transformers import SentenceTransformer


# Paths
script_dir = os.path.dirname(os.path.abspath(__file__))

train_docs_path = os.path.join(script_dir, "train_docs.pkl")
test_docs_path = os.path.join(script_dir, "test_docs.pkl")

train_emb_path = os.path.join(script_dir, "train_embeddings.npy")
test_emb_path = os.path.join(script_dir, "test_embeddings.npy")


# Load docs
with open(train_docs_path, "rb") as f:
    train_docs = pickle.load(f)

with open(test_docs_path, "rb") as f:
    test_docs = pickle.load(f)

print("Loaded docs.")
print("Train:", len(train_docs))
print("Test :", len(test_docs))
print()

print("First train doc preview:")
print(train_docs[0][:300])
print()


# Embedding Model
model = SentenceTransformer("all-MiniLM-L6-v2")


# Compute embeddings
print("Encoding TRAIN...")
train_embeddings = model.encode(
    train_docs,
    show_progress_bar=True,
    convert_to_numpy=True
)

print("Encoding TEST...")
test_embeddings = model.encode(
    test_docs,
    show_progress_bar=True,
    convert_to_numpy=True
)


# Save the embeddings
np.save(train_emb_path, train_embeddings)
np.save(test_emb_path, test_embeddings)

print()
print("Saved embeddings.")
print("Train shape:", train_embeddings.shape)
print("Test  shape:", test_embeddings.shape)


# Sanity checks
assert train_embeddings.shape[0] == len(train_docs)
assert test_embeddings.shape[0] == len(test_docs)
assert not np.isnan(train_embeddings).any()
assert not np.isnan(test_embeddings).any()

print("All good.")