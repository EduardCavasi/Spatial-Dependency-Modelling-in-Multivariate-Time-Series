import sys
import pandas as pd
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans

CKPT_DIR = "checkpoints/EncoderDecoderGRU/None_100_12_12/GRU-improved/one_sensor_stid_embeddings"
LOC_FILE = "data/METR-LA/graph_sensor_locations.csv"
OUT = sys.argv[1] if len(sys.argv) > 1 else "embeddings_map.png"
K = int(sys.argv[2]) if len(sys.argv) > 2 else 8

ckpt = torch.load(f"{CKPT_DIR}/EncoderDecoderGRU_best_val_MAE.pt", map_location="cpu", weights_only=False)
state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
spatial = state["spatial_emb"].numpy()

loc = pd.read_csv(LOC_FILE).sort_values("index")
z = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(spatial)
labels = KMeans(n_clusters=K, n_init=10, random_state=42).fit_predict(z)

fig, ax = plt.subplots(1, 2, figsize=(14, 6))
ax[0].scatter(z[:, 0], z[:, 1], c=labels, cmap="tab10", s=30)
ax[0].set_title("t-SNE of spatial embeddings")
ax[0].set_xticks([])
ax[0].set_yticks([])
ax[1].scatter(loc["longitude"], loc["latitude"], c=labels, cmap="tab10", s=30)
ax[1].set_title("Same sensors by location")
ax[1].set_xlabel("longitude")
ax[1].set_ylabel("latitude")
ax[1].set_aspect(1 / 0.83)
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("saved", OUT)
