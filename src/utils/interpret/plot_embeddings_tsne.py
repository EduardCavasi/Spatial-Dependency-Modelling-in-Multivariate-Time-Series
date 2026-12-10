import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

CKPT_DIR = "checkpoints/EncoderDecoderGRU/None_100_12_12/GRU-improved/one_sensor_stid_embeddings"
DATA_DIR = "data/METR-LA"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
OUT = sys.argv[1] if len(sys.argv) > 1 else "embeddings_tsne.png"

ckpt = torch.load(f"{CKPT_DIR}/EncoderDecoderGRU_best_val_MAE.pt", map_location="cpu", weights_only=False)
state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
spatial = state["spatial_emb"].numpy()
tid = state["time_in_day_emb"].numpy()
diw = state["day_in_week_emb"].numpy()

data = np.load(f"{DATA_DIR}/train_data.npy").reshape(-1, 207)
mean_speed = np.where(data == 0, np.nan, data)
mean_speed = np.nanmean(mean_speed, axis=0)

def tsne(x, perplexity):
    return TSNE(n_components=2, perplexity=perplexity, init="pca", random_state=42).fit_transform(x)

fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))

z = tsne(spatial, 30)
sc = ax[0].scatter(z[:, 0], z[:, 1], c=mean_speed, cmap="viridis", s=25)
fig.colorbar(sc, ax=ax[0], label="mean speed (mph)")
ax[0].set_title("Spatial embeddings (207 sensors)")

z = tsne(tid, 30)
hours = np.arange(288) * 5 / 60
sc = ax[1].scatter(z[:, 0], z[:, 1], c=hours, cmap="twilight_shifted", s=25)
fig.colorbar(sc, ax=ax[1], label="hour of day")
ax[1].set_title("Time-of-day embeddings (288 slots)")

z = tsne(diw, 3)
ax[2].scatter(z[:, 0], z[:, 1], c=range(7), cmap="tab10", s=120)
for i, (x, y) in enumerate(z):
    ax[2].annotate(DAYS[i], (x, y), textcoords="offset points", xytext=(8, 8), fontsize=12)
ax[2].set_title("Day-of-week embeddings (7 days)")

for a in ax:
    a.set_xticks([])
    a.set_yticks([])
fig.tight_layout()
fig.savefig(OUT, dpi=150)
print("saved", OUT)
