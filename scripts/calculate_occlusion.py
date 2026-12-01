import h5py
import numpy as np
import matplotlib.pyplot as plt

# Load scene with occlusion
with h5py.File("data/occluded/0.hdf5", "r") as f:
    rgb_occ = np.array(f["colors"])
    mask_occ = np.array(f["category_id_segmaps"]).squeeze()

# Load scene without occlusion
with h5py.File("data/unoccluded/0.hdf5", "r") as f:
    rgb_full = np.array(f["colors"])
    mask_full = np.array(f["category_id_segmaps"]).squeeze()

category_id = 1

# Calculate areas
A_visible = np.count_nonzero(mask_occ == category_id)
A_full = np.count_nonzero(mask_full == category_id)

if A_full == 0:
    raise ValueError("Reference sphere mask is empty.")

if A_visible > A_full:
    raise ValueError("Invalid visible area.")

# Calculate occlusion and visibility
occlusion = (1 - A_visible / A_full) * 100
visibility = 100 - occlusion

print("========== RESULTS ==========")
print(f"Full area: {A_full} pixels")
print(f"Visible area: {A_visible} pixels")
print(f"Hidden area: {A_full - A_visible} pixels")
print(f"Visibility: {visibility:.2f}%")
print(f"Occlusion: {occlusion:.2f}%")

# Display both scenes
fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(rgb_full)
axes[0].set_title("Without Occlusion")
axes[0].axis("off")

axes[1].imshow(rgb_occ)
axes[1].set_title(f"Occlusion: {occlusion:.2f}%")
axes[1].axis("off")

plt.tight_layout()

plt.savefig(
    "results/occlusion_comparison.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()