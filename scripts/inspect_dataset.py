import h5py
import numpy as np

file_path = "data/occluded/0.hdf5"

with h5py.File(file_path, "r") as f:

    print("Available data:")

    for key in f.keys():
        print(key, f[key].shape, f[key].dtype)

    rgb = np.array(f["colors"])
    depth = np.array(f["depth"])
    categories = np.array(f["category_id_segmaps"])

    print("\nRGB shape:", rgb.shape)
    print("Depth shape:", depth.shape)
    print("Segmentation shape:", categories.shape)
    print("Categories:", np.unique(categories))