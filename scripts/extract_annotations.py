import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

with h5py.File("data/occluded/0.hdf5", "r") as f:
    rgb = np.array(f["colors"])
    masks = np.array(f["category_id_segmaps"]).squeeze()

classes = {
    1: "Sphere",
    2: "Cube"
}

fig, ax = plt.subplots(figsize=(10, 7))
ax.imshow(rgb)

for category_id, name in classes.items():

    mask = masks == category_id
    y, x = np.where(mask)

    if len(x) == 0:
        continue

    xmin = int(x.min())
    ymin = int(y.min())

    width = int(x.max() - xmin + 1)
    height = int(y.max() - ymin + 1)

    area = int(mask.sum())

    print(f"\nObject: {name}")
    print(f"Bounding box: {[xmin, ymin, width, height]}")
    print(f"Visible area: {area} pixels")

    rectangle = patches.Rectangle(
        (xmin, ymin),
        width,
        height,
        linewidth=2,
        edgecolor="lime",
        facecolor="none"
    )

    ax.add_patch(rectangle)

    ax.text(
        xmin,
        ymin - 5,
        name,
        color="lime",
        fontsize=12
    )

ax.set_title("Ground Truth Bounding Boxes")
ax.axis("off")

plt.savefig(
    "results/pilot_annotations.png",
    dpi=150,
    bbox_inches="tight"
)

plt.show()