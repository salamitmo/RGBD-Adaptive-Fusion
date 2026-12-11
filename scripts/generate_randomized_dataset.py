
import blenderproc as bproc
import numpy as np
import os
import csv

# Configuration
NUM_SCENES = 50
SEED = 42
OUTPUT_DIR = "data/randomized_dataset"

rng = np.random.default_rng(SEED)

bproc.init()

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Object classes
shapes = ["SPHERE", "CUBE", "CYLINDER", "CONE"]

objects = []

# Create target objects
for category_id, shape in enumerate(shapes, start=1):

    obj = bproc.object.create_primitive(shape)
    obj.set_cp("category_id", category_id)

    material = bproc.material.create(shape + "_material")
    obj.replace_materials(material)

    obj.hide(True)

    objects.append((obj, material, shape, category_id))

# Create occluder
occluder = bproc.object.create_primitive("CUBE")
occluder.set_cp("category_id", 5)

occ_material = bproc.material.create("Occluder")
occluder.replace_materials(occ_material)

# Create ground
ground = bproc.object.create_primitive("PLANE")
ground.set_scale([8, 8, 1])
ground.set_cp("category_id", 0)

ground_material = bproc.material.create("Ground")
ground.replace_materials(ground_material)

# Lighting
light = bproc.types.Light()
light.set_type("POINT")

# Camera configuration
bproc.camera.set_resolution(640, 480)

# Renderer configuration
bproc.renderer.set_max_amount_of_samples(16)

bproc.renderer.enable_depth_output(
    activate_antialiasing=False
)

bproc.renderer.enable_segmentation_output(
    map_by=["category_id", "instance"],
    default_values={"category_id": 0}
)

records = []


def random_color():
    return rng.uniform(0.05, 0.9, 3).tolist() + [1.0]


# Generate randomized scenes
for i in range(NUM_SCENES):

    print(f"\nScene {i + 1}/{NUM_SCENES}")

    # Hide previous objects
    for obj, _, _, _ in objects:
        obj.hide(True)

    # Select target shape
    obj, material, shape, category_id = objects[i % 4]

    obj.hide(False)

    scale = float(rng.uniform(0.4, 0.65))
    target_x = float(rng.uniform(-0.4, 0.4))

    obj.set_scale([scale, scale, scale])
    obj.set_location([target_x, 0, scale])

    obj.set_rotation_euler([
        0,
        0,
        float(rng.uniform(0, 6.28))
    ])

    material.set_principled_shader_value(
        "Base Color", random_color()
    )

    # Random occluder
    offset = float(rng.uniform(-1.3, 1.3))

    occluder.set_location([
        target_x + offset,
        -1.5,
        0.8
    ])

    occluder.set_scale([
        float(rng.uniform(0.3, 0.65)),
        0.3,
        0.8
    ])

    occ_material.set_principled_shader_value(
        "Base Color", random_color()
    )

    ground_material.set_principled_shader_value(
        "Base Color", random_color()
    )

    # Random lighting
    light.set_location([
        float(rng.uniform(-4, 4)),
        -4,
        5
    ])

    energy = float(rng.uniform(400, 1500))
    light.set_energy(energy)

    # Random camera position
    camera_position = np.array([
        float(rng.uniform(-0.6, 0.6)),
        float(rng.uniform(-6.5, -5.5)),
        float(rng.uniform(1.7, 2.6))
    ])

    target_position = np.array([
        target_x, 0, 0.7
    ])

    rotation = bproc.camera.rotation_from_forward_vec(
        target_position - camera_position
    )

    pose = bproc.math.build_transformation_mat(
        camera_position, rotation
    )

    bproc.camera.add_camera_pose(pose, frame=0)

    # Render reference without occluder
    occluder.hide(True)
    reference = bproc.renderer.render()

    full_mask = np.asarray(
        reference["category_id_segmaps"][0]
    ).squeeze()

    full_area = int(
        np.count_nonzero(full_mask == category_id)
    )

    del reference

    if full_area == 0:
        print("Invalid reference. Skipping scene.")
        continue

    # Render with occlusion
    occluder.hide(False)
    data = bproc.renderer.render()

    mask = np.asarray(
        data["category_id_segmaps"][0]
    ).squeeze()

    visible_area = int(
        np.count_nonzero(mask == category_id)
    )

    if visible_area > full_area:
        print("Invalid mask areas. Skipping scene.")
        continue

    # Calculate occlusion
    occlusion = 100 * (
        1 - visible_area / full_area
    )

    # Skip nearly invisible objects
    if occlusion > 95 or visible_area < 20:
        print("Target nearly invisible. Skipping.")
        continue

    # Extract bounding box
    y, x = np.where(mask == category_id)

    bbox = [
        int(x.min()),
        int(y.min()),
        int(x.max() - x.min() + 1),
        int(y.max() - y.min() + 1)
    ]

    scene_name = f"scene_{i:04d}"

    # Save RGB, depth and segmentation
    bproc.writer.write_hdf5(
        os.path.join(OUTPUT_DIR, scene_name),
        data,
        append_to_existing_output=False
    )

    records.append({
        "scene": scene_name,
        "shape": shape,
        "category_id": category_id,
        "full_area": full_area,
        "visible_area": visible_area,
        "occlusion_percent": float(occlusion),
        "bbox_x": bbox[0],
        "bbox_y": bbox[1],
        "bbox_width": bbox[2],
        "bbox_height": bbox[3],
        "light_energy": energy
    })

    print(f"Shape: {shape}")
    print(f"Occlusion: {occlusion:.2f}%")


# Save metadata
fields = [
    "scene",
    "shape",
    "category_id",
    "full_area",
    "visible_area",
    "occlusion_percent",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "light_energy"
]

with open(
    os.path.join(OUTPUT_DIR, "metadata.csv"),
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(records)

print("\nDataset generation finished!")
print(f"Valid scenes: {len(records)}/{NUM_SCENES}")
