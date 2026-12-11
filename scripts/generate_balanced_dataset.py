
import blenderproc as bproc
import numpy as np
import os
import csv

# Configuration
SAMPLES_PER_GROUP = 25
MAX_ATTEMPTS = 80
SEED = 123

OUTPUT_DIR = (
    "data/balanced_pilot"
    if SAMPLES_PER_GROUP == 1
    else "data/balanced_dataset"
)

rng = np.random.default_rng(SEED)

if os.path.exists(OUTPUT_DIR) and os.listdir(OUTPUT_DIR):
    raise RuntimeError(
        "Output directory is not empty. "
        "Rename it before starting a new experiment."
    )

os.makedirs(OUTPUT_DIR, exist_ok=True)

bproc.init()

# Object classes
shapes = ["SPHERE", "CUBE", "CYLINDER", "CONE"]

# Occlusion groups
groups = [
    ("light", 0, 25),
    ("moderate", 25, 50),
    ("heavy", 50, 75),
    ("severe", 75, 95)
]

objects = []


def random_color():
    return rng.uniform(0.05, 0.9, 3).tolist() + [1.0]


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

# Ground
ground = bproc.object.create_primitive("PLANE")
ground.set_scale([8, 8, 1])
ground.set_cp("category_id", 0)

ground_material = bproc.material.create("Ground")
ground.replace_materials(ground_material)

# Lighting
light = bproc.types.Light()
light.set_type("POINT")

# Camera and renderer
bproc.camera.set_resolution(640, 480)
bproc.renderer.set_max_amount_of_samples(16)

bproc.renderer.enable_depth_output(
    activate_antialiasing=False
)

bproc.renderer.enable_segmentation_output(
    map_by=["category_id", "instance"],
    default_values={"category_id": 0}
)

fields = [
    "scene",
    "shape",
    "category_id",
    "occlusion_group",
    "full_area",
    "visible_area",
    "occlusion_percent",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "light_energy"
]

metadata_path = os.path.join(
    OUTPUT_DIR, "metadata.csv"
)

with open(metadata_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

total_required = (
    len(shapes) * len(groups) * SAMPLES_PER_GROUP
)

scene_id = 0

# Generate balanced groups
for obj, material, shape, category_id in objects:

    for other, _, _, _ in objects:
        other.hide(True)

    obj.hide(False)

    for group_name, lower, upper in groups:

        accepted = 0
        attempts = 0

        print(f"\nGroup: {shape} / {group_name}")

        while (
            accepted < SAMPLES_PER_GROUP
            and attempts < MAX_ATTEMPTS * SAMPLES_PER_GROUP
        ):

            attempts += 1

            scale = float(rng.uniform(0.4, 0.65))
            target_x = float(rng.uniform(-0.4, 0.4))

            obj.set_scale([scale, scale, scale])
            obj.set_location([target_x, 0, scale])

            obj.set_rotation_euler([
                0, 0, float(rng.uniform(0, 2 * np.pi))
            ])

            material.set_principled_shader_value(
                "Base Color", random_color()
            )

            occ_material.set_principled_shader_value(
                "Base Color", random_color()
            )

            ground_material.set_principled_shader_value(
                "Base Color", random_color()
            )

            # Random lighting
            energy = float(rng.uniform(400, 1500))

            light.set_location([
                float(rng.uniform(-4, 4)), -4, 5
            ])

            light.set_energy(energy)

            # Random camera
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

            # Occluder position
            offset_ranges = {
                "light": (0.9, 1.5),
                "moderate": (0.5, 0.9),
                "heavy": (0.25, 0.6),
                "severe": (0.0, 0.35)
            }

            min_offset, max_offset = offset_ranges[group_name]

            offset = float(
                rng.uniform(min_offset, max_offset)
            )

            offset *= int(rng.choice([-1, 1]))

            occluder.set_location([
                target_x + offset,
                -1.5,
                0.8
            ])

            occluder.set_scale([
                float(rng.uniform(0.35, 0.65)),
                0.3,
                0.8
            ])

            # Render without occlusion
            occluder.hide(True)
            reference = bproc.renderer.render()

            full_mask = np.asarray(
                reference["category_id_segmaps"][0]
            ).squeeze() == category_id

            full_area = int(np.count_nonzero(full_mask))

            del reference

            if full_area == 0:
                continue

            # Render with occlusion
            occluder.hide(False)
            data = bproc.renderer.render()

            visible_mask = np.asarray(
                data["category_id_segmaps"][0]
            ).squeeze() == category_id

            visible_area = int(
                np.count_nonzero(visible_mask)
            )

            if visible_area < 20:
                continue

            if visible_area > full_area:
                continue

            if np.any(visible_mask & ~full_mask):
                continue

            # Calculate occlusion
            occlusion = 100 * (
                1 - visible_area / full_area
            )

            print(
                f"Attempt {attempts}: "
                f"{occlusion:.2f}%"
            )

            # Accept the required occlusion range
            if not (lower <= occlusion < upper):
                print("Outside requested range. Retrying.")
                continue

            # Extract bounding box
            y, x = np.where(visible_mask)

            bbox = [
                int(x.min()),
                int(y.min()),
                int(x.max() - x.min() + 1),
                int(y.max() - y.min() + 1)
            ]

            scene_name = f"scene_{scene_id:04d}"

            # Save full reference mask
            data["full_target_mask"] = [
                full_mask.astype(np.uint8)
            ]

            # Save scene data
            bproc.writer.write_hdf5(
                os.path.join(OUTPUT_DIR, scene_name),
                data,
                append_to_existing_output=False
            )

            record = {
                "scene": scene_name,
                "shape": shape,
                "category_id": category_id,
                "occlusion_group": group_name,
                "full_area": full_area,
                "visible_area": visible_area,
                "occlusion_percent": float(occlusion),
                "bbox_x": bbox[0],
                "bbox_y": bbox[1],
                "bbox_width": bbox[2],
                "bbox_height": bbox[3],
                "light_energy": energy
            }

            with open(metadata_path, "a", newline="") as f:

                writer = csv.DictWriter(
                    f, fieldnames=fields
                )

                writer.writerow(record)

            accepted += 1
            scene_id += 1

            print(
                f"ACCEPTED: {shape} | "
                f"{group_name} | "
                f"{occlusion:.2f}%"
            )

            print(
                f"Total progress: "
                f"{scene_id}/{total_required}"
            )

        if accepted != SAMPLES_PER_GROUP:

            raise RuntimeError(
                f"Group incomplete: {shape}, {group_name}. "
                f"Accepted {accepted}/{SAMPLES_PER_GROUP}"
            )

print("\n================================")
print("Balanced dataset completed!")
print(f"Total valid scenes: {scene_id}/{total_required}")
print(f"Saved to: {OUTPUT_DIR}")
print("================================")
