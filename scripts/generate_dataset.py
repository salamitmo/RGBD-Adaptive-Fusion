
import blenderproc as bproc
import numpy as np

# 1. Initialize BlenderProc
bproc.init()

# 2. Create the target object
sphere = bproc.object.create_primitive("SPHERE")
sphere.set_location([0, 0, 1])
sphere.set_scale([0.6, 0.6, 0.6])
sphere.set_cp("category_id", 1)

blue = bproc.material.create("Blue")
blue.set_principled_shader_value(
    "Base Color", [0.02, 0.1, 0.8, 1]
)
sphere.replace_materials(blue)

# 3. Create the occluding object
cube = bproc.object.create_primitive("CUBE")
cube.set_location([0.35, -1.0, 0.8])
cube.set_scale([0.45, 0.4, 0.8])
cube.set_cp("category_id", 2)

red = bproc.material.create("Red")
red.set_principled_shader_value(
    "Base Color", [0.8, 0.02, 0.02, 1]
)
cube.replace_materials(red)

# 4. Create the ground
ground = bproc.object.create_primitive("PLANE")
ground.set_scale([5, 5, 1])
ground.set_cp("category_id", 0)

# 5. Add lighting
light = bproc.types.Light()
light.set_type("POINT")
light.set_location([-3, -4, 5])
light.set_energy(1000)

# 6. Configure camera
camera_position = np.array([0, -6, 2.2])
target_position = np.array([0, 0, 0.9])

rotation = bproc.camera.rotation_from_forward_vec(
    target_position - camera_position
)

camera_pose = bproc.math.build_transformation_mat(
    camera_position, rotation
)

bproc.camera.add_camera_pose(camera_pose)
bproc.camera.set_resolution(640, 480)

# 7. Configure renderer
bproc.renderer.set_max_amount_of_samples(32)

bproc.renderer.enable_depth_output(
    activate_antialiasing=False
)

bproc.renderer.enable_segmentation_output(
    map_by=["category_id", "instance"],
    default_values={"category_id": 0}
)


# 8. Additional imports
import os
import csv

output_dir = "data/occlusion_dataset"
os.makedirs(output_dir, exist_ok=True)

# 9. Generate reference scene
cube.hide(True)

data_full = bproc.renderer.render()

full_mask = np.asarray(
    data_full["category_id_segmaps"][0]
).squeeze()

A_full = np.count_nonzero(full_mask == 1)

if A_full == 0:
    raise RuntimeError("Reference sphere is not visible")

bproc.writer.write_hdf5(
    output_dir + "/reference", data_full
)

# 10. Generate different occlusion levels
cube.hide(False)

positions = np.linspace(1.2, 0.0, 10)

records = []

for i, x in enumerate(positions):

    print(f"\nGenerating scene {i + 1}/10")

    cube.set_location([float(x), -1.0, 0.8])

    data = bproc.renderer.render()

    mask = np.asarray(
        data["category_id_segmaps"][0]
    ).squeeze()

    A_visible = np.count_nonzero(mask == 1)

    occlusion = 100 * (1 - A_visible / A_full)

    scene_name = f"scene_{i:03d}"

    bproc.writer.write_hdf5(
        f"{output_dir}/{scene_name}",
        data
    )

    records.append({
        "scene": scene_name,
        "cube_x": float(x),
        "full_area": int(A_full),
        "visible_area": int(A_visible),
        "occlusion_percent": float(occlusion)
    })

    print(f"Occlusion: {occlusion:.2f}%")

# 11. Save experimental metadata
with open(
    output_dir + "/metadata.csv",
    "w",
    newline=""
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "scene",
            "cube_x",
            "full_area",
            "visible_area",
            "occlusion_percent"
        ]
    )

    writer.writeheader()
    writer.writerows(records)

print("\nDataset generated successfully!")
