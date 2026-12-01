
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

# 8. Render the occluded scene
data_occluded = bproc.renderer.render()

bproc.writer.write_hdf5(
    "data/occluded", data_occluded
)

# 9. Hide the occluding object
cube.hide(True)

# 10. Render the unoccluded scene
data_full = bproc.renderer.render()

bproc.writer.write_hdf5(
    "data/unoccluded", data_full
)

print("Both scenes generated successfully!")