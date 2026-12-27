"""Check the two reconstruction inputs and a freshly baked stock scene."""

import bpy
import numpy as np

from .common import GUIDE, ROOT, cam_pose
from .render import open_scene


def check_inputs():
    poses = np.asarray(GUIDE["poses"])
    assert poses.shape == (1800, 7) and np.isfinite(poses).all()
    np.testing.assert_allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, atol=1e-6)
    assert [p["frame"] for p in GUIDE["anchors"]] == [8, 507, 674, 820]
    path = ROOT / "data" / "snow_heights.csv"
    with path.open() as stream:
        assert stream.readline().strip() == "x_m,y_m,z_m"
        xyz = np.loadtxt(stream, delimiter=",")
    assert xyz.shape == (26645, 3) and np.isfinite(xyz).all()
    cells = np.rint((xyz[:, :2] + 4) * 25).astype(int)
    assert (cells >= 0).all() and (cells < [177, 380]).all()
    assert len(np.unique(cells, axis=0)) == len(xyz)


def check(output):
    check_inputs()
    scene = open_scene(output)
    assert (scene.render.resolution_x, scene.render.resolution_y) == (1280, 720)
    assert len([o for o in scene.objects if o.type == "CAMERA"]) == 4
    assert sum(len(a.bones) for a in bpy.data.armatures) == 14
    assert not [im.name for im in bpy.data.images if im.source == "FILE" and im.filepath]
    events = [o for o in scene.objects if "Fragments" in o]
    assert len(events) == 29
    chips = sum(o["Fragments"] for o in events)
    collisions = sum(o["Collision events"] for o in events)
    assert chips == 1328 and collisions > 0
    sounds = list(bpy.data.sounds)
    assert len(sounds) in (0, 3) and all(s.packed_file for s in sounds)
    # Include the half-frame of the last ice axe plant.
    for tick in [1, 507, 820, 835, 1351, 1799, 1800]:
        t = (tick + 1) / 2
        scene.frame_set(int(t), subframe=t - int(t))
        pose = scene.camera.matrix_world
        position, rotation = cam_pose(tick)
        assert (position - pose.translation).length < 1e-5, tick
        assert abs(rotation.dot(pose.to_quaternion())) > 1 - 1e-6, tick
    faces = sum(len(m.polygons) for m in bpy.data.meshes)
    assert faces == 2_621_233, f"Unexpected stock topology ({faces:,} polygons)"
    print(
        f"Verified {len(scene.objects)} objects, {faces:,} faces, {chips} fragments, "
        f"{collisions} collisions and {len(sounds)} packed sound tracks."
    )
