"""Run with Blender --background --factory-startup --python-exit-code 1 --python tests/blender_io.py.

Point BLENDER_USER_RESOURCES at a disposable directory containing scripts/addons/phobos
(the unpacked add-on or a symlink to the checkout) and dependencies in scripts/modules.
"""
import json
import math
import sys
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

import addon_utils
import bpy


assert bpy.app.background and not bpy.data.filepath, "Run with a fresh background scene"
sys.dont_write_bytecode = True
addon = addon_utils.enable("phobos", default_set=True)
assert addon, "Phobos must be installed in the test profile"
from phobos.blender.utils import selection
from phobos.core import Robot


URDF = """<robot name="demo">
  <link name="base"/><link name="upper"/><link name="lower"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/><axis xyz="0 1 0"/>
    <limit effort="5" velocity="3" lower="-1" upper="1"/>
  </joint>
  <joint name="elbow" type="revolute">
    <parent link="upper"/><child link="lower"/><axis xyz="0 1 0"/>
    <limit effort="5" velocity="3" lower="-1" upper="1"/>
  </joint>
</robot>"""


def reset():
    for obj in list(bpy.context.scene.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.context.view_layer.update()


def load(path):
    return bpy.ops.phobos.import_robot_model(filepath=str(path))


def export(path, *, smurf=False, model=None):
    scene = bpy.context.scene
    scene.phobosexportsettings.path = str(path)
    scene.phobosexportsettings.selectedOnly = False
    for key in dir(scene):
        if key.startswith("export_entity_"):
            setattr(scene, key, key == "export_entity_urdf" or (smurf and key == "export_entity_smurf"))
    if model is not None:
        return bpy.ops.phobos.export_model(modelname=model)
    return bpy.ops.phobos.export_model(exportall=True)


def test_joints_and_poses(tmp, source):
    reset()
    invalid = tmp / "invalid.urdf"
    invalid.write_text(URDF.replace("elbow", "shoulder"))
    assert load(invalid) == {'CANCELLED'}
    assert not selection.getRoots()
    assert load(source) == {'FINISHED'}
    upper, lower = (bpy.data.objects[key] for key in ("upper", "lower"))
    selection.selectObjects([upper, lower], active=0)
    assert bpy.ops.phobos.define_joint_constraints(
        name="shoulder", joint_type="revolute", lower=-1, upper=1, active=False
    ) == {'FINISHED'}
    assert [obj["joint/name"] for obj in (upper, lower)] == ["shoulder", "elbow"]
    selection.selectObjects([lower], active=0)
    assert bpy.ops.phobos.change_object_name(jointname="shoulder") == {'CANCELLED'}
    assert lower["joint/name"] == "elbow"
    assert bpy.ops.phobos.define_joint_constraints(
        name="shoulder", joint_type="revolute", lower=-1, upper=1, active=False
    ) == {'FINISHED'}
    assert lower["joint/name"] == "shoulder.001"
    assert bpy.ops.phobos.change_object_name(jointname="elbow") == {'FINISHED'}
    upper["pose/home"], lower["pose/home"] = 0.3, 0.6
    assert export(tmp / "poses", smurf=True) == {'FINISHED'}
    smurf, = (tmp / "poses").rglob("*.smurf")
    robot = Robot(inputfile=str(smurf))
    assert robot.poses[0].joints == {"shoulder": 0.3, "elbow": 0.6}
    reset()
    assert load(smurf) == {'FINISHED'}
    assert bpy.data.objects["upper"]["pose/home"] == 0.3
    assert bpy.data.objects["lower"]["pose/home"] == 0.6

    # Older exporters overwrote the pose set but left values in link annotations.
    links_file, = smurf.parent.glob("*_links.yml")
    poses_file, = smurf.parent.glob("*_poses.yml")
    links = json.loads(links_file.read_text())
    poses = json.loads(poses_file.read_text())
    del poses["poses"][0]["joints"]["shoulder"]
    for link in links["links"]:
        if link["name"] in ("upper", "lower"):
            link["pose"] = {"home": 0.3}
    links_file.write_text(json.dumps(links))
    poses_file.write_text(json.dumps(poses))
    reset()
    assert load(smurf) == {'FINISHED'}
    assert bpy.data.objects["upper"]["pose/home"] == 0.3
    assert bpy.data.objects["lower"]["pose/home"] == 0.6


def test_copies(tmp, source):
    reset()
    assert load(source) == {'FINISHED'}
    lower = bpy.data.objects["lower"]
    selection.selectObjects([lower], active=0)
    bpy.ops.object.duplicate(linked=False)
    copy = bpy.context.active_object
    bpy.context.view_layer.update()
    assert copy["joint/name"] != lower["joint/name"] == "elbow"
    copy["joint/name"] = "elbow"  # Legacy file saved before auto-naming.
    assert export(tmp / "copy") == {'FINISHED'}
    urdf, = (tmp / "copy").rglob("*.urdf")
    joints = ET.parse(urdf).findall("joint")
    assert len({j.get("name") for j in joints}) == len(joints) == 3
    copy.name = "unrelated"
    copy["joint/name"] = "elbow"
    assert export(tmp / "conflict") == {'CANCELLED'}
    assert not list((tmp / "conflict").rglob("*.urdf"))


def test_models(tmp, source):
    reset()
    for _ in range(2):
        assert load(source) == {'FINISHED'}
    roots = selection.getRoots()
    assert len({root["model/name"] for root in roots}) == len(roots) == 2
    assert export(tmp / "single", model="demo") == {'FINISHED'}
    assert len(list((tmp / "single").rglob("*.urdf"))) == 1
    assert export(tmp / "all") == {'FINISHED'}
    files = list((tmp / "all").rglob("*.urdf"))
    assert len(files) == 2
    before = {path: path.read_bytes() for path in files}
    for root in roots:
        root["model/name"] = "demo"
    assert export(tmp / "all") == {'CANCELLED'}
    assert all(path.read_bytes() == data for path, data in before.items())


def test_sensor(tmp):
    reset()
    sample = Path(__file__).parent / "api/test_data/example_mechanism/urdf/example_mechanism.urdf"
    assert load(sample) == {'FINISHED'}
    camera = bpy.data.objects["camera_in_z"]
    assert camera.parent.name == "end_effector"
    assert math.isclose(camera["opening_width"], 90)
    camera["opening_width"] = 72.0
    assert export(tmp / "sensor") == {'FINISHED'}
    urdf, = (tmp / "sensor").rglob("*.urdf")
    sensor, = Robot(inputfile=str(urdf)).sensors
    assert sensor.name == "camera_in_z" and sensor.link == "end_effector"
    assert math.isclose(sensor.opening_width, 72, abs_tol=0.001)


with tempfile.TemporaryDirectory() as output:
    directory = Path(output)
    source = directory / "demo.urdf"
    source.write_text(URDF)
    test_joints_and_poses(directory, source)
    test_copies(directory, source)
    test_models(directory, source)
    test_sensor(directory)
    print("Phobos IO tests passed:", bpy.app.version_string, addon.__file__)
