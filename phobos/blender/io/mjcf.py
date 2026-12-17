"""Export articulated Phobos models and selected Blender meshes as MJCF."""
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from . import mjcf_collision


def numbers(values):
    return " ".join(format(x, ".10g") for x in values)


def frame(obj):
    m = obj.matrix_world
    return Matrix.Translation(m.translation) @ m.to_quaternion().to_matrix().to_4x4()


def ancestor(obj):
    while obj and obj.phobostype != "link":
        obj = obj.parent
    return obj


def phobos_tree(root):
    while ancestor(root.parent):
        root = ancestor(root.parent)
    members = [root, *root.children_recursive]
    links = [o for o in members if o.phobostype == "link"]
    shapes = {o: [] for o in links}
    parents = {o: ancestor(o.parent) for o in links}
    joints = {}
    for o in members:
        if o.phobostype in {"visual", "collision", "inertial"} or (
                o.type == "MESH" and o.phobostype == "undefined"):
            shapes[ancestor(o)].append(o)
    for o in links:
        kind = o.get("joint/type", "fixed")
        if kind == "fixed":
            continue
        if kind not in {"revolute", "continuous", "hinge", "prismatic"}:
            raise ValueError(f"{o.name}: unsupported joint type {kind}")
        limits = None
        if kind != "continuous":
            limits = (o.get("joint/limits/lower"), o.get("joint/limits/upper"))
        joints[o] = (o.get("joint/name", o.name), o, o.get("joint/axis", (0, 0, 1)),
                     limits, "slide" if kind == "prismatic" else "hinge")
    return root.get("model/name") or root.name, shapes, parents, joints


def selected_tree(context, settings):
    meshes = {o for o in context.selected_objects if o.type == "MESH"}
    active = context.active_object
    parents, joints = {}, {}
    if settings.mjcf_mode == "MANUAL":
        if active not in meshes:
            raise ValueError("Select the moving mesh last")
        axis = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[settings.mjcf_axis]
        limits = (settings.mjcf_lower, settings.mjcf_upper) if settings.mjcf_limited else None
        joints[active] = (active.name + "_hinge", active, axis, limits, "hinge")
    else:
        constraints = []
        for obj in context.scene.objects:
            c = obj.rigid_body_constraint
            if c and c.enabled and c.type == "HINGE" and not (c.object1 and c.object2):
                if obj in context.selected_objects or c.object1 in meshes or c.object2 in meshes:
                    raise ValueError(f"{obj.name}: assign both hinge objects")
            if c and c.enabled and c.type == "HINGE" and c.object1 and c.object2:
                constraints.append((obj, c))
                if obj in context.selected_objects:
                    meshes.update((c.object1, c.object2))
        # Include the entire connected hinge chain, even for a single selected part.
        pending = list(constraints)
        while pending:
            before = len(pending)
            for obj, c in pending[:]:
                if c.object1 not in meshes and c.object2 not in meshes:
                    continue
                pending.remove((obj, c))
                parent, child = c.object1, c.object2
                if child.rigid_body and child.rigid_body.type == "PASSIVE":
                    parent, child = child, parent
                if child in parents or parent == child:
                    raise ValueError(f"{obj.name}: expected one parent per moving mesh")
                parents[child] = parent
                meshes.update((parent, child))
                limits = (c.limit_ang_z_lower, c.limit_ang_z_upper) if c.use_limit_ang_z else None
                axis = (0, 0, 1 if child == c.object2 else -1)
                joints[child] = (obj.name, obj, axis, limits, "hinge")
            if before == len(pending):
                break
    if not meshes:
        raise ValueError("Select a Phobos link, a mesh or a connected hinge")
    ordered = sorted(meshes, key=lambda o: o.name)
    return (active or ordered[0]).name, {o: [o] for o in ordered}, parents, joints


def constant_attribute(data, name, vector=False):
    """Read a uniform named field from evaluated geometry, never a node default."""
    attr = data.attributes.get(name)
    expected = "FLOAT_VECTOR" if vector else "FLOAT"
    if attr is None or attr.data_type != expected or not len(attr.data):
        raise ValueError(f"Expected non-empty {expected} attribute '{name}'")
    width = 3 if vector else 1
    values = np.empty(len(attr.data) * width, dtype=np.float32)
    attr.data.foreach_get("vector" if vector else "value", values)
    values = values.reshape(-1, width)
    if not np.isfinite(values).all() or not np.allclose(values, values[0], atol=1e-7, rtol=1e-6):
        raise ValueError(f"'{name}' must be constant and finite across the geometry")
    return Vector(values[0]) if vector else float(values[0, 0])


def geometry_nodes_tree(context, settings, graph):
    """Use one evaluated field carrier for a fixed base and a moving mesh."""
    base, child = settings.mjcf_fixed, settings.mjcf_moving
    source = settings.mjcf_attributes or child
    if not child or child.type != "MESH" or child == base or (base and base.type != "MESH"):
        raise ValueError("Choose a moving mesh and a different fixed mesh (or leave fixed blank)")
    for obj in (base, child, source):
        if obj and obj.name not in context.view_layer.objects:
            raise ValueError(f"{obj.name} must be in the active view layer")
    evaluated = source.evaluated_get(graph)
    geometry = evaluated.evaluated_geometry()
    components = [data for data in (geometry.mesh, geometry.pointcloud, geometry.curves)
                  if data is not None and data.attributes.get("hinge_position") is not None]
    if len(components) != 1:
        raise ValueError(f"{source.name}: store hinge_position on one geometry component "
                         "(e.g. Mesh Line with Count 1). Realize instances before output.")
    data = components[0]
    position = constant_attribute(data, "hinge_position", vector=True)
    axis = constant_attribute(data, "hinge_axis", vector=True)
    lower = constant_attribute(data, "hinge_lower")
    upper = constant_attribute(data, "hinge_upper")
    if settings.mjcf_input_angle == "degree":
        lower, upper = math.radians(lower), math.radians(upper)
    if lower >= upper:
        raise ValueError("hinge_lower must be smaller than hinge_upper")
    if settings.mjcf_space == "LOCAL":
        position = evaluated.matrix_world @ position
        axis = evaluated.matrix_world.to_3x3() @ axis
    if axis.length < 1e-8:
        raise ValueError("hinge_axis cannot be zero")
    # World-space pivot and axis are converted to body space by emit().
    joint = (child.name + "_hinge", Matrix.Translation(position), axis,
             (lower, upper), "hinge")
    shapes = {base: [base]} if base else {}
    shapes[child] = [child]
    return (base or child).name, shapes, {child: base}, {child: joint}


def add_inertial(body, obj, inverse, scale):
    mass = float(obj["mass"])
    xx, xy, xz, yy, yz, zz = obj["inertia"]
    tensor = np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]])
    local = inverse @ frame(obj)
    rotation = np.array(local.to_3x3())
    tensor = rotation @ tensor @ rotation.T
    eig = np.linalg.eigvalsh(tensor)
    if mass <= 0 or eig[0] <= 0 or eig[2] > eig[0] + eig[1] + 1e-10:
        raise ValueError(f"{obj.name}: invalid mass or inertia tensor")
    ET.SubElement(body, "inertial", pos=numbers(local.translation * scale),
                  mass=str(mass), fullinertia=numbers(tensor[[0,1,2,0,0,1], [0,1,2,1,2,2]]))


def add_mesh(assets, body, obj, inverse, scale, graph, name, collision, visual_only, hidden):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    if mesh is None:
        raise ValueError(f"{obj.name}: cannot convert to mesh")
    try:
        mesh.calc_loop_triangles()
        transform = inverse @ evaluated.matrix_world
        linear = transform.to_3x3()
        vertices = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", vertices)
        points = vertices.reshape(-1, 3) @ np.asarray(linear).T * scale
        if len(points) < 4 or not mesh.loop_triangles or not np.isfinite(points).all():
            raise ValueError(f"{obj.name}: expected a solid mesh")
        center = points.mean(axis=0)
        points -= center
        if np.linalg.matrix_rank(points) < 3:
            raise ValueError(f"{obj.name}: flat mesh, add thickness before export")
        faces = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
        mesh.loop_triangles.foreach_get("vertices", faces)
        if linear.determinant() < 0:
            faces = faces.reshape(-1, 3)[:, ::-1].ravel()
        ET.SubElement(assets, "mesh", name=name, inertia="convex",
                      vertex=numbers(points.ravel()), face=" ".join(map(str, faces)))
        material = obj.active_material
        rgba = list(material.diffuse_color if material else obj.color)
        if material and material.node_tree:
            for node in material.node_tree.nodes:
                if node.type in {"BSDF_PRINCIPLED", "EEVEE_SPECULAR"}:
                    socket = node.inputs.get("Base Color")
                    if socket and not socket.is_linked:
                        rgba = list(socket.default_value)
                        if "Alpha" in node.inputs:
                            rgba[3] = node.inputs["Alpha"].default_value
                        elif "Transparency" in node.inputs:
                            rgba[3] = 1 - node.inputs["Transparency"].default_value
                    break
        rgba = [min(1.0, max(0.0, v)) for v in rgba]
        if hidden:
            rgba[3] = 0
        ET.SubElement(assets, "material", name=name + "_mat", rgba=numbers(rgba))
        geom = ET.SubElement(body, "geom", name=name, type="mesh", mesh=name,
                             pos=numbers(np.array(transform.translation) * scale + center),
                             material=name + "_mat", group="3" if collision else "0")
        if visual_only:
            geom.attrib.update(contype="0", conaffinity="0", mass="0")
        elif obj.rigid_body and obj.rigid_body.type == "ACTIVE":
            geom.set("mass", str(obj.rigid_body.mass))
        return geom, points
    finally:
        evaluated.to_mesh_clear()


def export_asset(context):
    settings = context.scene.phobosexportsettings
    if not settings.path.strip() or (settings.path.startswith("//") and not bpy.data.filepath):
        raise ValueError("Choose an absolute export directory or save the .blend first")
    path = Path(bpy.path.abspath(settings.path))
    if not path.is_absolute():
        raise ValueError("Choose an absolute export directory")
    root = ancestor(context.active_object)
    graph = context.evaluated_depsgraph_get()
    if settings.mjcf_mode == "NODES":
        label, shapes, parents, joints = geometry_nodes_tree(context, settings, graph)
    elif settings.mjcf_mode == "AUTO" and root:
        label, shapes, parents, joints = phobos_tree(root)
    else:
        label, shapes, parents, joints = selected_tree(context, settings)
    prefix = re.sub(r"[^a-zA-Z0-9_-]+", "_", settings.mjcf_name.strip() or label).strip("_")[:64] or "asset"
    units = context.scene.unit_settings
    scale = units.scale_length if units.system != 'NONE' else 1.0
    collision_mode = "VISUAL"
    proxies = {}
    if settings.mjcf_mode == "NODES":
        collision_mode = settings.mjcf_collision_mode
        if collision_mode == "AUTO":
            matched = mjcf_collision.matches_box_lid(settings, graph, joints[settings.mjcf_moving])
            collision_mode = "SHELL" if matched else "VISUAL"
        if collision_mode == "SHELL" and not settings.mjcf_fixed:
            raise ValueError("Box + lid requires a fixed mesh")
        if collision_mode == "PROXY":
            proxies = mjcf_collision.proxy_sets(settings, context)
    library = ET.Element("mujoco")
    assets = ET.SubElement(library, "asset")
    model = ET.Element("mujoco", model=prefix)
    if settings.mjcf_angle == "radian":
        ET.SubElement(model, "compiler", angle="radian")
    ET.SubElement(model, "include", file="assets.xml")
    world = ET.SubElement(model, "worldbody")
    names = set()

    def unique(label):
        base = prefix + "_" + (re.sub(r"[^\w.-]+", "_", label) or "part")
        candidate = base
        i = 1
        while candidate in names:
            i += 1
            candidate = f"{base}_{i}"
        names.add(candidate)
        return candidate

    visited = set()
    body_names = {}

    def emit(obj, container, parent_inverse):
        visited.add(obj)
        matrix = frame(obj)
        inverse = matrix.inverted()
        local = parent_inverse @ matrix
        body = ET.SubElement(container, "body", name=unique(obj.name),
                             pos=numbers(local.translation * scale), quat=numbers(local.to_quaternion()))
        body_names[obj] = body.get("name")
        if obj in joints:
            label, pivot, axis, limits, kind = joints[obj]
            if isinstance(pivot, Matrix):
                pivot_local = inverse @ pivot
            else:
                pivot_local = Matrix.Identity(4) if pivot == obj else inverse @ frame(pivot)
            direction = pivot_local.to_3x3() @ Vector(axis)
            if direction.length < 1e-8:
                raise ValueError(f"{label}: joint axis cannot be zero")
            joint = ET.SubElement(body, "joint", name=unique(label), type=kind,
                                  pos=numbers(pivot_local.translation * scale),
                                  axis=numbers(direction.normalized()), limited="false")
            if limits is not None:
                low, high = limits
                if low is None or high is None or not low < high:
                    raise ValueError(f"{label}: lower limit must be smaller than upper limit")
                factor = 180 / math.pi if kind == "hinge" and settings.mjcf_angle == "degree" else 1
                joint.attrib.update(limited="true", range=numbers([low * factor, high * factor]))
            if collision_mode == "SHELL":
                # Stiffen the lid stop without changing the host simulation timestep.
                if limits is not None:
                    joint.attrib.update(solreflimit="0.004 1", solimplimit="0.99 0.999 0.001")
                if "joint/dynamics/damping" not in obj and settings.mjcf_lid_damping > 0:
                    joint.set("damping", str(settings.mjcf_lid_damping))
            for source, target in (("damping", "damping"), ("spring_stiffness", "stiffness"),
                                   ("friction", "frictionloss")):
                value = obj.get("joint/dynamics/" + source)
                if value is not None and value > 0:
                    joint.set(target, str(value))
        inertials = [o for o in shapes[obj] if o.phobostype == "inertial"]
        if len(inertials) > 1:
            raise ValueError(f"{obj.name}: combine inertials before exporting")
        if inertials:
            add_inertial(body, inertials[0], inverse, scale)
        geometry = [o for o in shapes[obj] if o not in inertials]
        independent = collision_mode in {"SHELL", "PROXY"}
        has_collision = independent or any(o.phobostype == "collision" for o in geometry)
        has_visual = any(o.phobostype != "collision" for o in geometry)
        for o in geometry:
            collision = not independent and o.phobostype == "collision"
            add_mesh(assets, body, o, inverse, scale, graph, unique(o.name), collision,
                     has_collision and not collision, collision and has_visual)
        if collision_mode == "SHELL":
            lid = obj == settings.mjcf_moving
            thickness = settings.mjcf_lid_thickness if lid else settings.mjcf_base_thickness
            if settings.mjcf_collision_mode == "AUTO":
                thickness = 0
            mjcf_collision.add_shell(obj, body, graph, inverse, scale, lid, thickness, unique)
        elif collision_mode == "PROXY":
            mjcf_collision.add_proxies(assets, body, obj, proxies[obj], inverse, scale, graph, unique, add_mesh)
        if obj in joints and not geometry and not inertials:
            raise ValueError(f"{obj.name}: moving link needs a mesh or an inertial")
        for child in shapes:
            if parents.get(child) == obj:
                emit(child, body, inverse)

    for o in shapes:
        if parents.get(o) is None:
            emit(o, world, Matrix.Identity(4))
    if len(visited) != len(shapes):
        raise ValueError("Hinge cycle detected: use a tree of parent and child bodies")
    if settings.mjcf_filter_hinges:
        mjcf_collision.exclude_hinges(model, body_names, parents, joints, settings.mjcf_mode == "MANUAL")
    if not len(assets):
        raise ValueError("No mesh geometry found under the active model")
    directory = path / (prefix + "_mjcf")
    i = 1
    while directory.exists():
        i += 1
        directory = path / f"{prefix}_mjcf_{i}"
    directory.mkdir(parents=True)
    for filename, element in (("assets.xml", library), ("model.xml", model)):
        ET.indent(element)
        ET.ElementTree(element).write(directory / filename, encoding="utf-8", xml_declaration=True)
    return directory / "model.xml", len(joints)
