"""Independent MuJoCo collision geoms for evaluated Blender meshes."""
import math
import xml.etree.ElementTree as ET

import numpy as np


def _bounds(obj, graph, inverse, scale):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.data
    if mesh is None or not len(mesh.vertices):
        raise ValueError(f"{obj.name}: no evaluated mesh for collision")
    xyz = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", xyz)
    matrix = inverse @ evaluated.matrix_world
    xyz = (xyz.reshape(-1, 3) @ np.asarray(matrix.to_3x3()).T + np.asarray(matrix.translation)) * scale
    if not np.isfinite(xyz).all():
        raise ValueError(f"{obj.name}: invalid collision bounds")
    return xyz.min(0), xyz.max(0)


def _walls(obj, graph, inverse, scale, lid, override):
    """Thin local boxes. The lid is open on its bottom and +Y hinge side."""
    lo, hi = _bounds(obj, graph, inverse, scale)
    mods = [m for m in obj.evaluated_get(graph).modifiers if m.type == 'SOLIDIFY' and m.show_viewport]
    if override > 0:
        t = np.full(3, override * scale)
    elif mods:
        t = np.abs(np.asarray(obj.matrix_world.to_scale())) * abs(mods[-1].thickness) * scale
    else:
        raise ValueError(f"{obj.name}: set a positive wall thickness or use Solidify")
    if np.any(t <= 0) or np.any(2 * t >= hi - lo):
        raise ValueError(f"{obj.name}: invalid wall thickness for box dimensions")
    x, y, z = lo
    X, Y, Z = hi
    dx, dy, dz = t
    if lid:
        yield 'top', (x, y, Z-dz), (X, Y, Z)
        Z -= dz
    else:
        yield 'bottom', (x, y, z), (X, Y, z+dz)
        z += dz
        yield 'back', (x, Y-dy, z), (X, Y, Z)
        Y -= dy
    yield 'front', (x, y, z), (X, y+dy, Z)
    yield 'left', (x, y+dy, z), (x+dx, Y, Z)
    yield 'right', (X-dx, y+dy, z), (X, Y, Z)


def _numbers(values):
    return " ".join(format(x, ".10g") for x in values)


def _mass(obj, components):
    # Distribute the Blender body's total mass by volume, never per visual.
    rigid = obj.rigid_body
    if rigid and rigid.type == "ACTIVE":
        volume = sum(v for _, v in components)
        if not math.isfinite(volume) or volume <= 0:
            raise ValueError(f"{obj.name}: invalid collision volume")
        for geom, v in components:
            geom.set("mass", str(float(rigid.mass * v / volume)))


def add_shell(obj, body, graph, inverse, scale, lid, override, unique):
    components = []
    for side, lo, hi in _walls(obj, graph, inverse, scale, lid, override):
        center = (np.array(lo) + hi) / 2
        size = (np.array(hi) - lo) / 2
        geom = ET.SubElement(body, "geom", name=unique(obj.name + "_collision_" + side),
                             type="box", size=_numbers(size), pos=_numbers(center),
                             group="3", rgba="0 0 0 0")
        components.append((geom, 8 * np.prod(size)))
    _mass(obj, components)


def proxy_sets(settings, context):
    groups = [(settings.mjcf_fixed, settings.mjcf_fixed_collisions),
              (settings.mjcf_moving, settings.mjcf_moving_collisions)]
    result = {}
    seen = {settings.mjcf_fixed, settings.mjcf_moving, settings.mjcf_attributes}
    for owner, collection in groups:
        if not owner:
            continue
        if not collection:
            raise ValueError(f"{owner.name}: select a collision collection")
        parts = sorted((o for o in collection.all_objects if o.type == "MESH"), key=lambda o: o.name)
        if not parts:
            raise ValueError(f"{collection.name}: add one mesh per convex part")
        for part in parts:
            if part in seen or part.name not in context.view_layer.objects:
                raise ValueError(f"{part.name}: use separate collision meshes in the current view layer")
            seen.add(part)
        result[owner] = parts
    return result


def add_proxies(assets, body, obj, parts, inverse, scale, graph, unique, add_mesh):
    from scipy.spatial import ConvexHull, QhullError
    components = []
    for part in parts:
        name = unique(obj.name + "_collision_" + part.name)
        geom, vertices = add_mesh(assets, body, part, inverse, scale, graph, name, True, False, True)
        geom.attrib.pop("mass", None)
        try:
            volume = ConvexHull(vertices).volume
        except QhullError as exc:
            raise ValueError(f"{part.name}: collision proxy needs nonzero volume") from exc
        components.append((geom, volume))
    _mass(obj, components)


def exclude_hinges(model, body_names, parents, joints, manual):
    contact = None
    for child, joint in joints.items():
        if joint[-1] != "hinge":
            continue
        parent = parents.get(child)
        if parent is None and manual and len(body_names) == 2:
            parent = next(o for o in body_names if o != child)
        if parent is None:
            continue
        if contact is None:
            contact = ET.SubElement(model, "contact")
        ET.SubElement(contact, "exclude", body1=body_names[parent], body2=body_names[child])

def matches_box_lid(settings, graph, joint):
    """Recognize a rectangular open base and a three-sided lid at the rear edge."""
    base, lid = settings.mjcf_fixed, settings.mjcf_moving
    if not base:
        return False
    for obj, missing in ((base, {5}), (lid, {3, 4})):
        e = obj.evaluated_get(graph)
        if not any(m.type == "SOLIDIFY" and m.show_viewport for m in e.modifiers):
            return False
        if min(e.matrix_world.to_scale()) <= 0 or e.matrix_world.to_3x3().determinant() <= 0:
            return False
        # A substantial face must exist on each closed outer plane.
        corners = np.asarray(e.bound_box)
        lo, hi = corners.min(0), corners.max(0)
        size = hi - lo
        if np.any(size <= 0):
            return False
        planes = set()
        for face in e.data.polygons:
            axis = int(np.argmax(np.abs(face.normal)))
            if abs(face.normal[axis]) < 0.999 or face.area < 0.25 * np.prod(size) / size[axis]:
                continue
            for sign, bound in enumerate((lo, hi)):
                if abs(face.center[axis] - bound[axis]) < size[axis] * 0.002:
                    planes.add(2 * axis + sign)
        if planes != set(range(6)) - missing:
            return False
    inv = lid.matrix_world.inverted_safe()
    pivot = inv @ joint[1].translation
    axis = (inv.to_3x3() @ joint[2]).normalized()
    return (abs(axis.x) > 0.999 and abs(pivot.y - hi[1]) < size[1] * 0.02 and
            abs(pivot.z - hi[2]) < size[2] * 0.05)
