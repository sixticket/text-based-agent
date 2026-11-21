"""Shared Blender studio for the three Fig. 1 illustrations.

One camera language, one lighting rig, one material set. Each device gets exactly one accent colour, on
the component the model actuates (control rods, fuel and feedwater, pump), in the Okabe-Ito hue that
Fig. 3 uses for that domain. Everything else is neutral.
"""
import json
import math
from pathlib import Path

import bmesh
import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Euler, Matrix, Vector

ROOT = Path(__file__).resolve().parent.parent
RENDERS = ROOT / "renders"
RENDERS.mkdir(exist_ok=True)


def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple((x / 12.92) if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


ACCENT = {"reactor": "#0072B2", "turbine": "#D55E00", "generator": "#009E73"}


# ------------------------------------------------------------------ scene
def reset(res=(2400, 1600), samples=160):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "METAL"
    prefs.refresh_devices()
    for d in prefs.devices:
        d.use = d.type == "METAL"
    sc.cycles.device = "GPU"
    sc.cycles.samples = samples
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.01
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 8
    sc.cycles.transparent_max_bounces = 16
    sc.cycles.transmission_bounces = 12
    sc.cycles.sample_clamp_indirect = 3.0
    sc.render.film_transparent = True
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.resolution_percentage = 100
    sc.render.filter_size = 1.2
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.render.image_settings.color_depth = "16"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.look = "None"
    sc.view_settings.exposure = 0.0
    sc.view_settings.gamma = 1.0
    w = bpy.data.worlds.new("studio")
    sc.world = w
    nt = w.node_tree
    bg = nt.nodes["Background"]
    # vertical gradient environment: brighter overhead, so painted surfaces read with a soft top light
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (0.50, 0.52, 0.55, 1)
    ramp.color_ramp.elements[1].position = 0.75
    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1)
    mapr = nt.nodes.new("ShaderNodeMapRange")
    mapr.inputs["From Min"].default_value = -1
    mapr.inputs["From Max"].default_value = 1
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], mapr.inputs["Value"])
    nt.links.new(mapr.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 0.55
    return sc


# ------------------------------------------------------------------ materials
_MATS = {}


def mat(name, color, rough=0.5, metal=0.0, trans=0.0, ior=1.45, alpha=1.0, emit=0.0, coat=0.0,
        spec=0.5):
    if name in _MATS:
        return _MATS[name]
    m = bpy.data.materials.new(name)
    p = m.node_tree.nodes["Principled BSDF"]
    col = srgb(color) if isinstance(color, str) else color
    p.inputs["Base Color"].default_value = (*col, 1)
    p.inputs["Roughness"].default_value = rough
    p.inputs["Metallic"].default_value = metal
    p.inputs["Transmission Weight"].default_value = trans
    p.inputs["IOR"].default_value = ior
    p.inputs["Alpha"].default_value = alpha
    p.inputs["Coat Weight"].default_value = coat
    p.inputs["Specular IOR Level"].default_value = spec
    if emit:
        p.inputs["Emission Color"].default_value = (*col, 1)
        p.inputs["Emission Strength"].default_value = emit
    m.diffuse_color = (*col, 1)
    _MATS[name] = m
    return m


def palette(domain):
    return dict(
        white=mat("white", "#EEEEEC", rough=0.42),
        paper=mat("paper", "#F4F3F0", rough=0.55),
        light=mat("light", "#D5D8DC", rough=0.40),
        mid=mat("mid", "#A7ACB3", rough=0.38),
        steel=mat("steel", "#C4C8CD", rough=0.28, metal=0.55),
        dark=mat("dark", "#3A3F46", rough=0.45),
        ink=mat("ink", "#1F2328", rough=0.5),
        cut=mat("cut", "#E6D3BA", rough=0.8),
        accent=mat("accent", ACCENT[domain], rough=0.35, coat=0.25),
        accent_soft=mat("accent_soft", ACCENT[domain], rough=0.45, spec=0.3),
    )


def assign(ob, m):
    if ob.type in ("MESH", "CURVE"):
        ob.data.materials.clear()
        ob.data.materials.append(m)
    return ob


# ------------------------------------------------------------------ geometry
def smooth(ob, angle=35):
    if ob.type == "MESH":
        for p in ob.data.polygons:
            p.use_smooth = True
        if hasattr(ob.data, "set_sharp_from_angle"):
            ob.data.set_sharp_from_angle(angle=math.radians(angle))
    return ob


def bevel(ob, w=0.01, seg=3, angle=40):
    b = ob.modifiers.new("bevel", "BEVEL")
    b.width = w
    b.segments = seg
    b.limit_method = "ANGLE"
    b.angle_limit = math.radians(angle)
    b.harden_normals = True
    b.use_clamp_overlap = True
    return ob


def cyl(loc, r, h, m, axis="Z", verts=96, bev=0.01, name="cyl", r2=None):
    rot = {"Z": (0, 0, 0), "X": (0, math.pi / 2, 0), "Y": (math.pi / 2, 0, 0)}[axis]
    if r2 is None:
        bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=h, location=loc, rotation=rot)
    else:
        bpy.ops.mesh.primitive_cone_add(vertices=verts, radius1=r, radius2=r2, depth=h, location=loc,
                                        rotation=rot)
    ob = bpy.context.object
    ob.name = name
    assign(ob, m)
    smooth(ob)
    if bev:
        bevel(ob, bev)
    return ob


def box(loc, dims, m, bev=0.012, name="box", rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    ob = bpy.context.object
    ob.name = name
    ob.scale = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign(ob, m)
    smooth(ob)
    if bev:
        bevel(ob, bev)
    return ob


def sphere(loc, r, m, name="sph", scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=96, ring_count=48)
    ob = bpy.context.object
    ob.name = name
    ob.scale = scale
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    assign(ob, m)
    smooth(ob, 80)
    return ob


def lathe(profile, m, name="lathe", verts=128, loc=(0, 0, 0), solidify=0.0):
    """Revolve a (r, z) polyline about Z."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    prev = None
    rings = []
    for (r, z) in profile:
        ring = [bm.verts.new((r * math.cos(2 * math.pi * k / verts), r * math.sin(2 * math.pi * k / verts), z))
                for k in range(verts)]
        rings.append(ring)
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(verts):
            bm.faces.new((a[k], a[(k + 1) % verts], b[(k + 1) % verts], b[k]))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.location = loc
    assign(ob, m)
    smooth(ob, 60)
    if solidify:
        s = ob.modifiers.new("solid", "SOLIDIFY")
        s.thickness = solidify
        s.offset = -1
        s.use_even_offset = True
    return ob


def tube(points, r, m, name="tube", res=24, closed=False, cap=True, handles="AUTO"):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.resolution_u = res
    cu.bevel_depth = r
    cu.bevel_resolution = 8
    cu.use_fill_caps = cap
    sp = cu.splines.new("BEZIER")
    sp.bezier_points.add(len(points) - 1)
    for bp, p in zip(sp.bezier_points, points):
        bp.co = p
        bp.handle_left_type = handles
        bp.handle_right_type = handles
    sp.use_cyclic_u = closed
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    assign(ob, m)
    return ob


def poly_tube(points, r, m, name="ptube", corner=0.12, res=10):
    """Pipe along straight segments with rounded elbows (industrial piping)."""
    pts = [Vector(p) for p in points]
    path = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        d1 = (b - a).normalized()
        d2 = (c - b).normalized()
        rr = min(corner, (b - a).length / 2, (c - b).length / 2)
        p1 = b - d1 * rr
        p2 = b + d2 * rr
        for k in range(res + 1):
            t = k / res
            q = (1 - t) ** 2 * p1 + 2 * (1 - t) * t * b + t * t * p2
            path.append(q)
    path.append(pts[-1])
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 8
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(path) - 1)
    for p, q in zip(sp.points, path):
        p.co = (q.x, q.y, q.z, 1)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    assign(ob, m)
    return ob


def helix(center, radius, z0, z1, turns, r, m, name="helix", phase=0.0, pts_per_turn=48):
    n = int(turns * pts_per_turn)
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = r
    cu.bevel_resolution = 6
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(n)
    for k in range(n + 1):
        t = k / n
        a = phase + 2 * math.pi * turns * t
        sp.points[k].co = (center[0] + radius * math.cos(a), center[1] + radius * math.sin(a),
                           z0 + (z1 - z0) * t, 1)
    ob = bpy.data.objects.new(name, cu)
    bpy.context.collection.objects.link(ob)
    assign(ob, m)
    return ob


def to_mesh(ob):
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.convert(target="MESH")
    return bpy.context.object


def cut(ob, cutter, cut_mat=None, apply=True):
    """Boolean difference; faces created by the cut get cut_mat."""
    if ob.type == "CURVE":
        ob = to_mesh(ob)
    if cut_mat is not None and cut_mat.name not in [s.name for s in ob.data.materials if s]:
        ob.data.materials.append(cut_mat)
    mod = ob.modifiers.new("cut", "BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = cutter
    mod.solver = "EXACT"
    if cut_mat is not None:
        mod.material_mode = "TRANSFER"
        cutter.data.materials.clear()
        cutter.data.materials.append(cut_mat)
    if apply:
        bpy.context.view_layer.objects.active = ob
        # bevel modifiers must come after the boolean to round the cut edge as well
        order = [m.name for m in ob.modifiers]
        if "bevel" in order:
            bpy.ops.object.modifier_move_to_index(modifier="cut", index=0)
        bpy.ops.object.modifier_apply(modifier="cut")
    return ob


def cutter_box(loc, dims, rot=(0, 0, 0), name="cutter"):
    bpy.ops.mesh.primitive_cube_add(size=1, location=loc, rotation=rot)
    ob = bpy.context.object
    ob.name = name
    ob.scale = dims
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    ob.hide_render = True
    ob.hide_viewport = True
    return ob


def join(obs, name):
    obs = [o for o in obs if o is not None]
    bpy.ops.object.select_all(action="DESELECT")
    for o in obs:
        if o.type == "CURVE":
            o = to_mesh(o)
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]
    bpy.ops.object.join()
    ob = bpy.context.object
    ob.name = name
    return ob


# ------------------------------------------------------------------ studio
def lights(center, extent, key=1.0):
    c = Vector(center)

    def area(name, off, energy, size, color=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = "DISK"
        ld.size = size * extent
        ld.energy = energy * extent * extent * key
        ld.color = color
        ob = bpy.data.objects.new(name, ld)
        bpy.context.collection.objects.link(ob)
        ob.location = c + Vector(off) * extent
        ob.rotation_euler = (c - ob.location).to_track_quat("-Z", "Y").to_euler()
        return ob

    area("key", (-1.4, -1.5, 2.0), 150, 1.3, (1.0, 0.97, 0.93))
    area("fill", (1.9, -1.0, 0.6), 18, 2.4, (0.90, 0.95, 1.0))
    area("rim", (0.8, 2.0, 1.8), 70, 0.9, (1.0, 1.0, 1.0))


def floor(z, size=200, shadow=True):
    bpy.ops.mesh.primitive_plane_add(size=size, location=(0, 0, z))
    ob = bpy.context.object
    ob.name = "shadow_floor"
    ob.is_shadow_catcher = shadow
    assign(ob, mat("floor", "#FFFFFF", rough=0.9))
    return ob


def camera(azimuth_deg, elevation_deg, target, ortho_scale, dist=40):
    cam_d = bpy.data.cameras.new("cam")
    cam_d.type = "ORTHO"
    cam_d.sensor_fit = "HORIZONTAL"
    cam_d.ortho_scale = ortho_scale
    cam_d.clip_end = 500
    cam = bpy.data.objects.new("cam", cam_d)
    bpy.context.collection.objects.link(cam)
    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    t = Vector(target)
    cam.location = t + dist * Vector((math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), math.sin(el)))
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam
    return cam


def frame(cam, objs=None, margin=1.06):
    """Fit ortho scale and shift to the projected bounding boxes of visible objects."""
    sc = bpy.context.scene
    bpy.context.view_layer.update()
    objs = objs or [o for o in sc.objects if o.type in ("MESH", "CURVE") and not o.hide_render
                    and not o.is_shadow_catcher]
    pts = []
    dg = bpy.context.evaluated_depsgraph_get()
    for o in objs:
        oe = o.evaluated_get(dg)
        try:
            me = oe.to_mesh()
        except RuntimeError:
            continue
        mw = oe.matrix_world
        step = max(1, len(me.vertices) // 4000)
        vs = me.vertices
        for k in range(0, len(vs), step):
            pts.append(mw @ vs[k].co)
        oe.to_mesh_clear()
    inv = cam.matrix_world.inverted()
    loc = [inv @ p for p in pts]
    xs = [p.x for p in loc]
    ys = [p.y for p in loc]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    aspect = sc.render.resolution_x / sc.render.resolution_y
    scale = max(w, h * aspect) * margin
    cam.data.ortho_scale = scale
    cam.data.shift_x = cx / scale
    cam.data.shift_y = cy / scale
    return scale


def anchors(named, path):
    sc = bpy.context.scene
    bpy.context.view_layer.update()
    W, H = sc.render.resolution_x, sc.render.resolution_y
    out = {"size": [W, H]}
    for k, p in named.items():
        v = world_to_camera_view(sc, sc.camera, Vector(p))
        out[k] = [round(v.x * W, 1), round((1 - v.y) * H, 1)]
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    return out


def freestyle(thickness=1.6, crease=140, color=(0.12, 0.13, 0.15), alpha=0.85):
    sc = bpy.context.scene
    sc.render.use_freestyle = True
    sc.render.line_thickness_mode = "ABSOLUTE"
    sc.render.line_thickness = thickness
    vl = bpy.context.view_layer
    vl.use_freestyle = True
    fs = vl.freestyle_settings
    fs.crease_angle = math.radians(crease)
    ls = fs.linesets[0] if len(fs.linesets) else fs.linesets.new("lines")
    ls.select_by_visibility = True
    ls.visibility = "VISIBLE"
    ls.select_silhouette = True
    ls.select_border = True
    ls.select_crease = True
    ls.select_material_boundary = False
    ls.select_external_contour = True
    style = ls.linestyle
    if style is None:
        style = bpy.data.linestyles.new("fig1_lines")
        ls.linestyle = style
    style.color = color
    style.alpha = alpha
    style.thickness = 1.0
    style.caps = "ROUND"
    style.chaining = "PLAIN"


def render(path):
    sc = bpy.context.scene
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def save_blend(path):
    bpy.ops.wm.save_as_mainfile(filepath=str(path))


def shell(profile, m, cut_m, name="shell", verts=160, gap=None, thick=0.05, loc=(0, 0, 0), cap_top=False):
    """Revolve (r, z) about Z over 360 deg minus an angular gap (deg, deg) and give it wall thickness.
    The wall faces exposed by the gap receive cut_m (technical cutaway convention)."""
    a0, a1 = (0.0, 360.0) if gap is None else (gap[1], gap[0] + 360.0)
    full = gap is None
    n = verts if full else max(8, int(verts * (a1 - a0) / 360.0))
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    rings = []
    for (r, z) in profile:
        ring = []
        for k in range(n if full else n + 1):
            a = math.radians(a0 + (a1 - a0) * k / n)
            ring.append(bm.verts.new((r * math.cos(a), r * math.sin(a), z)))
        rings.append(ring)
    for a, b in zip(rings[:-1], rings[1:]):
        rng = range(n) if full else range(n)
        for k in rng:
            k2 = (k + 1) % n if full else k + 1
            try:
                bm.faces.new((a[k], a[k2], b[k2], b[k]))
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    ob.location = loc
    ob.data.materials.append(m)
    ob.data.materials.append(cut_m)
    for p in ob.data.polygons:
        p.use_smooth = True
    s = ob.modifiers.new("solid", "SOLIDIFY")
    s.thickness = thick
    s.offset = -1
    s.use_even_offset = True
    s.use_rim = True
    s.material_offset_rim = 1
    return apply_all(ob, angle=40)


def apply_all(ob, angle=40):
    """Bake modifiers into the mesh, then shade smooth with sharp edges above `angle`."""
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.convert(target="MESH")
    ob = bpy.context.object
    for p in ob.data.polygons:
        p.use_smooth = True
    if hasattr(ob.data, "set_sharp_from_angle"):
        ob.data.set_sharp_from_angle(angle=math.radians(angle))
    return ob
