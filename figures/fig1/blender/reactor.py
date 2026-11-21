"""Integral small modular reactor module (250 MWt class), quarter cutaway.

Illustrative geometry, not to scale. Accent (Okabe-Ito blue) marks the reactivity actuator: control rod
drive shafts and control rod assemblies. Run:
  Blender -b -P blender/reactor.py -- [preview]
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import common as C  # noqa: E402

PREVIEW = "preview" in sys.argv
AZ, EL = 28.0, 16.0
cam_dir = math.degrees(math.atan2(-math.cos(math.radians(AZ)), math.sin(math.radians(AZ))))
GAP = (cam_dir - 56, cam_dir + 56)

sc = C.reset(res=(1700, 2500) if not PREVIEW else (600, 920), samples=48 if PREVIEW else 256)
M = C.palette("reactor")
fuel = C.mat("fuel", "#ABA496", rough=0.5)
# vertical ridges on the assembly faces read as fuel-rod lattices at print size
_nt = fuel.node_tree
_bsdf = _nt.nodes["Principled BSDF"]
_tc = _nt.nodes.new("ShaderNodeTexCoord")
_wave = _nt.nodes.new("ShaderNodeTexWave")
_wave.wave_type = "BANDS"
_wave.bands_direction = "X"
_wave.inputs["Scale"].default_value = 26.0
_wave.inputs["Distortion"].default_value = 0.0
_bump = _nt.nodes.new("ShaderNodeBump")
_bump.inputs["Strength"].default_value = 0.35
_sep = _nt.nodes.new("ShaderNodeSeparateXYZ")
_add = _nt.nodes.new("ShaderNodeMath")
_add.operation = "ADD"
_comb = _nt.nodes.new("ShaderNodeCombineXYZ")
_nt.links.new(_tc.outputs["Object"], _sep.inputs[0])
_nt.links.new(_sep.outputs["X"], _add.inputs[0])
_nt.links.new(_sep.outputs["Y"], _add.inputs[1])
_nt.links.new(_add.outputs[0], _comb.inputs["X"])
_nt.links.new(_comb.outputs[0], _wave.inputs["Vector"])
_nt.links.new(_wave.outputs["Fac"], _bump.inputs["Height"])
_nt.links.new(_bump.outputs["Normal"], _bsdf.inputs["Normal"])
grid_m = C.mat("grid", "#8E949B", rough=0.35)
shell_c = C.mat("cnv_shell", "#AEB6BF", rough=0.36)
shell_r = C.mat("rpv_shell", "#D9DCE0", rough=0.38)
fuel_top = C.mat("fuel_top", "#9EA3AA", rough=0.4)
water = C.mat("coolant", "#CFE3EE", rough=0.2)


def ellipse_profile(R, z_bot, z_top, d_bot, d_top, n=28, r_eps=0.004):
    pts = []
    for k in range(n + 1):  # bottom head: pole -> equator
        t = math.pi / 2 * k / n
        pts.append((max(r_eps, R * math.sin(t)), z_bot - d_bot * math.cos(t)))
    for k in range(1, n + 1):  # top head: equator -> pole
        t = math.pi / 2 * k / n
        pts.append((max(r_eps, R * math.cos(t)), z_top + d_top * math.sin(t)))
    return pts


# ---------------------------------------------------------------- containment vessel
cnv = C.shell(ellipse_profile(1.30, 0.95, 6.75, 0.62, 0.72), shell_c, M["cut"], "containment",
              gap=GAP, thick=0.07)
flange_c = C.shell([(1.37, 4.84), (1.37, 4.98)], M["mid"], M["cut"], "cnv_flange", gap=GAP, thick=0.08)
# free-standing module: no support blocks, so the vessel fills its slot

# ---------------------------------------------------------------- reactor pressure vessel
rpv = C.shell(ellipse_profile(0.90, 1.25, 6.05, 0.48, 0.55), shell_r, M["cut"], "rpv",
              gap=GAP, thick=0.08)
flange_r = C.shell([(0.99, 4.55), (0.99, 4.70)], M["light"], M["cut"], "rpv_flange", gap=GAP, thick=0.10)

# ---------------------------------------------------------------- internals (intact)
C.shell([(0.70, 1.28), (0.70, 2.72)], M["light"], M["cut"], "core_barrel", gap=GAP, thick=0.05)
riser = C.shell([(0.40, 2.72), (0.40, 5.55), (0.46, 5.80)], M["white"], M["cut"], "riser", gap=GAP, thick=0.04)
C.cyl((0, 0, 1.24), 0.70, 0.06, M["mid"], name="support_plate", bev=0.006)
C.cyl((0, 0, 2.74), 0.70, 0.04, M["mid"], name="upper_plate", bev=0.004)

P, S = 0.19, 0.172
rodded = {(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 2), (-2, 2), (2, -2), (-2, -2)}
assemblies = []
for i in range(-3, 4):
    for j in range(-3, 4):
        if (i * P) ** 2 + (j * P) ** 2 <= 0.62 ** 2:
            x, y = i * P, j * P
            assemblies.append(C.box((x, y, 1.97), (S, S, 1.30), fuel, bev=0.004, name=f"fa_{i}_{j}"))
            C.box((x, y, 2.66), (S * 0.86, S * 0.86, 0.08), fuel_top, bev=0.004, name=f"nozzle_{i}_{j}")
            for zg in (1.52, 1.82, 2.12, 2.42):
                C.box((x, y, zg), (S + 0.008, S + 0.008, 0.035), grid_m, bev=0.003, name=f"grid_{i}_{j}_{zg}")

# helical steam generator, three interleaved coil layers in the downcomer annulus
for k, rad in enumerate((0.52, 0.60, 0.68, 0.76)):
    C.helix((0, 0), rad, 3.40, 5.26, 15 + k, 0.017, M["steel"], name=f"sg_coil_{k}", phase=k * 1.3)
C.shell([(0.80, 3.30), (0.80, 3.40)], M["mid"], M["cut"], "fw_plenum", gap=GAP, thick=0.10)
C.shell([(0.80, 5.28), (0.80, 5.38)], M["mid"], M["cut"], "steam_plenum", gap=GAP, thick=0.10)

# pressurizer baffle
C.cyl((0, 0, 5.98), 0.84, 0.035, M["mid"], name="pzr_baffle", bev=0.004)

# ---------------------------------------------------------------- reactivity actuator (accent)
cr_top = 7.02
for (i, j) in sorted(rodded):
    x, y = i * P, j * P
    inside = (x * x + y * y) ** 0.5 < 0.30
    z_head = 6.52 + 0.08 * (x * x + y * y) ** 0.5
    # drive housing above the RPV head (inside the containment)
    C.cyl((x, y, (z_head + cr_top) / 2 + 0.05), 0.045, cr_top - z_head, M["accent"], name=f"crdm_{i}_{j}",
          bev=0.006, verts=48)
    C.cyl((x, y, cr_top + 0.07), 0.06, 0.12, M["accent"], name=f"crdm_cap_{i}_{j}", bev=0.01, verts=48)
    # drive shaft down to the spider above the fuel assembly
    if inside:
        C.cyl((x, y, (z_head + 2.80) / 2), 0.016, z_head - 2.80, M["accent"], name=f"shaft_{i}_{j}", bev=0,
              verts=24)
    # spider hub + rodlets entering the assembly
    C.cyl((x, y, 2.86), 0.035, 0.06, M["accent"], name=f"hub_{i}_{j}", bev=0.004, verts=32)
    for a in range(4):
        ang = math.pi / 4 + a * math.pi / 2
        C.box((x + 0.035 * math.cos(ang), y + 0.035 * math.sin(ang), 2.86), (0.07, 0.012, 0.012),
              M["accent"], bev=0, name=f"vane_{i}_{j}_{a}", rot=(0, 0, ang))
        C.cyl((x + 0.06 * math.cos(ang), y + 0.06 * math.sin(ang), 2.80), 0.009, 0.16, M["accent"],
              name=f"rodlet_{i}_{j}_{a}", bev=0, verts=16)

# ---------------------------------------------------------------- nozzles through the containment
for z, tag in ((5.33, "steam"), (3.35, "feedwater")):
    for ang in (cam_dir + 150, cam_dir - 150):
        a = math.radians(ang)
        p0 = Vector((0.86 * math.cos(a), 0.86 * math.sin(a), z))
        p1 = Vector((1.62 * math.cos(a), 1.62 * math.sin(a), z))
        C.poly_tube([p0, p1], 0.055, M["mid"], name=f"{tag}_nozzle_{ang:.0f}")
        C.cyl(tuple(p1), 0.085, 0.05, M["mid"], name=f"{tag}_flange_{ang:.0f}", bev=0.005)
        bpy.context.object.rotation_euler = (0, math.pi / 2, a)


C.floor(0.95 - 0.62 - 0.004)
sc.view_settings.exposure = -0.35
if "lines" in sys.argv:
    C.freestyle(thickness=1.0 if PREVIEW else 7.0)  # about 0.06 mm at print size
C.lights((0, 0, 3.8), 7.5, key=1.0)
cam = C.camera(AZ, EL, (0, 0, 3.8), 9.0)
C.frame(cam, margin=1.16)

anch = {
    "rods": (0.0, 0.0, 6.95),
    "crdm_top": (0.19, 0.0, 7.40),
    "shaft": (0.0, -0.19, 4.2),
    "core": (0.19 * math.cos(math.radians(cam_dir)) * 2.4, 0.19 * math.sin(math.radians(cam_dir)) * 2.4, 1.9),
    "sg": (0.63 * math.cos(math.radians(cam_dir + 40)), 0.63 * math.sin(math.radians(cam_dir + 40)), 4.4),
    "riser": (0.0, 0.0, 3.2),
    "vessel": (1.30 * math.cos(math.radians(cam_dir + 70)), 1.30 * math.sin(math.radians(cam_dir + 70)), 5.6),
    "spider": (0.19, 0.0, 2.86),
    "base": (0, 0, 0),
    "top": (0, 0, 7.55),
}
C.anchors(anch, C.RENDERS / ("reactor_preview.json" if PREVIEW else "reactor.json"))
C.render(C.RENDERS / ("reactor_preview.png" if PREVIEW else "reactor.png"))
if not PREVIEW:
    C.save_blend(C.RENDERS / "reactor.blend")
