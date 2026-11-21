"""Drum-boiler Rankine cycle: furnace with burners, steam drum, turbine (cutaway), generator,
condenser and feedwater pump.

Illustrative geometry, not to scale. Accent (Okabe-Ito vermillion) marks the two actuated flows:
the fuel line with its control valve and burners, and the feedwater pump, valve and line.
  Blender -b -P blender/rankine.py -- [preview] [lines]
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import common as C  # noqa: E402

PREVIEW = "preview" in sys.argv
AZ, EL = 28.0, 20.0
sc = C.reset(res=(2700, 1700) if not PREVIEW else (960, 600), samples=48 if PREVIEW else 256)
M = C.palette("turbine")


def flame_mat(name, hot, edge, strength):
    m = bpy.data.materials.new(name)
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.35
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*C.srgb(hot), 1)
    ramp.color_ramp.elements[1].color = (*C.srgb(edge), 1)
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = strength
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lw.outputs["Facing"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
    fr = nt.nodes.new("ShaderNodeMapRange")
    fr.inputs["From Min"].default_value = 0.55
    fr.inputs["From Max"].default_value = 0.95
    nt.links.new(lw.outputs["Facing"], fr.inputs["Value"])
    nt.links.new(fr.outputs["Result"], mix.inputs["Fac"])
    nt.links.new(em.outputs[0], mix.inputs[1])
    nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs["Surface"])
    return m


flame = flame_mat("flame", "#EFE7D6", "#E3D6BD", 0.9)
flame_core = flame_mat("flame_core", "#FCF3DA", "#F4DDA6", 2.0)
tubes_m = C.mat("waterwall", "#B8BEC6", rough=0.32, metal=0.35)
blade_m = C.mat("blade", "#C9CED4", rough=0.25, metal=0.7)
panel = C.mat("panel", "#E4E6E9", rough=0.45)
gen_m = C.mat("gen", "#7F8791", rough=0.40)
found = C.mat("foundation", "#CFCCC6", rough=0.8)

# ---------------------------------------------------------------- boiler (front wall removed)
BX0, BX1, BY0, BY1, BZ0, BZ1 = -5.2, -3.0, -0.85, 0.85, 0.0, 3.7
T = 0.09


def wall(x0, x1, y0, y1, z0, z1, name, m=panel, cut_front=True):
    ob = C.box(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), (x1 - x0, y1 - y0, z1 - z0), m, bev=0.008, name=name)
    if cut_front:  # exposed wall section on the removed front face
        C.box(((x0 + x1) / 2, y0 - 0.004, (z0 + z1) / 2), (x1 - x0 + 0.002, 0.012, z1 - z0 + 0.002), M["cut"],
              bev=0, name=name + "_cut")
    return ob


wall(BX0, BX0 + T, BY0, BY1, BZ0, BZ1, "wall_left")
wall(BX1 - T, BX1, BY0, BY1, BZ0, BZ1, "wall_right")
wall(BX0, BX1, BY1 - T, BY1, BZ0, BZ1, "wall_back", cut_front=False)
wall(BX0, BX1, BY0, BY1, BZ1 - T, BZ1, "roof")
wall(BX0, BX1, BY0, BY1, BZ0, BZ0 + 0.22, "hearth", m=M["mid"])
# exterior ribs on the visible right wall (buckstays)
for z in (0.8, 1.6, 2.4, 3.2):
    C.box((BX1 + 0.03, 0.0, z), (0.05, BY1 - BY0 + 0.06, 0.07), M["mid"], bev=0.005, name=f"buckstay_{z}")
# water-wall tubes lining the back and side walls
n_back = 22
for k in range(n_back):
    x = BX0 + 0.16 + (BX1 - BX0 - 0.32) * k / (n_back - 1)
    C.cyl((x, BY1 - T - 0.045, (BZ0 + 0.22 + BZ1 - T) / 2), 0.036, BZ1 - T - BZ0 - 0.22, tubes_m, bev=0,
          verts=20, name=f"ww_back_{k}")
for k in range(10):
    y = BY0 + 0.18 + (BY1 - BY0 - 0.36) * k / 9
    C.cyl((BX0 + T + 0.045, y, (BZ0 + 0.22 + BZ1 - T) / 2), 0.036, BZ1 - T - BZ0 - 0.22, tubes_m, bev=0,
          verts=20, name=f"ww_left_{k}")
# burners on the left wall, firing across the furnace toward the viewer's right
BURN_Y = (-0.42, 0.0, 0.42)
for k, y in enumerate(BURN_Y):
    C.cyl((BX0 + T + 0.02, y, 0.66), 0.10, 0.10, M["accent"], axis="X", bev=0.01, name=f"burner_{k}")
    if k == 1:  # one faint flame on the middle burner is enough to read as a fired furnace
        fl = C.cyl((BX0 + T + 0.50, y, 0.66), 0.13, 0.85, flame, axis="X", r2=0.02, bev=0, name=f"flame_{k}",
                   verts=48)
        fl.rotation_euler = (0, math.pi / 2, 0)

# steam drum on the roof, with downcomers
C.cyl((-4.1, 0.0, BZ1 + 0.45), 0.34, 2.0, M["light"], axis="X", bev=0.02, name="drum")
for x in (-5.05, -3.15):
    C.sphere((x, 0.0, BZ1 + 0.45), 0.34, M["light"], name=f"drum_end_{x}", scale=(0.45, 1, 1))
for x in (-4.8, -3.4):
    C.box((x, 0.0, BZ1 + 0.12), (0.12, 0.5, 0.24), M["mid"], bev=0.01, name=f"drum_saddle_{x}")
for y in (-0.55, 0.55):
    C.poly_tube([(-5.25 - 0.08, y * 0.6, BZ1 + 0.3), (-5.42, y * 0.6, BZ1 + 0.3), (-5.42, y * 0.6, 0.3),
                 (-5.2, y * 0.6, 0.3)], 0.055, tubes_m, name=f"downcomer_{y}", corner=0.14)

# ---------------------------------------------------------------- fuel supply (accent)
FX = BX0 - 0.24
C.poly_tube([(FX, 0.42, 0.66), (FX, -1.35, 0.66), (FX, -1.35, 0.30), (FX, -1.95, 0.30)], 0.06, M["accent"],
            name="fuel_header", corner=0.18)
for y in BURN_Y:
    C.poly_tube([(FX, y, 0.66), (BX0 + T + 0.03, y, 0.66)], 0.038, M["accent"], name=f"fuel_branch_{y}")
FVY = -1.35
C.box((FX, FVY + 0.02, 0.30), (0.30, 0.34, 0.28), M["accent"], bev=0.03, name="fuel_valve_body")
C.cyl((FX, FVY + 0.02, 0.60), 0.045, 0.34, M["dark"], bev=0.006, name="fuel_valve_stem")
C.cyl((FX, FVY + 0.02, 0.82), 0.19, 0.13, M["accent"], bev=0.03, name="fuel_valve_actuator")

# ---------------------------------------------------------------- turbine (upper-front quarter removed)
TZ = 1.75
C.box((0.9, 0.0, 0.62), (4.8, 1.7, 0.24), found, bev=0.02, name="turbine_deck")
for x in (-1.2, 0.9, 3.0):
    for y in (-0.6, 0.6):
        C.box((x, y, 0.25), (0.26, 0.26, 0.50), found, bev=0.015, name=f"deck_col_{x}_{y}")
casing_prof = [(0.26, -1.55), (0.58, -1.40), (0.62, -0.60), (0.80, -0.35), (0.86, 0.55), (1.02, 0.80),
               (1.06, 1.45), (0.36, 1.62)]
casing = C.shell(casing_prof, M["white"], M["cut"], "casing", gap=(225 - 62, 225 + 62), thick=0.06, verts=180)
casing.rotation_euler = (0, math.pi / 2, 0)
casing.location = (0.0, 0.0, TZ)
# horizontal joint flange on the intact lower half
flange = C.shell([(1.10, 0.0), (1.10, 0.001)], M["mid"], M["cut"], "joint", gap=None, thick=0.0)
bpy.data.objects.remove(flange, do_unlink=True)
# rotor
C.cyl((0.1, 0.0, TZ), 0.10, 4.1, M["steel"], axis="X", bev=0.01, name="shaft")
rows = [(-1.25, 0.34), (-0.98, 0.38), (-0.72, 0.42), (-0.20, 0.55), (0.12, 0.60), (0.44, 0.66),
        (0.95, 0.80), (1.28, 0.86)]
for ri, (x, tip) in enumerate(rows):
    C.cyl((x, 0.0, TZ), 0.20, 0.10, M["steel"], axis="X", bev=0.008, name=f"disc_{ri}")
    nb = 34
    parts = []
    for b in range(nb):
        a = 2 * math.pi * b / nb
        L = tip - 0.20
        rc = 0.20 + L / 2
        ob = C.box((x, rc * math.cos(a), TZ + rc * math.sin(a)), (0.055, 0.012 + 0.012 * (ri / 7), L), blade_m,
                   bev=0, name=f"blade_{ri}_{b}")
        ob.rotation_euler = (a - math.pi / 2, math.radians(28), 0)
        parts.append(ob)
    C.join(parts, f"row_{ri}")
# bearing pedestals
for x in (-1.75, 1.85):
    C.box((x, 0.0, 1.35), (0.34, 0.62, 0.52), M["mid"], bev=0.02, name=f"bearing_{x}")
    C.cyl((x, 0.0, TZ), 0.19, 0.30, M["mid"], axis="X", bev=0.015, name=f"bearing_cap_{x}")
# steam inlet from the drum (main steam line)
C.poly_tube([(-4.1, 0.0, BZ1 + 0.78), (-4.1, 0.0, 4.75), (-1.05, 0.0, 4.75), (-1.05, 0.0, TZ + 0.55)],
            0.10, M["light"], name="main_steam", corner=0.35)
C.cyl((-2.45, 0.0, 4.75), 0.16, 0.30, M["mid"], axis="X", bev=0.015, name="stop_valve")
C.cyl((-2.45, 0.0, 4.98), 0.10, 0.18, M["mid"], bev=0.01, name="stop_valve_bonnet")

# ---------------------------------------------------------------- generator
C.cyl((2.95, 0.0, TZ), 0.70, 1.55, gen_m, axis="X", bev=0.03, name="generator")
for x in (2.35, 2.62, 2.89, 3.16, 3.43):
    C.cyl((x, 0.0, TZ), 0.73, 0.07, M["mid"], axis="X", bev=0.01, name=f"gen_rib_{x}")
C.cyl((3.85, 0.0, TZ), 0.36, 0.40, gen_m, axis="X", bev=0.02, name="exciter")
C.box((2.95, 0.0, TZ + 0.78), (0.55, 0.40, 0.22), M["mid"], bev=0.02, name="terminal_box")
C.box((2.95, 0.0, 1.2), (1.7, 1.2, 0.3), M["mid"], bev=0.02, name="gen_base")

# ---------------------------------------------------------------- condenser beneath the exhaust
CX, CY, CZ = 1.0, -1.45, 0.48
C.cyl((CX, CY, CZ), 0.42, 1.7, M["light"], axis="X", bev=0.02, name="condenser")
for x in (CX - 0.88, CX + 0.88):
    C.cyl((x, CY, CZ), 0.46, 0.08, M["mid"], axis="X", bev=0.01, name=f"tubesheet_{x}")
    C.sphere((x + (0.07 if x > CX else -0.07), CY, CZ), 0.42, M["mid"], name=f"waterbox_{x}", scale=(0.28, 1, 1))
for x in (CX - 0.5, CX + 0.5):
    C.box((x, CY, 0.08), (0.14, 0.62, 0.16), M["mid"], bev=0.01, name=f"cond_saddle_{x}")
C.poly_tube([(1.25, -0.3, TZ), (1.25, -0.95, TZ), (1.25, -1.35, TZ - 0.35), (1.25, CY, CZ + 0.38)], 0.16,
            M["light"], name="exhaust_duct", corner=0.28)

# ---------------------------------------------------------------- feedwater (accent)
C.cyl((-1.55, -1.55, 0.26), 0.22, 0.40, M["accent"], axis="X", bev=0.02, name="fw_pump")
C.cyl((-1.05, -1.55, 0.26), 0.18, 0.52, M["dark"], axis="X", bev=0.02, name="fw_motor")
C.box((-1.3, -1.55, 0.04), (1.1, 0.42, 0.08), M["mid"], bev=0.01, name="fw_skid")
C.poly_tube([(CX - 0.5, CY - 0.1, CZ - 0.38), (CX - 0.5, -1.55, 0.14), (-0.62, -1.55, 0.14), (-0.74, -1.55, 0.26)],
            0.055, M["accent"], name="fw_suction", corner=0.1)
fw_route = [(-1.78, -1.55, 0.26), (-2.35, -1.55, 0.26), (-2.35, -1.55, 4.02), (-2.35, 0.0, 4.02), (-3.05, 0.0, 4.02),
            (-3.3, 0.0, BZ1 + 0.45)]
C.poly_tube(fw_route[:-1] + [(-3.1, 0.0, 4.02)], 0.065, M["accent"], name="fw_line", corner=0.22)
C.box((-2.35, -1.55, 1.7), (0.22, 0.22, 0.30), M["accent"], bev=0.02, name="fw_valve_body")
C.cyl((-2.1, -1.55, 1.7), 0.035, 0.26, M["dark"], axis="X", bev=0.005, name="fw_valve_stem")
C.cyl((-1.94, -1.55, 1.7), 0.14, 0.09, M["accent"], axis="X", bev=0.02, name="fw_valve_actuator")

C.floor(0.0)
sc.view_settings.exposure = -0.35
if "lines" in sys.argv:
    C.freestyle(thickness=1.0 if PREVIEW else 3.9)  # about 0.06 mm at print size
C.lights((-0.8, 0, 2.0), 9.5, key=1.0)
cam = C.camera(AZ, EL, (-0.8, 0.0, 2.0), 12.0)
C.frame(cam, margin=1.16)

anch = {
    "fuel_valve": (FX, FVY, 0.89),
    "fuel_line": (FX, -1.8, 0.30),
    "burners": (BX0 + 0.6, -0.42, 0.66),
    "drum": (-4.1, 0.0, BZ1 + 0.79),
    "boiler": (BX1, BY0, 2.9),
    "main_steam": (-1.7, 0.0, 4.85),
    "turbine": (0.4, 0.0, TZ + 0.9),
    "rotor": (0.44, -0.5, TZ + 0.3),
    "generator": (2.95, 0.0, TZ + 0.9),
    "condenser": (CX, CY - 0.42, CZ),
    "fw_pump": (-1.55, -1.77, 0.26),
    "fw_valve": (-2.35, -1.66, 1.85),
    "fw_line": (-2.35, -1.55, 3.0),
}
C.anchors(anch, C.RENDERS / ("rankine_preview.json" if PREVIEW else "rankine.json"))
C.render(C.RENDERS / ("rankine_preview.png" if PREVIEW else "rankine.png"))
if not PREVIEW:
    C.save_blend(C.RENDERS / "rankine.blend")
