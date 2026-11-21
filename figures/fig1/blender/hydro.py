"""Recirculating hydraulic-electric testbed (Methods, 'Physical hydraulic-electric generation testbed').

Reservoir, 12 V diaphragm pump, YF-S201 flow sensor, pressure tap, ball valve, G1/2 micro-turbine with
DC generator, 47 ohm load, INA219, BTS7960 driver and Raspberry Pi. Illustrative geometry, not to scale.
Accent (Okabe-Ito bluish green) marks the only actuator, the pump, and its PWM command path.
  Blender -b -P blender/hydro.py -- [preview] [lines]
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bpy  # noqa: E402
from mathutils import Vector  # noqa: E402

import common as C  # noqa: E402

PREVIEW = "preview" in sys.argv
AZ, EL = 28.0, 24.0
sc = C.reset(res=(2700, 1700) if not PREVIEW else (960, 600), samples=64 if PREVIEW else 320)
M = C.palette("generator")
acrylic = C.mat("acrylic", "#F4F8FA", rough=0.03, trans=1.0, ior=1.49)
water = C.mat("water", "#9FD3DA", rough=0.05, trans=0.92, ior=1.33)
hose = C.mat("hose", "#D5DDE1", rough=0.3)
board = C.mat("board", "#E7E4DE", rough=0.7)
pcb_pi = C.mat("pcb_pi", "#3A4047", rough=0.45)
pcb_dark = C.mat("pcb_dark", "#2A3139", rough=0.45)
pcb_ina = C.mat("pcb_ina", "#4A5058", rough=0.45)
alu = C.mat("alu", "#C8CCD1", rough=0.3, metal=0.8)
brass = C.mat("brass", "#BDB6A8", rough=0.35, metal=0.6)
red_w = C.mat("wire_red", "#6B7078", rough=0.4)
blk_w = C.mat("wire_black", "#22262B", rough=0.4)
gold = C.mat("resistor", "#C9C4BA", rough=0.35, metal=0.6)

Z0 = 0.10
# ---------------------------------------------------------------- base board
C.box((-0.15, -0.05, Z0 / 2), (6.2, 2.75, Z0), board, bev=0.03, name="board")

# ---------------------------------------------------------------- reservoir
RX0, RX1, RY0, RY1, RZ1 = -3.05, -1.55, -0.15, 1.30, 1.55
t = 0.035
C.box(((RX0 + RX1) / 2, (RY0 + RY1) / 2, Z0 + 0.02), (RX1 - RX0, RY1 - RY0, 0.04), acrylic, bev=0.004,
      name="tank_floor")
for (x0, x1, y0, y1) in ((RX0, RX0 + t, RY0, RY1), (RX1 - t, RX1, RY0, RY1), (RX0, RX1, RY0, RY0 + t),
                         (RX0, RX1, RY1 - t, RY1)):
    C.box(((x0 + x1) / 2, (y0 + y1) / 2, (Z0 + RZ1) / 2), (x1 - x0, y1 - y0, RZ1 - Z0), acrylic, bev=0.004,
          name=f"tank_wall_{x0:.2f}_{y0:.2f}")
C.box(((RX0 + RX1) / 2, (RY0 + RY1) / 2, (Z0 + 0.08 + 1.12) / 2), (RX1 - RX0 - 2 * t - 0.06,
      RY1 - RY0 - 2 * t - 0.06, 1.12 - Z0 - 0.08), water, bev=0, name="water")

# ---------------------------------------------------------------- pump (accent) and driver
PX, PY, PZ = -1.05, -0.95, Z0 + 0.30
C.cyl((PX - 0.55, PY, PZ), 0.22, 0.62, M["dark"], axis="X", bev=0.02, name="pump_motor")
C.cyl((PX - 0.90, PY, PZ), 0.12, 0.08, alu, axis="X", bev=0.01, name="pump_motor_cap")
C.cyl((PX - 0.16, PY, PZ), 0.29, 0.22, M["accent"], axis="X", bev=0.03, name="pump_head")
for k in range(6):
    a = 2 * math.pi * k / 6
    C.cyl((PX - 0.04, PY + 0.22 * math.cos(a), PZ + 0.22 * math.sin(a)), 0.025, 0.04, alu, axis="X", bev=0.004,
          name=f"pump_screw_{k}")
C.box((PX - 0.45, PY, Z0 + 0.04), (0.9, 0.5, 0.06), M["mid"], bev=0.01, name="pump_foot")
C.cyl((PX + 0.02, PY, PZ + 0.13), 0.045, 0.16, M["accent"], axis="X", bev=0.006, name="pump_port_in")
C.cyl((PX + 0.02, PY, PZ - 0.10), 0.045, 0.16, M["accent"], axis="X", bev=0.006, name="pump_port_out")
# BTS7960 driver: dark PCB with aluminium heatsink fins
DX, DY = -2.25, -1.02
C.box((DX, DY, Z0 + 0.03), (0.70, 0.52, 0.04), pcb_dark, bev=0.005, name="driver_pcb")
C.box((DX, DY, Z0 + 0.09), (0.46, 0.40, 0.06), alu, bev=0.005, name="driver_sink_base")
for k in range(7):
    C.box((DX - 0.2 + 0.4 * k / 6, DY, Z0 + 0.20), (0.025, 0.40, 0.18), alu, bev=0.003, name=f"driver_fin_{k}")
for k in range(4):
    C.box((DX + 0.27, DY - 0.18 + 0.12 * k, Z0 + 0.08), (0.08, 0.07, 0.07), M["accent"], bev=0.004,
          name=f"driver_term_{k}")

# ---------------------------------------------------------------- piping
LZ = PZ - 0.10  # pipe run height, level with the pump outlet
LY = PY
C.poly_tube([(RX1 - 0.30, RY0 + 0.30, Z0 + 0.30), (RX1 - 0.30, RY0 + 0.30, RZ1 + 0.12),
             (RX1 + 0.12, RY0 + 0.30, RZ1 + 0.12), (RX1 + 0.12, PY, RZ1 + 0.12), (RX1 + 0.12, PY, PZ + 0.13),
             (PX + 0.08, PY, PZ + 0.13)], 0.05, hose, name="suction_hose", corner=0.25)
C.poly_tube([(PX + 0.08, LY, LZ), (2.45, LY, LZ)], 0.05, hose, name="discharge_hose")
# YF-S201 flow sensor
FXs = -0.35
C.cyl((FXs, LY, LZ), 0.12, 0.50, M["ink"], axis="X", bev=0.015, name="flow_sensor")
C.box((FXs, LY, LZ + 0.15), (0.20, 0.16, 0.10), M["ink"], bev=0.01, name="flow_hall")
C.cyl((FXs, LY, LZ), 0.085, 0.72, M["ink"], axis="X", bev=0.01, name="flow_sensor_threads")
# pressure tap
PTX = 0.35
C.cyl((PTX, LY, LZ), 0.09, 0.26, brass, axis="X", bev=0.01, name="tee")
C.cyl((PTX, LY, LZ + 0.14), 0.06, 0.12, brass, bev=0.008, name="tee_branch")
C.cyl((PTX, LY, LZ + 0.37), 0.085, 0.34, alu, bev=0.012, name="pressure_transducer")
C.cyl((PTX, LY, LZ + 0.57), 0.05, 0.06, M["ink"], bev=0.006, name="pressure_plug")
# ball valve (fully open)
BVX = 0.95
C.cyl((BVX, LY, LZ), 0.12, 0.30, brass, axis="X", bev=0.015, name="ball_valve")
C.cyl((BVX, LY, LZ + 0.15), 0.035, 0.10, alu, bev=0.005, name="valve_stem")
C.box((BVX + 0.18, LY, LZ + 0.21), (0.46, 0.07, 0.03), M["ink"], bev=0.01, name="valve_lever")
# micro turbine + DC generator
TX = 1.75
C.cyl((TX, LY, LZ), 0.27, 0.22, M["ink"], axis="Y", bev=0.02, name="turbine_housing")
C.cyl((TX, LY - 0.12, LZ), 0.20, 0.03, C.mat("turbine_window", "#6F7A84", rough=0.1, trans=0.4), axis="Y",
      bev=0.005, name="turbine_window")
C.cyl((TX, LY, LZ + 0.44), 0.15, 0.40, M["dark"], bev=0.02, name="generator")
C.cyl((TX, LY, LZ + 0.66), 0.10, 0.05, alu, bev=0.01, name="generator_cap")
# return line back to the reservoir
C.poly_tube([(2.45, LY, LZ), (2.62, LY, LZ), (2.62, 0.98, LZ), (-1.30, 0.98, LZ), (-1.30, 0.98, RZ1 + 0.14),
             (-1.95, 0.98, RZ1 + 0.14), (-1.95, 0.98, RZ1 - 0.20)], 0.05, hose, name="return_hose", corner=0.28)

# ---------------------------------------------------------------- load and electronics
RX, RY = 2.10, 0.30
C.box((RX, RY, Z0 + 0.10), (0.46, 0.20, 0.16), gold, bev=0.02, name="load_resistor")
for k in range(5):
    C.box((RX - 0.18 + 0.09 * k, RY, Z0 + 0.19), (0.03, 0.22, 0.03), gold, bev=0.005, name=f"load_fin_{k}")
INX, INY = 1.45, 0.25
C.box((INX, INY, Z0 + 0.03), (0.34, 0.26, 0.04), pcb_ina, bev=0.004, name="ina219")
C.box((INX, INY - 0.06, Z0 + 0.07), (0.18, 0.08, 0.05), M["ink"], bev=0.004, name="ina219_term")
PIX, PIY = 0.30, 0.22
C.box((PIX, PIY, Z0 + 0.04), (0.95, 0.62, 0.05), pcb_pi, bev=0.01, name="raspberry_pi")
C.box((PIX - 0.05, PIY + 0.25, Z0 + 0.10), (0.70, 0.07, 0.08), M["ink"], bev=0.003, name="pi_gpio")
C.box((PIX + 0.38, PIY - 0.10, Z0 + 0.13), (0.24, 0.30, 0.14), alu, bev=0.01, name="pi_usb")
C.box((PIX - 0.12, PIY - 0.08, Z0 + 0.08), (0.20, 0.20, 0.04), M["ink"], bev=0.004, name="pi_soc")
C.box((PIX - 0.62, PIY + 0.05, Z0 + 0.04), (0.30, 0.34, 0.05), pcb_dark, bev=0.004, name="ads1115")

# wires: generator -> INA219 -> load (red/black); PWM command Pi -> driver -> pump (accent)
gen_top = Vector((TX, LY, LZ + 0.64))
C.tube([gen_top + Vector((0.06, 0, 0)), Vector((TX + 0.3, LY + 0.3, LZ + 0.5)), Vector((INX + 0.1, INY - 0.1, Z0 + 0.12))],
       0.014, red_w, name="gen_wire_red")
C.tube([gen_top + Vector((-0.06, 0, 0)), Vector((TX + 0.1, LY + 0.45, LZ + 0.45)), Vector((RX - 0.2, RY, Z0 + 0.14))],
       0.014, blk_w, name="gen_wire_black")
C.tube([Vector((INX + 0.15, INY, Z0 + 0.08)), Vector((1.65, 0.0, Z0 + 0.25)), Vector((RX - 0.22, RY + 0.03, Z0 + 0.12))],
       0.012, red_w, name="ina_wire")
C.tube([Vector((PIX - 0.35, PIY + 0.27, Z0 + 0.14)), Vector((-0.9, 0.05, Z0 + 0.30)), Vector((-1.9, -0.45, Z0 + 0.30)),
        Vector((DX + 0.28, DY + 0.2, Z0 + 0.12))], 0.016, M["accent"], name="pwm_wire")
C.tube([Vector((DX + 0.30, DY - 0.18, Z0 + 0.10)), Vector((DX + 0.55, DY - 0.2, Z0 + 0.30)),
        Vector((PX - 0.80, PY - 0.10, PZ + 0.10))], 0.016, M["accent"], name="motor_wire")
C.tube([Vector((FXs, LY, LZ + 0.20)), Vector((FXs, LY + 0.35, Z0 + 0.12)), Vector((PIX - 0.62, PIY - 0.05, Z0 + 0.09))],
       0.010, blk_w, name="flow_cable")
C.tube([Vector((PTX, LY, LZ + 0.60)), Vector((PTX, LY + 0.30, LZ + 0.45)), Vector((PTX - 0.15, LY + 0.65, Z0 + 0.12)),
        Vector((PIX - 0.62, PIY + 0.12, Z0 + 0.09))], 0.010, blk_w, name="pressure_cable")
C.tube([Vector((INX - 0.15, INY + 0.05, Z0 + 0.08)), Vector((0.9, 0.35, Z0 + 0.25)), Vector((PIX + 0.2, PIY + 0.26, Z0 + 0.14))],
       0.009, blk_w, name="i2c_cable")

C.floor(0.0)
sc.view_settings.exposure = -0.30
if "lines" in sys.argv:
    C.freestyle(thickness=1.0 if PREVIEW else 3.3)  # about 0.06 mm at print size
C.lights((0, 0, 0.6), 6.5, key=1.0)
cam = C.camera(AZ, EL, (0.0, 0.0, 0.6), 7.0)
C.frame(cam, margin=1.16)

anch = {
    "pump": (PX - 0.16, PY - 0.29, PZ),
    "driver": (DX, DY - 0.26, Z0 + 0.2),
    "reservoir": (RX0 + 0.02, RY0, 1.0),
    "flow": (FXs, LY - 0.12, LZ),
    "pressure": (PTX, LY - 0.09, LZ + 0.45),
    "valve": (BVX, LY - 0.12, LZ),
    "turbine": (TX, LY - 0.27, LZ),
    "generator": (TX, LY - 0.15, LZ + 0.5),
    "load": (RX + 0.23, RY - 0.1, Z0 + 0.15),
    "pi": (PIX + 0.3, PIY - 0.31, Z0 + 0.05),
    "ina": (INX, INY - 0.13, Z0 + 0.05),
    "pwm_wire": (-0.9, 0.05, Z0 + 0.30),
}
C.anchors(anch, C.RENDERS / ("hydro_preview.json" if PREVIEW else "hydro.json"))
C.render(C.RENDERS / ("hydro_preview.png" if PREVIEW else "hydro.png"))
if not PREVIEW:
    C.save_blend(C.RENDERS / "hydro.blend")
