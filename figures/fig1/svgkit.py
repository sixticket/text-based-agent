"""Tiny SVG composition kit in millimetres (1 user unit = 1 mm). Text sizes are given in points."""
import base64
import html
import io
import math

PT = 25.4 / 72.0  # mm per point


def esc(s):
    return html.escape(str(s), quote=True)


class SVG:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.els = []
        self.defs = []
        self._id = 0

    def uid(self, p="id"):
        self._id += 1
        return f"{p}{self._id}"

    def add(self, s):
        self.els.append(s)

    # ------------------------------------------------------------ primitives
    def line(self, x1, y1, x2, y2, stroke="#1F2328", w=0.5, dash=None, cap="butt", opacity=1.0, extra=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.3f}" y1="{y1:.3f}" x2="{x2:.3f}" y2="{y2:.3f}" stroke="{stroke}" '
                 f'stroke-width="{w * PT:.4f}" stroke-linecap="{cap}" opacity="{opacity}"{d} {extra}/>')

    def polyline(self, pts, stroke="#1F2328", w=0.5, fill="none", dash=None, join="round", cap="round", opacity=1.0):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        p = " ".join(f"{x:.3f},{y:.3f}" for x, y in pts)
        self.add(f'<polyline points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{w * PT:.4f}" '
                 f'stroke-linejoin="{join}" stroke-linecap="{cap}" opacity="{opacity}"{d}/>')

    def path(self, d, stroke="none", w=0.5, fill="none", dash=None, opacity=1.0, join="round", cap="round", extra=""):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{w * PT:.4f}" '
                 f'stroke-linejoin="{join}" stroke-linecap="{cap}" opacity="{opacity}"{ds} {extra}/>')

    def rect(self, x, y, w, h, fill="none", stroke="none", sw=0.5, r=0.0, opacity=1.0, dash=None, extra=""):
        ds = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="{r:.3f}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw * PT:.4f}" opacity="{opacity}"{ds} {extra}/>')

    def circle(self, x, y, r, fill="#1F2328", stroke="none", sw=0.5, opacity=1.0):
        self.add(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{r:.3f}" fill="{fill}" stroke="{stroke}" '
                 f'stroke-width="{sw * PT:.4f}" opacity="{opacity}"/>')

    def polygon(self, pts, fill="#000", stroke="none", sw=0.5, opacity=1.0, join="round"):
        p = " ".join(f"{x:.3f},{y:.3f}" for x, y in pts)
        self.add(f'<polygon points="{p}" fill="{fill}" stroke="{stroke}" stroke-width="{sw * PT:.4f}" '
                 f'stroke-linejoin="{join}" opacity="{opacity}"/>')

    def text(self, x, y, s, size=6.0, weight="normal", anchor="start", fill="#1F2328", family="Arial",
             italic=False, opacity=1.0, rotate=None, spacing=None, baseline=None):
        st = ' font-style="italic"' if italic else ""
        tr = f' transform="rotate({rotate} {x:.3f} {y:.3f})"' if rotate is not None else ""
        ls = f' letter-spacing="{spacing}"' if spacing is not None else ""
        bl = f' dominant-baseline="{baseline}"' if baseline else ""
        self.add(f'<text x="{x:.3f}" y="{y:.3f}" font-family="{family}" font-size="{size * PT:.4f}" '
                 f'font-weight="{weight}" text-anchor="{anchor}" fill="{fill}" opacity="{opacity}"{st}{tr}{ls}{bl}>'
                 f'{s if s.startswith("<tspan") else esc(s)}</text>')

    def rich(self, x, y, spans, size=6.0, anchor="start", family="Arial"):
        """spans: list of (text, dict(weight=, fill=, family=, italic=))"""
        out = []
        for t, st in spans:
            a = ""
            if "weight" in st:
                a += f' font-weight="{st["weight"]}"'
            if "fill" in st:
                a += f' fill="{st["fill"]}"'
            if "family" in st:
                a += f' font-family="{st["family"]}"'
            if st.get("italic"):
                a += ' font-style="italic"'
            if "size" in st:
                a += f' font-size="{st["size"] * PT:.4f}"'
            if "dy" in st:
                a += f' dy="{st["dy"]}"'
            out.append(f"<tspan{a}>{esc(t)}</tspan>")
        self.add(f'<text x="{x:.3f}" y="{y:.3f}" font-family="{family}" font-size="{size * PT:.4f}" '
                 f'text-anchor="{anchor}" fill="#1F2328" xml:space="preserve">{"".join(out)}</text>')

    def image(self, x, y, w, h, href, opacity=1.0):
        self.add(f'<image x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" href="{href}" '
                 f'preserveAspectRatio="none" opacity="{opacity}"/>')

    def group(self, inner, transform=None, clip=None, opacity=None):
        t = f' transform="{transform}"' if transform else ""
        c = f' clip-path="url(#{clip})"' if clip else ""
        o = f' opacity="{opacity}"' if opacity is not None else ""
        self.add(f"<g{t}{c}{o}>{''.join(inner)}</g>")

    def clip_rect(self, x, y, w, h):
        cid = self.uid("clip")
        self.defs.append(f'<clipPath id="{cid}"><rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}"/>'
                         f'</clipPath>')
        return cid

    def begin(self, clip=None, transform=None, opacity=None):
        t = f' transform="{transform}"' if transform else ""
        c = f' clip-path="url(#{clip})"' if clip else ""
        o = f' opacity="{opacity}"' if opacity is not None else ""
        self.add(f"<g{t}{c}{o}>")

    def end(self):
        self.add("</g>")

    def arrow(self, x1, y1, x2, y2, stroke="#1F2328", w=0.6, head=1.3, width=None, fill=None, dash=None,
              curve=None):
        """Straight or quadratic arrow; head is drawn as a filled triangle at (x2, y2)."""
        width = width or head * 0.8
        if curve is None:
            ang = math.atan2(y2 - y1, x2 - x1)
            bx, by = x2 - head * math.cos(ang), y2 - head * math.sin(ang)
            self.line(x1, y1, bx, by, stroke, w, dash=dash)
        else:
            cx, cy = curve
            ang = math.atan2(y2 - cy, x2 - cx)
            bx, by = x2 - head * math.cos(ang), y2 - head * math.sin(ang)
            self.path(f"M{x1:.3f},{y1:.3f} Q{cx:.3f},{cy:.3f} {bx:.3f},{by:.3f}", stroke=stroke, w=w, dash=dash)
        px, py = -math.sin(ang), math.cos(ang)
        self.polygon([(x2, y2), (bx + px * width / 2, by + py * width / 2), (bx - px * width / 2, by - py * width / 2)],
                     fill=fill or stroke)

    def html(self, page_css=""):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
                f'width="{self.w}mm" height="{self.h}mm" viewBox="0 0 {self.w} {self.h}" '
                f'style="display:block">'
                f'<defs>{"".join(self.defs)}</defs>{"".join(self.els)}</svg>')


def text_width(s, size, family="Arial", weight="normal"):
    """Approximate advance width in mm (Arial metrics table for common glyphs; Menlo is 0.602 em)."""
    if family.startswith("Menlo"):
        return len(s) * 0.6021 * size * PT
    return _arial_width(s, bold=(weight == "bold")) * size * PT


_AW = {}


def _init_arial():
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        return
    for bold, path in ((False, "/System/Library/Fonts/Supplemental/Arial.ttf"),
                       (True, "/System/Library/Fonts/Supplemental/Arial Bold.ttf")):
        try:
            f = TTFont(path)
        except Exception:
            continue
        cmap = f.getBestCmap()
        hmtx = f["hmtx"]
        upm = f["head"].unitsPerEm
        _AW[bold] = {chr(c): hmtx[g][0] / upm for c, g in cmap.items() if c < 0x3000}


def _arial_width(s, bold=False):
    if bold not in _AW:
        _init_arial()
    tab = _AW.get(bold, {})
    return sum(tab.get(ch, 0.55) for ch in s)
