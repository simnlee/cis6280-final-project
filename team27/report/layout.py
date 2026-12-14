"""Publication layout for a reproducible Team 27 report. Measurements in points."""

from pathlib import Path
import json
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
DEMO = ROOT / "demo"


def load(path):
    return json.loads((ROOT / path).read_text())


INK = "#112D38"
BLACK = "#172E36"
BLUE = "#215B8C"
GREEN = "#00665F"
LIGHT = "#D9F0E9"
SOFT = "#EFF5F4"
GRAY = "#49636C"
RULE = "#CAD8D8"
ORANGE = "#B84323"
APRICOT = "#FBE8DC"
WHITE = "#FFFFFF"
W, H = 612, 792
L, R = 45, 567
D = R - L
N = 9


def register():
    f = Path("/System/Library/Fonts/Supplemental")
    if (f / "Arial.ttf").exists():
        paths = [
            f / x
            for x in (
                "Arial.ttf",
                "Arial Bold.ttf",
                "Georgia.ttf",
                "Georgia Bold.ttf",
                "Georgia Italic.ttf",
            )
        ]
    else:
        base = Path("/usr/share/fonts/truetype/liberation2")
        paths = [
            base / x
            for x in (
                "LiberationSans-Regular.ttf",
                "LiberationSans-Bold.ttf",
                "LiberationSerif-Regular.ttf",
                "LiberationSerif-Bold.ttf",
                "LiberationSerif-Italic.ttf",
            )
        ]
    for k, p in zip(("A", "B", "G", "H", "I"), paths):
        pdfmetrics.registerFont(TTFont(k, str(p)))
    pdfmetrics.registerFontFamily("A", normal="A", bold="B", italic="I", boldItalic="B")
    pdfmetrics.registerFontFamily("G", normal="G", bold="H", italic="I", boldItalic="H")


register()


class Report:
    def __init__(self, path):
        self.c = canvas.Canvas(
            str(path), pagesize=(W, H), pageCompression=1, invariant=1
        )
        self.c.setTitle("Four boxes from two views | CIS 6280")
        self.c.setAuthor("Chenglin Cai and Daniel Mika")
        self.c.setSubject(
            "A deterministic image-based manipulation controller, training track"
        )
        self.p = 0

    def rect(self, x, y, w, h, col):
        self.c.setFillColor(colors.HexColor(col))
        self.c.rect(x, H - y - h, w, h, stroke=0, fill=1)

    def line(self, x, y, x2, y2, col=RULE, width=0.6):
        self.c.setStrokeColor(colors.HexColor(col))
        self.c.setLineWidth(width)
        self.c.line(x, H - y, x2, H - y2)

    def text(self, x, y, s, font="A", size=10, col=INK, align="left", limit=None):
        s = str(s)
        if limit and pdfmetrics.stringWidth(s, font, size) > limit + 0.1:
            raise ValueError(f"Text too wide on {self.p} for {limit} pt: {s}")
        self.c.setFont(font, size)
        self.c.setFillColor(colors.HexColor(col))
        op = {
            "left": self.c.drawString,
            "right": self.c.drawRightString,
            "center": self.c.drawCentredString,
        }
        op[align](x, H - y, s)

    def para(self, x, y, w, s, sz=10.45, lh=14.6, color=BLACK, maxh=500, font="A"):
        st = ParagraphStyle(
            "body",
            fontName=font,
            fontSize=sz,
            leading=lh,
            textColor=colors.HexColor(color),
            alignment=TA_LEFT,
            splitLongWords=1,
        )
        par = Paragraph(s, st)
        _, h = par.wrap(w, 800)
        if h > maxh + 0.1:
            raise ValueError(
                f"Paragraph too tall on {self.p} at {y}: {h}/{maxh}, {s[:80]}"
            )
        par.drawOn(self.c, x, H - y - h)
        return y + h

    def marker(self, x, y, s, color=GREEN):
        self.text(x, y, s, "B", 8.35, color)

    def title(self, y, s, size=24):
        self.text(L, y, s, "H", size, INK, limit=D)

    def sub(self, y, s):
        self.text(L, y, s, "B", 13.2, INK, limit=D)

    def cap(self, x, y, w, s, maxh=36):
        return self.para(x, y, w, s, 8.95, 11.7, GRAY, maxh)

    def link(self, name, rect):
        x, y, w, h = rect
        self.c.linkRect("", name, (x, H - y - h, x + w, H - y), relative=0, thickness=0)

    def url(self, s, x, y, w, h):
        self.c.linkURL(s, (x, H - y - h, x + w, H - y), relative=0, thickness=0)

    def new(self, tag, name):
        if self.p:
            self.c.showPage()
        self.p += 1
        self.c.bookmarkPage("p" + str(self.p))
        self.c.addOutlineEntry(name, "p" + str(self.p), 0)
        self.rect(0, 0, W, H, WHITE)
        self.rect(L, 27, 7, 7, GREEN)
        self.text(
            L + 14,
            34,
            "CIS 6280    /    WORLD MODELS                                         TRAINING TRACK",
            "B",
            8.3,
            INK,
        )
        self.text(R, 34, tag.upper(), "B", 8.3, GREEN, "right")
        self.line(L, 45, R, 45)
        self.line(L, 747, R, 747)
        self.text(
            L,
            763,
            "Chenglin Cai   /   Daniel Mika                                         Team 27",
            "A",
            8.35,
            GRAY,
        )
        self.text(494, 763, "Code & commands", "B", 8.35, GREEN, "right")
        self.link("p9", (414, 751, 85, 17))
        self.text(R, 763, f"{self.p:02d}   /   {N:02d}", "B", 8.35, GRAY, "right")

    def photo(self, file, x, y, w, h=None, side=1, zoom=1, dx=0, dy=0):
        # A clip path selects the requested camera without editing the source.
        h = h or w
        self.c.saveState()
        p = self.c.beginPath()
        p.rect(x, H - y - h, w, h)
        self.c.clipPath(p, stroke=0)
        k = max(w, h) * zoom
        self.c.drawImage(
            str(DEMO / file),
            x + (w - k) / 2 - side * k + dx,
            H - y - h + (h - k) / 2 + dy,
            2 * k,
            k,
        )
        self.c.restoreState()

    def table(self, y, headers, widths, rows, *, hot=(), row=22, fs=10.25, x=L):
        w = sum(widths)
        assert w <= D + 0.1
        self.rect(x, y, w, row, INK)
        for i, vals in enumerate([headers] + rows):
            yy = y + i * row
            bold = i == 0 or i - 1 in hot
            if i > 0:
                self.rect(
                    x, yy, w, row, LIGHT if bold else SOFT if i % 2 == 0 else WHITE
                )
            xx = x
            for j, (width, s) in enumerate(zip(widths, vals, strict=True)):
                col = WHITE if i == 0 else GREEN if bold else BLACK
                self.text(
                    xx + 7 if j == 0 else xx + width - 7,
                    yy + row / 2 + (fs if i else 8.75) * 0.34,
                    s,
                    "B" if bold else "A",
                    fs if i else 8.75,
                    col,
                    "left" if j == 0 else "right",
                    width - 13,
                )
                xx += width
        end = y + row * (len(rows) + 1)
        self.line(x, end, x + w, end)
        return end

    def callout(self, y, label, txt, ht=68):
        self.rect(L, y, D, ht, SOFT)
        self.rect(L, y, 3, ht, GREEN)
        self.marker(L + 14, y + 17, label.upper())
        self.para(L + 14, y + 24, D - 28, txt, 10.3, 13.8, BLACK, ht - 27)

    def save(self):
        assert self.p == N
        self.c.save()
