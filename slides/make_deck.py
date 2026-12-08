"""Build the results deck (Korean, 16:9) from the held-out analysis files.

Usage (from the project root):
    pip install python-pptx pandas        # any Python 3.9+, no GPU, no torch
    python slides/make_deck.py            # writes slides/diffusion_blimp_scoring.pptx

Every number on a chart or table is read from results/analysis_*_test/ and
results/analysis_slides/ (see the source line at the bottom of each slide), except
where a slide quotes 1205_종합정리.md, which is named in its source line.
Charts and tables are native PowerPoint objects, so they stay editable.
"""
import math
import os
import re

import pandas as pd
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "slides", "diffusion_blimp_scoring.pptx")

# ---------------------------------------------------------------- palette
INK, TEXT, MUTED, CARD, GRID, WHITE = "1B2430", "1F2933", "66737D", "F1F4F6", "E1E6EA", "FFFFFF"
CORAL, CORAL_L = "E4572E", "FBE3DA"
SCORE = {"pll": "E4572E", "elbo_mc512": "2E86AB", "duel_l2r": "5C6B73", "duel_conf": "A3B1B8", "qwen": "C9A227"}
SNAME = {"pll": "PLL", "elbo_mc512": "ELBO", "duel_l2r": "왼쪽부터", "duel_conf": "자신 있는 것부터", "qwen": "Qwen2.5-7B (참고)"}
MODEL = {"llada": "264653", "dream": "E9A23B"}
MNAME = {"llada": "LLaDA", "dream": "Dream"}
GOOD, PART = "2A9D8F", "E9A23B"
EA_FONT, LATIN = "맑은 고딕", "Calibri"
PHEN = {"anaphor_agreement": "조응사 일치", "argument_structure": "논항 구조", "binding": "결속",
        "control_raising": "통제·인상", "determiner_noun_agreement": "한정사–명사 일치", "ellipsis": "생략",
        "filler_gap_dependency": "채움어–빈자리", "irregular_forms": "불규칙 형태", "island_effects": "섬 제약",
        "npi_licensing": "NPI 허가", "quantifiers": "양화사", "subject_verb_agreement": "주어–동사 일치"}

W, H = 13.333, 7.5
FIT_WARNINGS = []


def r1(v):
    """One decimal, half up (78.55 -> 78.6), as in the written summaries."""
    return f"{float(v) + 1e-9:.1f}"


def rgb(h):
    return RGBColor.from_string(h)


def csv(*p, **kw):
    return pd.read_csv(os.path.join(R, *p), **kw)


# ---------------------------------------------------------------- text helpers
def est_width(s, size):
    """Rough rendered width in inches of one line of text."""
    w = 0.0
    for ch in s:
        if "가" <= ch <= "힣" or "ㄱ" <= ch <= "ㆎ":
            w += 0.92
        elif ch == " ":
            w += 0.28
        elif ch in "il.,:;|'!()[]·":
            w += 0.3
        elif ch.isupper() or ch in "mwMW%–—":
            w += 0.68
        else:
            w += 0.52
    return w * size / 72


def check_fit(name, paras, w, h, line=1.15, after=0):
    need = 0.0
    for text, size in paras:
        lines = sum(max(1, math.ceil(est_width(seg, size) / max(w, 0.1))) for seg in text.split("\n"))
        need += lines * size * line / 72 + after / 72
    if need > h + 0.02:
        FIT_WARNINGS.append(f"{name}: needs ~{need:.2f}in, box {h:.2f}in")


def style_run(run, size=None, bold=None, color=None, italic=None, font=None):
    f = run.font
    if size:
        f.size = Pt(size)
    if bold is not None:
        f.bold = bold
    if italic is not None:
        f.italic = italic
    if color:
        f.color.rgb = rgb(color)
    f.name = font or LATIN


def set_bullet(p, indent=0.22):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(Inches(indent)))
    pPr.set("indent", str(-Inches(indent)))
    for tag in ("a:buClr", "a:buFont", "a:buChar"):
        for old in pPr.findall(qn(tag)):
            pPr.remove(old)
    clr = etree.SubElement(pPr, qn("a:buClr"))
    etree.SubElement(clr, qn("a:srgbClr")).set("val", CORAL)
    etree.SubElement(pPr, qn("a:buFont")).set("typeface", "Arial")
    etree.SubElement(pPr, qn("a:buChar")).set("char", "•")


def text(slide, x, y, w, h, paras, size=16, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         bullets=False, after=6, line=1.12, name="text"):
    """paras: str, or list of paragraphs; a paragraph is str or list of (text, opts) runs."""
    if isinstance(paras, str):
        paras = [paras]
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    fit = []
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line
        p.space_after = Pt(after)
        runs = [(para, {})] if isinstance(para, str) else para
        psize = size
        for t, o in runs:
            r = p.add_run()
            r.text = t
            style_run(r, o.get("size", size), o.get("bold", bold), o.get("color", color), o.get("italic"))
            psize = max(psize, o.get("size", size)) if o.get("size") else psize
        if bullets:
            set_bullet(p)
        fit.append(("".join(t for t, _ in runs), psize))
    check_fit(f"slide {len(slide.part.package.presentation_part.presentation.slides)} {name}",
              fit, w - (0.22 if bullets else 0), h, line, after)
    return tb


def box(slide, x, y, w, h, fill=CARD, radius=0.08, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name="card"):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.name = name
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    if fill:
        s.fill.solid()
        s.fill.fore_color.rgb = rgb(fill)
    else:
        s.fill.background()
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1.25)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    return s


def chip(slide, x, y, t, fill=CARD, color=TEXT, h=0.48, size=16, bold=False, line=None, pad=0.16):
    """A token chip: the visual motif of the deck. Returns its right edge."""
    w = est_width(t, size) + 2 * pad
    s = box(slide, x, y, w, h, fill=fill, radius=0.22, line=line, name=f"token {t}")
    tf = s.text_frame
    tf.margin_left = tf.margin_right = Inches(0.02)
    tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = t
    style_run(r, size, bold, color)
    return x + w


def chips(slide, x, y, tokens, gap=0.1, limit=W - 0.5, **kw):
    for t in tokens:
        if isinstance(t, tuple):
            t, o = t
        else:
            o = {}
        x = chip(slide, x, y, t, **{**kw, **o}) + gap
    if x - gap > limit:
        FIT_WARNINGS.append(f"slide {len(slide.part.package.presentation_part.presentation.slides)} chips end at {x - gap:.2f}in > {limit:.2f}in")
    return x


# ---------------------------------------------------------------- slide frame
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(W), Inches(H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def slide(self, kicker=None, title=None, dark=False, source=None, notes=None):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        s.background.fill.solid()
        s.background.fill.fore_color.rgb = rgb(INK if dark else WHITE)
        if kicker:
            text(s, 0.6, 0.38, 10, 0.3, kicker, size=13, bold=True, color=CORAL, name="kicker")
        if title:
            text(s, 0.6, 0.68, 12.1, 0.75, title, size=30, bold=True, color=WHITE if dark else INK, name="title")
        if source:
            text(s, 0.6, 7.02, 10.6, 0.25, "출처: " + source, size=10, color=MUTED, name="source")
        if not dark or title:
            text(s, 12.23, 7.02, 0.5, 0.25, str(self.n), size=10, color=MUTED, align=PP_ALIGN.RIGHT, name="slide number")
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s


# ---------------------------------------------------------------- charts
def style_axis_text(ax, size=12, color=MUTED):
    ax.tick_labels.font.size = Pt(size)
    ax.tick_labels.font.color.rgb = rgb(color)
    ax.tick_labels.font.name = LATIN


def chart(slide, kind, x, y, w, h, cats, series, colors, *, vmin=None, vmax=None, fmt='0.0', labels=True,
          legend=True, gap=60, overlap=-15, pct_axis=True, label_size=11, dashes=None, axis_title=None, name="chart"):
    cd = CategoryChartData()
    cd.categories = cats
    for nm, vals in series:
        cd.add_series(nm, [None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v) + 1e-9, 2) for v in vals])
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    gf.name = name
    ch = gf.chart
    ch.font.size = Pt(12)
    ch.font.name = LATIN
    ch.font.color.rgb = rgb(TEXT)
    ch.has_title = False
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
        ch.legend.font.color.rgb = rgb(TEXT)
    plot = ch.plots[0]
    line_kind = kind in (XL_CHART_TYPE.LINE_MARKERS, XL_CHART_TYPE.LINE)
    if not line_kind:
        plot.gap_width = gap
        plot.overlap = overlap
    for i, (s, c) in enumerate(zip(plot.series, colors)):
        if line_kind:
            s.smooth = False
            s.format.line.color.rgb = rgb(c)
            s.format.line.width = Pt(2.5)
            if dashes and dashes[i]:
                s.format.line.dash_style = MSO_LINE_DASH_STYLE.DASH
            s.marker.style = XL_MARKER_STYLE.CIRCLE
            s.marker.size = 8
            s.marker.format.fill.solid()
            s.marker.format.fill.fore_color.rgb = rgb(c)
            s.marker.format.line.color.rgb = rgb(WHITE)
        else:
            s.invert_if_negative = False
            s.format.fill.solid()
            s.format.fill.fore_color.rgb = rgb(c)
            s.format.line.color.rgb = rgb(WHITE)
            s.format.line.width = Pt(1.5)
    if labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = fmt
        dl.number_format_is_linked = False
        dl.font.size = Pt(label_size)
        dl.font.color.rgb = rgb(TEXT)
        dl.position = XL_LABEL_POSITION.ABOVE if line_kind else XL_LABEL_POSITION.OUTSIDE_END
    va = ch.value_axis
    if vmin is not None:
        va.minimum_scale = vmin
    if vmax is not None:
        va.maximum_scale = vmax
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(GRID)
    va.major_gridlines.format.line.width = Pt(0.75)
    va.format.line.fill.background()
    va.tick_labels.number_format = '0"%"' if pct_axis else "0"
    va.tick_labels.number_format_is_linked = False
    style_axis_text(va)
    if axis_title:
        va.has_title = True
        va.axis_title.text_frame.text = axis_title
        r = va.axis_title.text_frame.paragraphs[0].runs[0]
        style_run(r, 12, False, MUTED)
    ca = ch.category_axis
    ca.format.line.color.rgb = rgb(GRID)
    ca.has_major_gridlines = False
    style_axis_text(ca, 12, TEXT)
    return ch


# ---------------------------------------------------------------- tables
def table(slide, x, y, col_w, rows, *, row_h=0.42, size=13, header_fill=INK, header_color=WHITE, fills=None,
          colors=None, bold_cells=(), align=None, first_col_bold=True, name="table"):
    nr, nc = len(rows), len(rows[0])
    gs = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * nr))
    gs.name = name
    tbl = gs.table
    tbl.first_row = True
    tbl.horz_banding = False
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i in range(nr):
        tbl.rows[i].height = Inches(row_h)
        for j in range(nc):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            f = header_fill if i == 0 else (fills[i][j] if fills and fills[i][j] else (WHITE if i % 2 else "F7F9FA"))
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(f)
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (align[j] if align else (PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER))
            r = p.add_run()
            r.text = str(rows[i][j])
            col = header_color if i == 0 else (colors[i][j] if colors and colors[i][j] else TEXT)
            b = i == 0 or (j == 0 and first_col_bold) or (i, j) in bold_cells
            style_run(r, size if i else size - 1, b, col)
            est = est_width(str(rows[i][j]), size)
            if est > col_w[j] - 0.16 and "\n" not in str(rows[i][j]):
                lines = math.ceil(est / (col_w[j] - 0.16))
                if lines * size * 1.2 / 72 + 0.06 > row_h:
                    FIT_WARNINGS.append(f"slide {len(slide.part.package.presentation_part.presentation.slides)} "
                                        f"{name} cell ({i},{j}) '{rows[i][j]}' wraps to {lines} lines")
    return tbl


def stat(slide, x, y, w, big, label, color=CORAL, big_size=40, label_size=14, dark=False, name="stat"):
    text(slide, x, y, w, 0.8, big, size=big_size, bold=True, color=color, name=name + " number")
    text(slide, x, y + big_size / 72 + 0.18, w, 0.75, label, size=label_size, color=WHITE if dark else TEXT, name=name + " label")


def ramp(v, lo, hi, a="FFFFFF", b=CORAL):
    t = max(0.0, min(1.0, (v - lo) / (hi - lo)))
    ca, cb = [int(a[i:i + 2], 16) for i in (0, 2, 4)], [int(b[i:i + 2], 16) for i in (0, 2, 4)]
    return "".join(f"{round(p + (q - p) * t):02X}" for p, q in zip(ca, cb))


def lum(h):
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


# ---------------------------------------------------------------- East Asian font
TAIL = {qn(t) for t in ("a:cs", "a:sym", "a:hlinkClick", "a:hlinkMouseOver", "a:rtl", "a:extLst")}


def add_ea(root):
    for tag in ("a:rPr", "a:defRPr", "a:endParaRPr"):
        for r in root.iter(qn(tag)):
            if r.find(qn("a:ea")) is not None:
                continue
            ea = etree.Element(qn("a:ea"))
            ea.set("typeface", EA_FONT)
            tail = next((c for c in r if c.tag in TAIL), None)
            if tail is not None:
                tail.addprevious(ea)
            else:
                lat = r.find(qn("a:latin"))
                (lat.addnext(ea) if lat is not None else r.append(ea))


# ================================================================ data
def acc_groups():
    out = {}
    for m in MNAME:
        a = csv(f"analysis_long_{m}_test", "A_accuracy_by_group.csv", index_col=0)
        out[m] = {"short": a.loc["equal, <= 8 tokens"], "long": a.loc["equal, > 8 tokens"]}
    return out


def build():
    d = Deck()
    acc = acc_groups()
    thr = {m: csv(f"analysis_recommend_{m}_test", "threshold_sensitivity.csv") for m in MNAME}
    c2 = {m: csv(f"analysis_recommend_{m}_test", "C2_remeasurement.csv") for m in MNAME}
    c1 = {m: csv(f"analysis_recommend_{m}_test", "C1_accuracy.csv", index_col=0) for m in MNAME}
    c1d = {m: csv(f"analysis_recommend_{m}_test", "C1_differences.csv", index_col=0) for m in MNAME}
    c1p = {m: csv(f"analysis_recommend_{m}_test", "C1_by_phenomenon.csv", index_col=0) for m in MNAME}
    ctx = {m: csv(f"analysis_critical_{m}_test", "B1_context.csv", index_col=0) for m in MNAME}
    vis = {m: csv(f"analysis_critical_{m}_test", "B3_by_visible.csv", index_col=0) for m in MNAME}
    eph = {m: csv(f"analysis_long_{m}_test", "E_by_phenomenon.csv", index_col=0) for m in MNAME}
    mcn = {m: csv(f"analysis_long_{m}_test", "B_mc_noise.csv", index_col=0) for m in MNAME}
    orders = {m: csv(f"analysis_orders_{m}_test", "by_length.csv", index_col=0) for m in MNAME}
    hist = csv("analysis_orders_llada_test", "share_histogram.csv")
    uneq = csv("analysis_plan1201_llada_test", "E3_unequal_length.csv")
    mat = csv("analysis_slides", "S1_disagreement_matrix.csv", index_col=0)
    s1 = csv("analysis_slides", "S1_summary.csv")
    s2 = csv("analysis_slides", "S2_two_models.csv", index_col=0)
    allw = csv("analysis_slides", "S2_all_wrong_by_phenomenon.csv", index_col=0).iloc[:, 0]
    s3 = csv("analysis_slides", "S3_accuracy_by_margin.csv")
    ex = csv("analysis_slides", "S4_examples.csv", index_col=0)

    def c2v(m, score, key):
        t = c2[m]
        return float(t[(t.score == score) & t["re-measurement"].str.startswith(key)]["judgments changed %"].iloc[0])

    def flip(m, pair, grp, col="0"):
        t = thr[m]
        return float(t[(t.scores == pair) & (t.group == grp)][col].iloc[0])

    groups = [(m, g) for m in MNAME for g in ("short", "long")]
    gname = {"short": "짧은 쌍", "long": "긴 쌍"}
    gcats = [f"{MNAME[m]} {gname[g]}" for m, g in groups]
    llada_pll_s, llada_pll_l = acc["llada"]["short"]["pll"], acc["llada"]["long"]["pll"]
    flips_pl = [flip(m, "pll | duel_l2r", g) for m, g in groups]
    noise_pll = [c2v(m, "pll", f"BF16 against float32, test {g}") for m, g in groups]
    ctx_full = {m: ctx[m].iloc[0, 0] for m in MNAME}
    ctx_left = {m: ctx[m].iloc[1, 0] for m in MNAME}

    # ------------------------------------------------------------ 1 title
    s = d.slide(dark=True, notes=(
        "이 발표는 diffusion 언어모델로 문법 시험(BLiMP)을 볼 때 점수 매기는 방법이 결론을 바꾸는지, "
        "바꾼다면 무엇을 써야 하는지에 대한 연구입니다. 결론은 세 가지입니다."))
    text(s, 0.8, 1.2, 8, 0.4, "NLP Basics 기말 프로젝트 · 2026년 12월", size=16, color="C9D2D9", name="kicker")
    text(s, 0.8, 1.85, 8.6, 2.2, ["Diffusion 언어모델의 문법 점수,", "어떻게 매겨야 할까"], size=44, bold=True,
         color=WHITE, after=0, line=1.05, name="title")
    text(s, 0.8, 4.15, 7.6, 0.9, "BLiMP minimal pair로 본 LLaDA-8B와 Dream-7B의 점수 선택 문제", size=20,
         color="C9D2D9", name="subtitle")
    text(s, 0.8, 6.3, 6, 0.4, "김민서", size=16, bold=True, color=WHITE, name="author")
    # token motif: one sentence, the critical token highlighted, masks in between
    y0 = 2.0
    for k, row in enumerate([["The", "cats", ("are", {"fill": CORAL, "color": WHITE, "bold": True}), "sleeping"],
                             ["The", "cats", ("is", {"fill": "3A4654", "color": "F4A68C", "bold": True, "line": CORAL}), "sleeping"],
                             ["[M]", "cats", ("[M]", {"fill": "3A4654", "color": "8E9AA5"}), "[M]"],
                             ["[M]", "[M]", ("[M]", {"fill": "3A4654", "color": "8E9AA5"}), "[M]"]]):
        chips(s, 9.0, y0 + k * 0.72, [t if isinstance(t, tuple) else (t, {"fill": "2C3846", "color": "DCE3E8" if "[M]" not in t else "8E9AA5"}) for t in row],
              size=16, gap=0.1)

    # ------------------------------------------------------------ 2 TL;DR
    s = d.slide("TL;DR", "점수를 무엇으로 고르느냐가 문법 판정을 바꾼다",
                source="1205_종합정리.md §0, results/analysis_recommend_*_test, analysis_critical_*_test",
                notes=("세 가지만 기억하면 됩니다. 첫째, 점수를 바꾸면 판정이 12~20% 뒤집히고 이것은 계산 오차의 10배입니다. "
                       "둘째, 길이가 같은 쌍에는 PLL을 쓰면 됩니다. 미리 정한 규칙을 두 모델 모두 통과했습니다. "
                       "셋째, 이유는 문법 신호가 바뀐 토큰 하나에 있고, 그 토큰은 문장 전체를 볼 때 가장 잘 판단되기 때문입니다."))
    cards = [
        ("1", f"{min(flips_pl):.1f}–{max(flips_pl):.1f}%", "점수만 바꿔도 뒤집히는 판정",
         f"같은 모델, 같은 쌍에서 PLL과 왼쪽부터 점수가 반대 판정. 같은 점수를 다시 잴 때의 변화({min(noise_pll):.1f}–{max(noise_pll):.1f}%)의 10배 안팎"),
        ("2", "PLL", "길이가 같은 쌍의 권장 점수",
         f"미리 정한 정확도·재현성 규칙을 두 모델 모두 통과. 2위 ELBO보다 +{c1d['llada'].iloc[0, 0]:.1f} / +{c1d['dream'].iloc[0, 0]:.1f}%p"),
        ("3", f"{ctx_full['llada']:.0f}% vs {ctx_left['llada']:.0f}%", "바뀐 토큰: 전체 문맥 vs 왼쪽만",
         "문법 신호는 바뀐 토큰 하나에 있다. 그 토큰을 문장 전체로 판단하는 PLL이 가장 정확하다 (LLaDA)"),
    ]
    for i, (num, big, head, body) in enumerate(cards):
        x = 0.6 + i * 4.1
        box(s, x, 1.75, 3.8, 3.75)
        chip(s, x + 0.3, 2.0, num, fill=INK, color=WHITE, size=14, bold=True, h=0.42)
        text(s, x + 0.3, 2.6, 3.3, 0.8, big, size=36, bold=True, color=CORAL, name=f"card {num} number")
        text(s, x + 0.3, 3.45, 3.3, 0.45, head, size=17, bold=True, name=f"card {num} head")
        text(s, x + 0.3, 3.95, 3.25, 1.45, body, size=14, color=TEXT, name=f"card {num} body")
    box(s, 0.6, 5.8, 12.1, 0.95, fill=CORAL_L)
    text(s, 0.9, 5.8, 11.5, 0.95, [[("한 문장으로: ", {"bold": True, "color": CORAL}),
                                    ("\"diffusion 모델이 문법을 안다\"는 결론은 모델과 점수의 조합에 대한 결론이다.", {})]],
         size=17, anchor=MSO_ANCHOR.MIDDLE, name="one line")

    # ------------------------------------------------------------ 3 minimal pair
    s = d.slide("배경 1 · 문법 시험", "문법 시험은 한 곳만 다른 문장 쌍으로 본다",
                source="Warstadt et al. 2020 (BLiMP); 1205_종합정리.md §7",
                notes=("minimal pair는 한 군데만 다른 문장 두 개입니다. 모델이 맞는 문장에 더 높은 점수를 주면 정답입니다. "
                       "BLiMP는 이런 쌍 67,000개, 67개 paradigm, 12개 현상군으로 된 영어 시험지입니다."))
    text(s, 0.6, 1.75, 7.2, 0.4, "맞는 문장", size=14, bold=True, color=GOOD, name="good label")
    chips(s, 0.6, 2.2, ["The", "cats", ("are", {"fill": CORAL, "color": WHITE, "bold": True}), "sleeping", "."], size=22, h=0.62)
    text(s, 0.6, 3.1, 7.2, 0.4, "틀린 문장", size=14, bold=True, color=CORAL, name="bad label")
    chips(s, 0.6, 3.55, ["The", "cats", ("is", {"fill": WHITE, "color": CORAL, "bold": True, "line": CORAL}), "sleeping", "."], size=22, h=0.62)
    text(s, 0.6, 4.55, 7.0, 1.9, [
        [("규칙: ", {"bold": True}), ("모델이 맞는 문장에 더 높은 점수를 주면 정답", {})],
        [("정확도: ", {"bold": True}), ("정답인 쌍의 비율. 동점은 오답으로 센다", {})],
        [("GPT류 모델: ", {"bold": True}), ("문장 확률이 하나로 정해져 있어 채점이 분명하다", {})],
    ], size=16, bullets=True, after=8, name="rules")
    for k, (big, lab) in enumerate([("67,000", "문장 쌍"), ("67", "문법 paradigm (1,000쌍씩)"), ("12", "문법 현상군")]):
        box(s, 8.6, 1.75 + k * 1.6, 4.1, 1.4)
        text(s, 8.9, 1.85 + k * 1.6, 3.6, 0.7, big, size=34, bold=True, color=INK, name=f"stat {k}")
        text(s, 8.9, 2.55 + k * 1.6, 3.6, 0.45, lab, size=14, color=MUTED, name=f"stat {k} label")

    # ------------------------------------------------------------ 4 AR vs diffusion
    s = d.slide("배경 2 · 왜 어려운가", "Diffusion 모델에는 '문장 확률'이 하나로 정해져 있지 않다",
                source="Nie et al. 2025 (LLaDA), Ye et al. 2025 (Dream)",
                notes=("GPT 같은 모델은 왼쪽부터 한 단어씩 쓰기 때문에 확률을 그 순서대로 곱하면 끝입니다. "
                       "LLaDA나 Dream 같은 masked diffusion 모델은 전부 가린 상태에서 빈칸을 아무 순서로나 채웁니다. "
                       "순서가 정해져 있지 않으니 문장 점수를 구하는 방법이 여러 개가 됩니다. 그래서 어떤 자로 잴지가 문제가 됩니다."))
    box(s, 0.6, 1.75, 5.9, 4.95)
    text(s, 0.9, 1.95, 5.4, 0.45, "GPT · Qwen: 왼쪽에서 오른쪽으로", size=18, bold=True, name="ar head")
    for k in range(4):
        toks = ["The", "cats", "are", "sleeping"]
        row = [(t, {"fill": INK, "color": WHITE}) if i < k else ((t, {"fill": CORAL, "color": WHITE, "bold": True}) if i == k else ("?", {"fill": WHITE, "color": MUTED, "line": GRID}))
               for i, t in enumerate(toks)]
        chips(s, 0.9, 2.6 + k * 0.62, row, size=15, h=0.46)
    text(s, 0.9, 5.2, 5.4, 1.3, [[("순서가 하나뿐 → ", {}), ("점수도 하나", {"bold": True, "color": CORAL})],
                                  "P(The) × P(cats | The) × P(are | The cats) × …"], size=15, after=6, name="ar body")
    box(s, 6.83, 1.75, 5.9, 4.95)
    text(s, 7.13, 1.95, 5.4, 0.45, "LLaDA · Dream: 빈칸을 아무 순서로나", size=18, bold=True, name="diff head")
    states = [["[M]", "[M]", "[M]", "[M]"], ["[M]", "[M]", "[M]", "sleeping"], ["[M]", "cats", "[M]", "sleeping"], ["The", "cats", "are", "sleeping"]]
    for k, row in enumerate(states):
        prev = states[k - 1] if k else row
        chips(s, 7.13, 2.6 + k * 0.62, [(t, {"fill": WHITE, "color": MUTED, "line": GRID}) if t == "[M]" else
                                         ((t, {"fill": CORAL, "color": WHITE, "bold": True}) if prev[i] == "[M]" and k else (t, {"fill": INK, "color": WHITE}))
                                         for i, t in enumerate(row)], size=15, h=0.46)
    text(s, 7.13, 5.2, 5.4, 1.3, [[("순서가 정해져 있지 않음 → ", {}), ("점수 매기는 방법이 여러 개", {"bold": True, "color": CORAL})],
                                   "같은 문장도 어떤 방법으로 재느냐에 따라 값이 다르다"], size=15, after=6, name="diff body")

    # ------------------------------------------------------------ 5 four scores
    s = d.slide("배경 3 · 네 가지 점수", "같은 모델을 네 가지 자로 잰다",
                source="1205_종합정리.md §7, paper_draft.md §4",
                notes=("PLL은 한 단어씩만 가리고 나머지를 다 보여 준 채 맞히게 한 값의 합입니다. 엄밀한 확률은 아닙니다. "
                       "ELBO는 무작위로 여러 개를 가리고 맞히는 것을 반복해 평균한 값으로, 모델이 학습한 목표입니다. 무작위라 흔들립니다. "
                       "DUEL은 채우는 순서 하나를 정해 그 순서대로 정확한 확률을 구합니다. 왼쪽부터, 자신 있는 것부터 두 가지를 썼습니다. "
                       "참고로 GPT류 모델인 Qwen2.5-7B도 같이 채점했습니다. Dream은 Qwen에서 출발한 모델입니다."))
    rows = [["점수", "어떻게 재나", "문장당 모델 호출", "성질"],
            ["PLL", "한 토큰만 가리고, 나머지를 다 보여 준 채 맞힐 확률을 모두 더함", "n번", "값이 일정 · 엄밀한 확률은 아님"],
            ["ELBO", "무작위로 여러 토큰을 가리고 맞히기를 K번 반복해 평균 (학습 목표)", "K번 (512)", "확률의 하한 · 무작위라 흔들림"],
            ["DUEL 왼쪽부터", "왼쪽부터 한 토큰씩 채우는 순서로 정확한 확률 계산", "n번", "정확한 확률 · 순서 하나에 의존"],
            ["DUEL 자신 있는 것부터", "모델이 가장 자신 있는 칸부터 채우는 순서로 정확한 확률 계산", "n번 (순차)", "정확한 확률 · float32 필요"],
            ["Qwen2.5-7B (참고)", "GPT류 모델의 보통 문장 확률", "1번", "Dream의 출발 모델"]]
    cols = [None, SCORE["pll"], SCORE["elbo_mc512"], SCORE["duel_l2r"], SCORE["duel_conf"], SCORE["qwen"]]
    tc = [[None] * 4] + [[c, None, None, None] for c in cols[1:]]
    tc[4][0] = "7D8B94"
    table(s, 0.6, 1.8, [2.75, 5.35, 1.85, 2.15], rows, row_h=0.72, size=15, colors=tc,
          align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER, PP_ALIGN.LEFT], name="scores table")
    text(s, 0.6, 6.25, 12.1, 0.5, [[("n", {"italic": True}), (" = 문장의 토큰 수. 같은 모델 출력에서 네 점수를 모두 계산하므로, 차이는 오직 '어떻게 재느냐'에서 나온다.", {})]],
         size=14, color=MUTED, name="footnote")

    # ------------------------------------------------------------ 6 questions + hypotheses
    s = d.slide("질문과 가설", "두 질문, 여덟 가설",
                source="1205_종합정리.md §1",
                notes=("핵심 질문은 두 개입니다. 점수가 판정을 바꾸는가, 그렇다면 무엇을 써야 하는가. "
                       "이를 여덟 개 가설로 나눴고, 대부분 지지되었습니다. H6과 H7은 겉보기 효과 대부분이 문법 현상 구성 탓이라 부분 지지입니다."))
    for k, (q, body) in enumerate([("Q1", "점수 선택이 같은 쌍의 판정을 노이즈 이상으로 바꾸는가?"),
                                    ("Q2", "바꾼다면, 문법 채점에는 어떤 점수를 써야 하는가?")]):
        box(s, 0.6, 1.8 + k * 2.15, 4.3, 1.9)
        chip(s, 0.9, 2.05 + k * 2.15, q, fill=CORAL, color=WHITE, size=15, bold=True, h=0.44)
        text(s, 0.9, 2.65 + k * 2.15, 3.75, 0.95, body, size=17, bold=True, name=f"{q} text")
    hyp = [["", "가설", "판정"],
           ["H1", "점수에 따라 판정이 노이즈 이상으로 뒤집힌다", "지지"],
           ["H2", "점수 사이에 안정적인 정확도 순위가 있다", "지지"],
           ["H3", "뒤집힘은 특정 문법 현상에 몰린다", "지지"],
           ["H4", "판정이 채우는 순서에 달려 있다", "지지"],
           ["H5", "표본 ELBO는 흔한 표본 수에서 판정을 바꿀 만큼 흔들린다", "지지"],
           ["H6", "바뀐 토큰이 앞쪽일수록 뒤집힘이 많다", "부분"],
           ["H7", "문장이 길수록 뒤집힘이 많다", "부분"],
           ["H8", "(계획 외) 문장 앞뒤 토큰이 판정을 바꾼다", "지지 (개발용)"]]
    hc = [[None] * 3] + [[None, None, GOOD if r[2].startswith("지지") else PART] for r in hyp[1:]]
    table(s, 5.25, 1.8, [0.65, 5.4, 1.45], hyp, row_h=0.52, size=14, colors=hc,
          bold_cells={(i, 2) for i in range(1, 9)}, name="hypotheses")

    # ------------------------------------------------------------ 7 setup
    s = d.slide("실험 설계", "규칙을 먼저 정하고, 숨겨 둔 데이터로 결론을 냈다",
                source="1205_종합정리.md §7–8, gpu_usage.md",
                notes=("67,000쌍 중 6,700쌍만 개발용으로 써서 모든 설계를 정했고, 나머지 60,300쌍은 숨겨 두었다가 최종 수치에만 썼습니다. "
                       "어떤 점수를 권고할지 정하는 규칙도 12월 1일, 숨긴 데이터를 보기 전에 확정했습니다. "
                       "결론은 두 문장의 토큰 수가 같은 쌍에만 내립니다. 길이가 다르면 점수 합이 길이 자체에 끌려가기 때문입니다."))
    for k, (big, lab) in enumerate([("60,300", "보류 집합 쌍 (최종 수치)"), ("6,700", "개발용 쌍 (설계 결정)"),
                                    ("2 + 1", "diffusion 모델 + Qwen 기준"), ("64.5", "GPU시간 (대부분 A100)")]):
        box(s, 0.6 + k * 3.07, 1.75, 2.85, 1.75)
        text(s, 0.85 + k * 3.07, 1.9, 2.4, 0.75, big, size=34, bold=True, color=CORAL if k == 0 else INK, name=f"stat {k}")
        text(s, 0.85 + k * 3.07, 2.7, 2.4, 0.6, lab, size=14, color=MUTED, name=f"stat {k} label")
    steps = [("11/17–12/01", "개발용 6,700쌍으로 채점 코드·문맥 설정·문턱값 결정"),
             ("12/01", "권고 규칙(C1–C3) 확정. 보류 집합은 아직 안 봄"),
             ("12/01–02", "보류 60,300쌍 × 두 모델 채점"),
             ("12/04–05", "규칙 적용 → PLL 권고. 원인 분석 후 실험 동결")]
    for k, (when, what) in enumerate(steps):
        x = 0.6 + k * 3.07
        chip(s, x, 3.95, f"{k + 1}", fill=INK, color=WHITE, size=14, bold=True, h=0.42)
        if k < 3:
            ln = s.shapes.add_connector(1, Inches(x + 0.55), Inches(4.16), Inches(x + 2.95), Inches(4.16))
            ln.line.color.rgb = rgb(GRID)
            ln.line.width = Pt(2)
        text(s, x, 4.55, 2.85, 0.4, when, size=15, bold=True, color=CORAL, name=f"step {k} when")
        text(s, x, 4.95, 2.8, 1.2, what, size=14, name=f"step {k} what")
    box(s, 0.6, 6.15, 12.1, 0.65, fill=CORAL_L)
    text(s, 0.9, 6.15, 11.6, 0.65, [[("결론 범위: ", {"bold": True, "color": CORAL}),
                                     ("두 문장의 토큰 수가 같은 쌍 (짧은 쌍 = 8토큰 이하, 긴 쌍 = 9토큰 이상). 길이가 다른 쌍은 따로 보고", {})]],
         size=15, anchor=MSO_ANCHOR.MIDDLE, name="scope")

    # ------------------------------------------------------------ 8 accuracy
    keys = ["pll", "elbo_mc512", "duel_l2r", "duel_conf", "qwen"]
    s = d.slide("결론 1 · 점수가 판정을 바꾼다", "정확도 순위는 네 조건에서 모두 같다",
                source="results/analysis_long_{llada,dream}_test/A_accuracy_by_group.csv (보류 집합, 길이가 같은 쌍)",
                notes=("보류 집합의 정확도입니다. 모델 둘, 길이 그룹 둘, 네 조건 모두에서 PLL > ELBO > 왼쪽부터·자신 있는 것부터 순서가 같습니다. "
                       "PLL과 왼쪽부터의 차이는 7점 안팎입니다. 짧은 쌍에서는 diffusion 모델의 PLL이 GPT류 모델인 Qwen보다도 높습니다."))
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.6, 8.75, 5.3, gcats,
          [(SNAME[k], [acc[m][g][k] for m, g in groups]) for k in keys], [SCORE[k] for k in keys],
          vmin=50, vmax=100, gap=55, overlap=-8, label_size=10, name="accuracy chart")
    text(s, 0.6, 1.5, 8, 0.3, "정확도 (%) · 세로축은 50%(우연)에서 시작", size=12, color=MUTED, name="chart caption")
    text(s, 9.55, 1.75, 3.2, 4.8, [
        [("PLL > ELBO > DUEL", {"bold": True, "color": CORAL})],
        "두 모델 × 두 길이 그룹, 네 조건 모두 같은 순서",
        [(f"PLL − 왼쪽부터 ≈ {acc['llada']['short']['pll'] - acc['llada']['short']['duel_l2r']:.0f}점", {"bold": True})],
        "같은 모델인데 점수만 바꿔서 생기는 차이",
        [("짧은 쌍에서 PLL은 Qwen보다 높다", {"bold": True})],
        f"LLaDA {llada_pll_s:.1f}%, Dream {acc['dream']['short']['pll']:.1f}% vs Qwen {acc['llada']['short']['qwen']:.1f}%",
    ], size=15, after=5, name="takeaways")

    # ------------------------------------------------------------ 9 flips vs noise
    s = d.slide("결론 1 · 점수가 판정을 바꾼다", "점수를 바꾸면 판정이 노이즈의 10배 넘게 뒤집힌다",
                source="results/analysis_recommend_*_test/threshold_sensitivity.csv, C2_remeasurement.csv",
                notes=("PLL과 왼쪽부터가 반대 판정을 내린 쌍의 비율입니다. 짧은 쌍 12~15%, 긴 쌍 약 20%입니다. "
                       "점수 차가 둘 다 0.5 nat을 넘는 확실한 뒤집힘만 세도 3분의 2가 남습니다. "
                       "같은 PLL을 BF16과 float32로 다시 재면 판정이 0.3~1.7%만 바뀝니다. 그러니 점수 간 차이는 계산 오차로 설명되지 않습니다."))
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.6, 8.75, 5.3, gcats,
          [("PLL ↔ 왼쪽부터: 전체 뒤집힘", flips_pl),
           ("그중 확실한 뒤집힘 (둘 다 > 0.5 nat)", [flip(m, "pll | duel_l2r", g, "0.5") for m, g in groups]),
           ("같은 PLL 재측정 (BF16 ↔ float32)", noise_pll)],
          [CORAL, "F4A68C", SCORE["duel_conf"]], vmin=0, vmax=25, gap=70, overlap=-8, name="flip chart")
    text(s, 0.6, 1.5, 8, 0.3, "판정이 바뀐 쌍의 비율 (%)", size=12, color=MUTED, name="chart caption")
    stat(s, 9.6, 1.8, 3.1, "10배", "점수 간 뒤집힘 ÷ 같은 점수 재측정의 뒤집힘 (네 조건 모두 최소 약 10배)", big_size=44)
    text(s, 9.6, 3.75, 3.1, 2.9, [
        "배치를 바꿔 다시 재면 0.00–0.03%만 바뀐다",
        "PLL ↔ 왼쪽부터는 무작위 추출이 없어 시드 노이즈도 없다",
        "문턱값을 2 nat까지 올려도 2.3–4.2%가 남는다",
    ], size=14, bullets=True, after=8, name="notes")

    # ------------------------------------------------------------ 10 score vs model (new)
    s = d.slide("결론 1 · 새 분석", "점수를 바꾸는 것은 모델을 바꾸는 것만큼 판정을 바꾼다",
                source="results/analysis_slides/S1_disagreement_matrix.csv, S1_summary.csv (두 토크나이저 모두 길이가 같은 51,474쌍)",
                notes=("이번에 새로 한 분석입니다. 모델 2개 × 점수 4개, 8가지 조합 사이에서 판정이 엇갈리는 비율을 모두 쟀습니다. "
                       "같은 모델에서 점수만 바꿀 때 평균 15.2%, 같은 점수에서 모델만 바꿀 때도 평균 15.2%로 똑같습니다. "
                       "특히 LLaDA-PLL과 Dream-PLL은 12.9%만 엇갈리는데, LLaDA 안에서 PLL과 왼쪽부터는 16.3%가 엇갈립니다. "
                       "즉 '어떤 모델이냐' 못지않게 '어떤 점수냐'가 결론을 정합니다."))
    labs = list(mat.index)
    short = {"PLL": "PLL", "ELBO": "ELBO", "L2R": "왼쪽", "Conf": "자신"}
    nice = [f"{'L' if l.startswith('llada') else 'D'}·{short[l.split()[1]]}" for l in labs]
    rows = [[""] + nice] + [[nice[i]] + [("" if i == j else f"{mat.iloc[i, j]:.1f}") for j in range(len(labs))] for i in range(len(labs))]
    fills = [[None] * 9] + [[CARD] + [("FFFFFF" if i == j else ramp(mat.iloc[i, j], 8, 21)) for j in range(8)] for i in range(8)]
    tcol = [[None] * 9] + [[TEXT] + [(WHITE if i != j and lum(ramp(mat.iloc[i, j], 8, 21)) < 0.55 else TEXT) for j in range(8)] for i in range(8)]
    bold = {(i + 1, j + 1) for i in range(8) for j in range(8) if {labs[i], labs[j]} in ({"llada PLL", "dream PLL"}, {"llada PLL", "llada L2R"})}
    table(s, 0.6, 1.75, [0.95] + [0.83] * 8, rows, row_h=0.5, size=13, fills=fills, colors=tcol, bold_cells=bold,
          align=[PP_ALIGN.LEFT] + [PP_ALIGN.CENTER] * 8, name="disagreement matrix")
    text(s, 0.6, 6.35, 7.6, 0.5, "L = LLaDA, D = Dream · 왼쪽 = 왼쪽부터, 자신 = 자신 있는 것부터 · 칸 = 두 조합이 반대 판정을 낸 쌍의 % (진할수록 큼)",
         size=11, color=MUTED, name="legend")
    sm = dict(zip(s1.comparison, s1["disagreement %"]))
    box(s, 8.6, 1.75, 4.1, 2.25)
    text(s, 8.85, 1.9, 1.85, 0.4, "점수만 바꿈", size=14, color=MUTED, name="a label")
    text(s, 8.85, 2.3, 1.85, 0.8, f"{float(sm['same model, different score (mean of 12)']):.1f}%", size=34, bold=True, color=CORAL, name="a num")
    text(s, 10.75, 1.9, 1.85, 0.4, "모델만 바꿈", size=14, color=MUTED, name="b label")
    text(s, 10.75, 2.3, 1.85, 0.8, f"{float(sm['same score, different model (mean of 4)']):.1f}%", size=34, bold=True, color=INK, name="b num")
    text(s, 8.85, 3.2, 3.7, 0.7, "평균 판정 불일치율. 두 선택의 무게가 같다", size=13, name="ab note")
    pl = sm["same model, PLL vs L2R (LLaDA, Dream)"].split(", ")
    text(s, 8.6, 4.3, 4.1, 2.4, [
        [("LLaDA-PLL vs Dream-PLL: ", {"bold": True}), (f"{float(sm['same score PLL, LLaDA vs Dream']):.1f}%", {"bold": True, "color": CORAL})],
        [("LLaDA 안의 PLL vs 왼쪽부터: ", {"bold": True}), (f"{pl[0]}%", {"bold": True, "color": CORAL})],
        "다른 두 모델을 PLL로 잰 판정이, 한 모델을 두 점수로 잰 판정보다 더 비슷하다",
    ], size=14, bullets=True, after=8, name="matrix notes")

    # ------------------------------------------------------------ 11 phenomena
    s = d.slide("결론 1 · 어디서 갈리나", "뒤집힘은 양화사·섬 제약·NPI에 몰린다",
                source="results/analysis_long_{llada,dream}_test/E_by_phenomenon.csv (짧은·긴 쌍을 쌍 수로 가중 평균)",
                notes=("문법 현상별로 PLL과 왼쪽부터가 엇갈린 비율입니다. 한정사–명사 일치나 조응사 일치처럼 가까운 일치에서는 적고, "
                       "양화사, 섬 제약, NPI, 결속처럼 문장 구조를 넓게 봐야 하는 현상에서 많습니다. "
                       "극단적인 예로 LLaDA 긴 쌍의 양화사는 PLL로 78.1%, 왼쪽부터로 57.0%입니다. 점수만 바꿔 21점이 달라집니다."))
    fl = {}
    for m in MNAME:
        e = eph[m].fillna(0)
        n = e["short pairs"] + e["long pairs"]
        fl[m] = (e["short pairs"] * e["short flip"] + e["long pairs"] * e["long flip"]) / n
    order = (fl["llada"] + fl["dream"]).sort_values().index
    chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.45, 1.6, 7.9, 5.35, [PHEN[p] for p in order],
          [(MNAME[m], [fl[m][p] for p in order]) for m in MNAME], [MODEL[m] for m in MNAME],
          vmin=0, vmax=30, gap=45, overlap=-5, label_size=10, name="phenomenon flips")
    text(s, 0.6, 1.5, 7.5, 0.3, "PLL ↔ 왼쪽부터 판정이 엇갈린 쌍의 비율 (%), 길이가 같은 쌍", size=12, color=MUTED, name="chart caption")
    q = eph["llada"].loc["quantifiers"]
    box(s, 8.75, 1.75, 3.95, 2.6)
    text(s, 9.0, 1.9, 3.5, 0.4, "LLaDA · 긴 쌍 · 양화사", size=14, bold=True, color=MUTED, name="q head")
    text(s, 9.0, 2.35, 1.7, 0.4, "PLL", size=14, color=SCORE["pll"], bold=True, name="q pll label")
    text(s, 9.0, 2.7, 1.7, 0.7, f"{q['long pll']:.1f}%", size=32, bold=True, color=SCORE["pll"], name="q pll")
    text(s, 10.8, 2.35, 1.8, 0.4, "왼쪽부터", size=14, color=SCORE["duel_l2r"], bold=True, name="q l2r label")
    text(s, 10.8, 2.7, 1.8, 0.7, f"{q['long l2r']:.1f}%", size=32, bold=True, color=SCORE["duel_l2r"], name="q l2r")
    text(s, 9.0, 3.6, 3.5, 0.6, f"같은 모델, 같은 문장인데 {q['long pll'] - q['long l2r']:.0f}점 차이", size=14, name="q note")
    text(s, 8.75, 4.7, 3.95, 2.0, [
        "가까운 일치(한정사–명사, 조응사)는 거의 안 갈린다",
        "문장 구조를 넓게 봐야 하는 현상에서 많이 갈린다",
        "현상별 순위는 짧은·긴 쌍에서 비슷하다 (순위 상관 0.69 / 0.70)",
    ], size=14, bullets=True, after=6, name="phen notes")

    # ------------------------------------------------------------ 12 rule
    s = d.slide("결론 2 · 무엇을 써야 하나", "권고 규칙은 숨긴 데이터를 보기 전에 정했다",
                source="test_plan_2026-12-01.md",
                notes=("결과를 보고 나서 기준을 고르면 결론이 기준에 맞춰지는 문제가 생깁니다. 그래서 12월 1일, 보류 집합을 보기 전에 규칙을 확정했습니다. "
                       "C1은 정확도 1위이면서 다른 모든 점수와의 차이의 95% 구간이 0을 넘고, 12개 현상군 중 9개 이상에서 1위일 것. "
                       "C2는 다시 쟀을 때 판정이 바뀌는 비율이 2% 이하일 것. C3 비용은 보고만 합니다. 두 모델 결과가 같아야 권고합니다."))
    crit = [("C1", "정확도", "paradigm 평균 정확도 1위", "다른 모든 점수와의 차이의 95% 구간이 0을 넘음", "12개 현상군 중 9개 이상에서 1위"),
            ("C2", "재현성", "같은 점수를 다시 쟀을 때", "판정이 바뀌는 비율 2% 이하", "시드 · 정밀도 · 배치를 바꿔 측정"),
            ("C3", "비용", "문장당 모델 호출 수", "통과 기준 없이 보고만", "PLL n번 · DUEL n번 · ELBO K번")]
    for k, (c, name, a, b, cc) in enumerate(crit):
        x = 0.6 + k * 4.1
        box(s, x, 1.8, 3.8, 3.6)
        chip(s, x + 0.3, 2.05, c, fill=CORAL if k < 2 else "7D8B94", color=WHITE, size=16, bold=True, h=0.46)
        text(s, x + 1.05, 2.07, 2.5, 0.45, name, size=20, bold=True, anchor=MSO_ANCHOR.MIDDLE, name=f"{c} name")
        text(s, x + 0.3, 2.8, 3.25, 2.5, [a, b, cc], size=15, bullets=True, after=8, name=f"{c} body")
    box(s, 0.6, 5.75, 12.1, 1.0, fill=CORAL_L)
    text(s, 0.9, 5.75, 11.6, 1.0, [[("권고 조건: ", {"bold": True, "color": CORAL}),
                                    ("두 모델(LLaDA, Dream)에서 결과가 같아야 한다. 규칙을 적용하는 스크립트는 보류 집합 채점 후, 결과를 보기 전에 작성", {})]],
         size=15, anchor=MSO_ANCHOR.MIDDLE, name="rule note")

    # ------------------------------------------------------------ 13 rule results
    s = d.slide("결론 2 · 무엇을 써야 하나", "PLL이 두 모델 모두에서 규칙을 통과했다",
                source="results/analysis_recommend_{llada,dream}_test/ (C1_accuracy, C1_differences, C1_by_phenomenon, C2_remeasurement)",
                notes=("규칙 적용 결과입니다. 두 모델 모두 PLL이 paradigm 평균 정확도 1위이고, 2위 ELBO와의 차이 구간이 0을 넘습니다. "
                       "현상군 1위는 LLaDA 10개, Dream 9개로 기준선입니다. 재측정 최악은 Dream 긴 쌍 1.67%로 2% 기준 안입니다. "
                       "반면 ELBO는 정확도 2위지만 표본 512개로도 판정이 6%씩 흔들려 C2에서 떨어집니다."))

    def worst(m, sc):
        t = c2[m]
        return t[t.score == sc]["judgments changed %"].max()

    nb = {m: int((c1p[m].best == "pll").sum()) for m in MNAME}
    macro = {m: c1[m]["mean over paradigms (%)"] for m in MNAME}
    rows = [["항목", "LLaDA", "Dream"],
            ["paradigm 평균 정확도: PLL / ELBO / 왼쪽부터 / 자신 있는 것부터"] +
            [" / ".join(r1(macro[m][k]) for k in ["pll", "elbo_mc512", "duel_l2r", "duel_conf"]) for m in MNAME],
            ["PLL − ELBO [95% 구간]"] + [f"+{c1d[m].iloc[0, 0]:.1f} {c1d[m].iloc[0, 1]}" for m in MNAME],
            ["PLL이 1위인 현상군 (12개 중)"] + [f"{nb[m]}" + (" (기준선)" if nb[m] == 9 else "") for m in MNAME],
            ["C1 정확도", "통과", "통과"],
            ["재측정 판정 변화, 최악: PLL"] + [f"{worst(m, 'pll'):.2f}%" for m in MNAME],
            ["재측정 판정 변화, 긴 쌍: ELBO K=512 / 128"] + [f"{c2v(m, 'elbo_mc512', 'another seed at K = 512 (estimated), long'):.1f}% / {c2v(m, 'elbo_mc128', 'another seed at K = 128 (measured, 4 chunks), long'):.1f}%" for m in MNAME],
            ["C2 재현성 (PLL)", "통과", "통과"]]
    fills = [[None] * 3] + [[None] * 3 for _ in rows[1:]]
    colors = [[None] * 3] + [[None] * 3 for _ in rows[1:]]
    for i in (4, 7):
        fills[i] = [CORAL_L] * 3
        colors[i] = [TEXT, CORAL, CORAL]
    table(s, 0.6, 1.75, [6.1, 3.0, 3.0], rows, row_h=0.56, size=15, fills=fills, colors=colors,
          bold_cells={(4, 1), (4, 2), (7, 1), (7, 2)}, name="rule results")
    text(s, 0.6, 6.35, 12.1, 0.5, "ELBO는 정확도 2위지만 무작위 추출 때문에 C2에서 떨어진다 · C1을 '네 점수의 전체 순서가 같은 현상군 9개 이상'으로 엄격하게 읽으면 둘 다 탈락 (LLaDA 4개, Dream 7개)",
         size=13, color=MUTED, name="caveat")

    # ------------------------------------------------------------ 14 where ELBO wins
    s = d.slide("결론 2 · 단서", "PLL이 모든 현상에서 이기지는 않는다",
                source="results/analysis_recommend_{llada,dream}_test/C1_by_phenomenon.csv",
                notes=("현상군별로 PLL 정확도에서 ELBO 정확도를 뺀 값입니다. 오른쪽(양수)이면 PLL이 낫습니다. "
                       "대부분 PLL이 앞서지만 결속과 조응사 일치는 두 모델 모두 ELBO가 낫고, 양화사는 Dream에서 ELBO가 낫습니다. "
                       "조응사 일치(himself/herself)는 선행사가 왼쪽에 있어서 문맥을 일부 가리는 점수도 잘 맞힙니다."))
    gap = {m: c1p[m]["pll"] - c1p[m]["elbo_mc512"] for m in MNAME}
    order = (gap["llada"] + gap["dream"]).sort_values().index
    chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.45, 1.6, 8.0, 5.35, [PHEN[p] for p in order],
          [(MNAME[m], [gap[m][p] for p in order]) for m in MNAME], [MODEL[m] for m in MNAME],
          vmin=-6, vmax=14, gap=45, overlap=-5, label_size=10, fmt='+0.0;-0.0;0.0', pct_axis=False, name="pll minus elbo")
    text(s, 0.6, 1.5, 7.8, 0.3, "PLL 정확도 − ELBO 정확도 (%p) · 양수 = PLL이 더 정확", size=12, color=MUTED, name="chart caption")
    text(s, 8.85, 1.8, 3.85, 4.9, [
        [("ELBO가 더 나은 곳", {"bold": True, "color": SCORE["elbo_mc512"]})],
        "결속, 조응사 일치 (두 모델)",
        "양화사 (Dream)",
        [("PLL이 크게 앞서는 곳", {"bold": True, "color": CORAL})],
        "생략, 섬 제약, NPI 허가: 5–10점",
        [("해석", {"bold": True})],
        "선행사가 왼쪽에 있는 현상은 문맥을 일부 가려도 잘 풀린다. 권고는 '평균적으로 PLL'이고, 현상별 결론은 두 점수를 같이 보고하는 편이 안전하다",
    ], size=14, after=5, name="elbo notes")

    # ------------------------------------------------------------ 15 ELBO noise
    s = d.slide("결론 2 · ELBO의 문제", "표본 ELBO는 공식 기본값에서 판정이 12% 흔들린다",
                source="results/analysis_long_*_test/B_mc_noise.csv, analysis_recommend_*_test/C2_remeasurement.csv (K=512는 표준오차로 추정)",
                notes=("ELBO는 무작위로 가리는 위치를 뽑아 평균하므로 시드를 바꾸면 값이 달라집니다. "
                       "LLaDA 공식 코드 기본값인 K=128에서는 긴 쌍의 12%가 시드만 바꿔도 판정이 뒤집힙니다. "
                       "512개로 늘려도 6%로, 2% 재현성 기준을 넘습니다. PLL은 최악이 1.7%입니다."))
    ks = ["K = 32", "K = 128 (공식 기본값)", "K = 512"]
    ser = []
    for m, g in groups:
        key = "equal, <= 8 tokens" if g == "short" else "equal, > 8 tokens"
        ser.append((f"{MNAME[m]} {gname[g]}", [mcn[m].loc[key, "seed-flip K=32 (%)"], mcn[m].loc[key, "seed-flip K=128 (%)"],
                                               c2v(m, "elbo_mc512", f"another seed at K = 512 (estimated), {g}")]))
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.6, 8.75, 5.3, ks, ser, ["7FA8B5", MODEL["llada"], "F5CE8F", MODEL["dream"]],
          vmin=0, vmax=25, gap=60, overlap=-8, name="elbo noise")
    text(s, 0.6, 1.5, 8, 0.3, "시드만 바꿔 다시 쟀을 때 판정이 바뀐 쌍의 비율 (%)", size=12, color=MUTED, name="chart caption")
    stat(s, 9.6, 1.8, 3.1, "2%", "재현성 기준 (C2)", color=INK, big_size=40)
    text(s, 9.6, 3.45, 3.1, 3.3, [
        f"PLL의 최악: {worst('llada', 'pll'):.2f}% (LLaDA), {worst('dream', 'pll'):.2f}% (Dream)",
        "ELBO는 K=512에서도 긴 쌍 6% → 기준 초과",
        "공식 코드의 표본 추출에는 편향도 있다 (길이가 같은 쌍에서는 0.54%만 영향)",
    ], size=14, bullets=True, after=8, name="noise notes")

    # ------------------------------------------------------------ 16 unequal length
    s = d.slide("결론 2 · 적용 범위", "길이가 다른 쌍에는 PLL을 쓰면 안 된다",
                source="results/analysis_plan1201_llada_test/E3_unequal_length.csv (LLaDA, 점수 합 비교)",
                notes=("두 문장의 토큰 수가 다르면 점수 합이 길이에 끌려갑니다. PLL은 긴 문장을 좋아해서, 맞는 문장이 길면 95%를 맞히지만 "
                       "틀린 문장이 길면 57%로 떨어집니다. 나머지 점수와 Qwen은 반대로 짧은 문장을 좋아합니다. "
                       "그래서 권고는 길이가 같은 쌍에만 적용합니다. 보류 집합의 약 13%가 길이가 다른 쌍입니다."))
    u = uneq[uneq["compared as"] == "sum"].set_index("score")
    uk = ["pll", "elbo_mc512", "duel_l2r", "duel_conf", "qwen"]
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.6, 8.75, 5.3, [SNAME[k].replace(" (참고)", "") for k in uk],
          [("맞는 문장이 더 길 때", [u.loc[k, "good sentence longer"] for k in uk]),
           ("틀린 문장이 더 길 때", [u.loc[k, "bad sentence longer"] for k in uk])],
          [INK, "F4A68C"], vmin=0, vmax=100, gap=70, overlap=-8, name="unequal chart")
    text(s, 0.6, 1.5, 8, 0.3, "정확도 (%) · LLaDA, 길이가 다른 쌍", size=12, color=MUTED, name="chart caption")
    text(s, 9.6, 1.8, 3.1, 4.9, [
        [("PLL은 긴 문장 편", {"bold": True, "color": CORAL})],
        f"{u.loc['pll', 'good sentence longer']:.1f}% vs {u.loc['pll', 'bad sentence longer']:.1f}%",
        [("나머지는 짧은 문장 편", {"bold": True})],
        "ELBO, DUEL, Qwen 모두 틀린 문장이 길 때 더 잘 맞힌다",
        [("그래서", {"bold": True})],
        "권고는 길이가 같은 쌍(보류 집합의 약 87%)에만 적용",
    ], size=15, after=5, name="unequal notes")

    # ------------------------------------------------------------ 17 margin (new)
    s = d.slide("결론 2 · 새 분석", "점수 차가 작은 판정은 믿기 어렵다",
                source="results/analysis_slides/S3_accuracy_by_margin.csv",
                notes=("이번에 새로 본 것입니다. 맞는 문장과 틀린 문장의 점수 차 크기별로 정확도를 나눴습니다. "
                       "점수 차가 1 nat 미만이면 거의 동전 던지기이고, 8 nat 이상이면 97~98%입니다. "
                       "PLL은 큰 차이를 내는 쌍이 많아서(38%) 정확도가 높습니다. 왼쪽부터는 그런 쌍이 10% 미만입니다. "
                       "실용적 함의: 점수 차를 판정과 함께 보고하면 믿을 만한 판정과 아닌 판정을 구분할 수 있습니다."))
    bins = list(dict.fromkeys(s3["margin bin"]))
    bl = [b.replace("[", "").replace(")", "").replace(", inf", " 이상").replace(", ", "–") for b in bins]
    combos = [("llada", "PLL"), ("dream", "PLL"), ("llada", "L2R"), ("dream", "L2R")]
    ser = [(f"{MNAME[m]} {'PLL' if sc == 'PLL' else '왼쪽부터'}",
            [s3[(s3.model == m) & (s3.score == sc) & (s3["margin bin"] == b)]["accuracy %"].iloc[0] for b in bins]) for m, sc in combos]
    ch = chart(s, XL_CHART_TYPE.LINE_MARKERS, 0.45, 1.6, 7.6, 5.3, bl, ser,
               [SCORE["pll"], SCORE["pll"], SCORE["duel_l2r"], SCORE["duel_l2r"]], vmin=40, vmax=100, labels=False,
               dashes=[False, True, False, True], name="margin chart")
    ch.category_axis.has_title = True
    ch.category_axis.axis_title.text_frame.text = "점수 차 |맞는 문장 − 틀린 문장| (nat)"
    style_run(ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0], 12, False, MUTED)
    text(s, 0.6, 1.5, 7.4, 0.3, "정확도 (%) · 실선 = LLaDA, 점선 = Dream", size=12, color=MUTED, name="chart caption")
    share = {(m, sc): s3[(s3.model == m) & (s3.score == sc)]["share of pairs %"].tolist() for m, sc in combos}
    rows = [["점수 차", "PLL\n쌍 비율", "왼쪽부터\n쌍 비율"]] + [[bl[i], f"{share[('llada', 'PLL')][i]:.0f}%", f"{share[('llada', 'L2R')][i]:.0f}%"] for i in range(len(bins))]
    table(s, 8.45, 1.75, [1.3, 1.4, 1.55], rows, row_h=0.46, size=14, name="margin share")
    s.shapes[-1].table.rows[0].height = Inches(0.66)
    text(s, 8.45, 5.15, 4.25, 1.6, [
        "1 nat 미만: 정확도 50–60%",
        "8 nat 이상: PLL 97–98%",
        "PLL은 8 nat 이상인 쌍이 38%, 왼쪽부터는 10% (LLaDA)",
    ], size=14, bullets=True, after=6, name="margin notes")

    # ------------------------------------------------------------ 18 critical token idea
    s = d.slide("결론 3 · 왜 PLL인가", "한 토큰만 다른 쌍에서는 '바뀐 토큰'만 따로 볼 수 있다",
                source="scripts/analyze_critical.py, 1205_종합정리.md §4",
                notes=("한 토큰 위치만 다른 쌍이 길이가 같은 쌍의 약 69%입니다. 이런 쌍에서 바뀐 토큰을 가리면 두 문장이 모델에게 똑같은 입력이 됩니다. "
                       "그러면 '이 문맥에서 are와 is 중 무엇이 더 그럴듯한가'를 깨끗하게 물어볼 수 있습니다. "
                       "이때 모델에게 문장 전체를 보여 줄 수도, 왼쪽만, 오른쪽만, 아무것도 안 보여 줄 수도 있습니다. "
                       "PLL은 문장 전체를 보여 준 경우이고, 왼쪽부터 점수는 왼쪽만 보여 준 경우입니다."))
    toks = ["The", "documentaries", "about", "politics", "■", "irritating", "Deanna"]
    rows_ctx = [("문장 전체", "PLL이 보는 것", [1, 1, 1, 1, 0, 1, 1]), ("왼쪽만", "왼쪽부터가 보는 것", [1, 1, 1, 1, 0, 0, 0]),
                ("오른쪽만", "", [0, 0, 0, 0, 0, 1, 1]), ("아무것도 안 보임", "", [0, 0, 0, 0, 0, 0, 0])]
    text(s, 0.6, 1.7, 12.1, 0.4, "바뀐 토큰(■)을 가리면 두 문장은 똑같은 입력이 된다 → are / is 중 무엇을 고르나?", size=16, bold=True, name="idea")
    chips(s, 0.6, 2.25, ["The", "documentaries", "about", "politics", ("are", {"fill": GOOD, "color": WHITE, "bold": True}),
                         ("/", {"fill": WHITE, "color": MUTED}), ("is", {"fill": WHITE, "color": CORAL, "bold": True, "line": CORAL}), "irritating", "Deanna."], size=16, h=0.48, gap=0.08)
    for k, (lab, who, vis_) in enumerate(rows_ctx):
        y = 3.2 + k * 0.85
        text(s, 0.6, y + 0.07, 2.2, 0.4, lab, size=15, bold=True, name=f"ctx {k}")
        chips(s, 2.85, y, [((t if t != "■" else "■"), {"fill": CORAL, "color": WHITE, "bold": True}) if t == "■" else
                           ((t, {"fill": INK, "color": WHITE}) if v else ("[M]", {"fill": WHITE, "color": "9AA5AE", "line": GRID}))
                           for t, v in zip(toks, vis_)], size=14, h=0.44, gap=0.07, limit=10.4)
        if who:
            text(s, 10.5, y + 0.08, 2.3, 0.4, who, size=14, bold=True, color=CORAL, name=f"ctx {k} who")
    text(s, 0.6, 6.6, 12.1, 0.35, "한 토큰 위치만 다른 쌍: 보류 집합 LLaDA 36,060쌍, Dream 35,710쌍 (길이가 같은 쌍의 약 69%)", size=13, color=MUTED, name="scope")

    # ------------------------------------------------------------ 19 context chart
    s = d.slide("결론 3 · 왜 PLL인가", "바뀐 토큰은 문장 전체를 볼 때 가장 잘 판단된다",
                source="results/analysis_critical_{llada,dream}_test/B1_context.csv (8토큰 이하, 한 토큰만 다른 쌍)",
                notes=("모델이 바뀐 토큰에서 맞는 쪽을 고르는 비율입니다. 문장 전체를 보면 87~91%, 왼쪽만 보면 73%, 오른쪽만 보면 63~68%, "
                       "아무것도 안 보면 51%로 우연 수준입니다. PLL은 첫 번째 값을, 왼쪽부터는 두 번째 값을 씁니다. "
                       "왼쪽만 보고 맞혔는데 전체를 보면 틀리는 경우는 2~3%뿐이고, 그 반대는 17~20%입니다. 오른쪽 문맥은 거의 항상 도움이 됩니다."))
    cl = ["문장 전체\n(PLL)", "왼쪽만\n(왼쪽부터)", "오른쪽만", "아무것도 안 보임"]
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.6, 8.3, 5.3, cl, [(MNAME[m], list(ctx[m].iloc[:, 0])) for m in MNAME],
          [MODEL[m] for m in MNAME], vmin=0, vmax=100, gap=70, overlap=-8, name="context chart")
    text(s, 0.6, 1.5, 8, 0.3, "바뀐 토큰에서 맞는 쪽을 고른 비율 (%) · 50% = 우연", size=12, color=MUTED, name="chart caption")
    text(s, 9.1, 1.8, 3.6, 4.9, [
        [("보이는 문맥이 많을수록 정확", {"bold": True, "color": CORAL})],
        f"전체 {r1(ctx_full['llada'])} / {r1(ctx_full['dream'])}% → 아무것도 안 보면 {r1(ctx['llada'].iloc[3, 0])} / {r1(ctx['dream'].iloc[3, 0])}%",
        [("오른쪽 문맥은 거의 항상 도움", {"bold": True})],
        "왼쪽만 맞고 전체로 틀림 1.9 / 3.0% vs 그 반대 19.8 / 16.7%",
        [("예외: 조응사 일치", {"bold": True})],
        "himself/herself는 왼쪽만으로 99%. 선행사가 왼쪽에 있기 때문",
    ], size=14, after=5, name="ctx notes")
    text(s, 9.1, 6.45, 3.6, 0.3, "(LLaDA / Dream 순)", size=12, color=MUTED, name="order note")

    # ------------------------------------------------------------ 20 visible curve
    s = d.slide("결론 3 · 왜 PLL인가", "PLL은 곡선의 끝, ELBO는 곡선 전체의 평균이다",
                source="results/analysis_critical_{llada,dream}_test/B3_by_visible.csv (8토큰 문장)",
                notes=("8토큰 문장에서 바뀐 토큰 말고 몇 개가 보이는지에 따라 정답률이 어떻게 변하는지입니다. 보이는 토큰이 늘수록 단조롭게 오릅니다. "
                       "PLL은 곡선의 맨 끝, 즉 전부 보이는 상태만 씁니다. ELBO는 가리는 개수를 고르게 섞기 때문에 이 곡선 전체를 평균한 셈입니다. "
                       "그래서 ELBO의 바뀐 토큰 항 정답률은 81.7 / 77.7%로 PLL보다 낮습니다."))
    v8 = {m: vis[m].loc[8].tolist() for m in MNAME}
    chart(s, XL_CHART_TYPE.LINE_MARKERS, 0.45, 1.6, 8.3, 5.3, [str(i) for i in range(8)],
          [(MNAME[m], v8[m]) for m in MNAME], [MODEL[m] for m in MNAME], vmin=40, vmax=100, labels=False, name="visible curve")
    ch = s.shapes[-1].chart
    for si, m in enumerate(MNAME):
        ser_ = ch.plots[0].series[si]
        for pi in (0, 7):
            dl = ser_.points[pi].data_label
            dl.has_text_frame = True
            dl.text_frame.text = f"{v8[m][pi]:.1f}"
            dl.position = XL_LABEL_POSITION.ABOVE if si == 0 else XL_LABEL_POSITION.BELOW
            dl.font.size = Pt(12)
            dl.font.bold = True
            dl.font.color.rgb = rgb(MODEL[m] if m == "llada" else "B7791F")
    ch.category_axis.has_title = True
    ch.category_axis.axis_title.text_frame.text = "바뀐 토큰 말고 보이는 토큰 수 (8토큰 문장, 최대 7)"
    style_run(ch.category_axis.axis_title.text_frame.paragraphs[0].runs[0], 12, False, MUTED)
    text(s, 0.6, 1.5, 8, 0.3, "바뀐 토큰에서 맞는 쪽을 고른 비율 (%)", size=12, color=MUTED, name="chart caption")
    box(s, 9.1, 1.8, 3.6, 1.95)
    text(s, 9.35, 1.95, 3.15, 0.4, "PLL = 곡선의 끝", size=17, bold=True, color=CORAL, name="pll head")
    text(s, 9.35, 2.45, 3.15, 1.2, "전부 보이는 상태만 쓴다 → 바뀐 토큰 항 90.6 / 87.2%", size=14, name="pll body")
    box(s, 9.1, 4.0, 3.6, 1.95)
    text(s, 9.35, 4.15, 3.15, 0.4, "ELBO = 곡선 전체 평균", size=17, bold=True, color=SCORE["elbo_mc512"], name="elbo head")
    text(s, 9.35, 4.65, 3.15, 1.2, "많이 가려진 상태도 섞는다 → 바뀐 토큰 항 81.7 / 77.7%", size=14, name="elbo body")
    text(s, 9.1, 6.2, 3.6, 0.5, "(LLaDA / Dream, 짧은 쌍)", size=12, color=MUTED, name="order note")

    # ------------------------------------------------------------ 21 decomposition
    s = d.slide("결론 3 · 왜 PLL인가", "PLL의 판정은 사실상 바뀐 토큰 하나가 정한다",
                source="1205_종합정리.md §4.2 (scripts/analyze_critical.py, 직접 채점, 모든 길이)",
                notes=("각 점수의 점수 차를 바뀐 토큰 항, 그 앞 토큰들의 항, 뒤 토큰들의 항으로 나눴습니다. "
                       "PLL의 판정은 87~93%의 쌍에서 바뀐 토큰 항의 부호와 같습니다. 즉 바뀐 토큰을 문장 전체로 판단한 결과가 판정을 거의 정합니다. "
                       "왼쪽부터는 바뀐 토큰을 왼쪽만 보고 판단하니 70% 안팎밖에 못 맞히고, 뒤 토큰들이 이상함을 알아채서 일부 만회합니다. "
                       "앞 토큰들의 항은 두 문장 입력이 같아서 0입니다."))
    rows = [["", "LLaDA 짧은", "LLaDA 긴", "Dream 짧은", "Dream 긴"],
            ["PLL: 바뀐 토큰 항만으로 맞힌 비율", "90.6", "80.7", "87.2", "81.2"],
            ["PLL 판정 = 바뀐 토큰 항의 부호", "93.2", "87.1", "91.0", "87.2"],
            ["왼쪽부터: 바뀐 토큰 항만으로", "72.7", "68.6", "73.5", "70.1"],
            ["왼쪽부터: 뒤 토큰 항만으로", "70.4", "66.5", "69.7", "66.2"],
            ["왼쪽부터: 전체 점수", "87.6", "79.9", "84.3", "79.2"],
            ["둘이 갈린 쌍에서 PLL이 맞는 비율", "76.5", "65.4", "75.8", "63.5"]]
    fills = [[None] * 5] + [[CORAL_L] * 5 if i in (1, 2) else [None] * 5 for i in range(1, 7)]
    table(s, 0.6, 1.75, [4.4, 1.35, 1.35, 1.35, 1.35], rows, row_h=0.58, size=15, fills=fills, name="decomposition")
    text(s, 0.6, 5.95, 9.8, 0.4, "단위: % (한 토큰만 다른 쌍)", size=12, color=MUTED, name="unit")
    text(s, 10.75, 1.75, 2.0, 4.6, [
        [("PLL", {"bold": True, "color": CORAL})], "바뀐 토큰을 전체 문맥으로 판단 → 정확",
        [("왼쪽부터", {"bold": True, "color": SCORE["duel_l2r"]})], "왼쪽만 보고 판단, 뒤 토큰이 일부 만회",
    ], size=14, after=6, name="decomp notes")

    # ------------------------------------------------------------ 22 orders
    s = d.slide("부수 발견 · 채우는 순서", "채우는 순서만 바꿔도 판정이 뒤집힌다",
                source="results/analysis_orders_{llada,dream}_test/ (무작위 순서 32개, 보류 6,700쌍), 1205_종합정리.md §5.1 (전수 계산)",
                notes=("Diffusion 모델의 정확한 확률은 채우는 순서에 따라 다릅니다. 8토큰 이하 문장은 가능한 순서 n!개를 전부 계산했는데, "
                       "모든 순서가 같은 판정을 내리는 쌍은 LLaDA 23%, Dream 11%뿐이었습니다. "
                       "긴 문장은 문장마다 무작위 순서 32개로 쟀습니다. 긴 쌍의 3분의 1은 순서의 25~75%에서만 이깁니다. 즉 순서에 따라 정답도 오답도 됩니다."))
    hb = ["0%", "0–25%", "25–50%", "50–75%", "75–100%", "100%"]
    chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.45, 1.6, 8.3, 5.3, hb,
          [("짧은 쌍", list(hist["short"])), ("긴 쌍", list(hist["long"]))], ["7FA8B5", MODEL["llada"]],
          vmin=0, vmax=60, gap=60, overlap=-8, name="orders histogram")
    text(s, 0.6, 1.5, 8, 0.3, "쌍의 비율 (%) · 가로축 = 32개 순서 중 맞는 문장이 이긴 순서의 비율 (LLaDA)", size=12, color=MUTED, name="chart caption")
    o = orders
    stat(s, 9.1, 1.75, 3.6, "23% / 11%", "8토큰 이하에서 가능한 모든 순서가 같은 판정인 쌍 (LLaDA / Dream, 전수 계산)", big_size=32)
    stat(s, 9.1, 3.85, 3.6, f"{o['llada'].loc['long', 'orders split 25-75% %']:.0f}% / {o['dream'].loc['long', 'orders split 25-75% %']:.0f}%",
         "긴 쌍 중 순서의 25–75%에서만 이기는 쌍 (순서에 따라 정답도 오답도 됨)", big_size=32)
    text(s, 9.1, 5.95, 3.6, 0.8, "ELBO(순서의 평균)는 순서 과반과 94–97% 같은 판정", size=13, color=MUTED, name="elbo majority")

    # ------------------------------------------------------------ 23 length/position
    s = d.slide("부수 발견 · 길이와 위치", "겉보기 길이·위치 효과는 대부분 문법 현상 구성 탓이다",
                source="1205_종합정리.md §5.3, §5.5 (results/analysis_position_*_test, analysis_plan1201_*_test)",
                notes=("BLiMP에서는 긴 문장이나 바뀐 토큰이 앞쪽인 문장이 특정 paradigm에 몰려 있습니다. "
                       "그래서 '긴 문장일수록 많이 뒤집힌다'처럼 보이는 효과가 실제로는 문법 현상의 차이일 수 있습니다. "
                       "같은 paradigm 안에서만 비교하면 LLaDA에서 길이 효과가 7.3점에서 2.6점으로 줄고, Dream은 0과 구분되지 않습니다. "
                       "또 문장 앞뒤에 붙이는 토큰만 바꿔도 판정이 1~16% 바뀝니다(개발용). 그래서 본 실험은 앞뒤 토큰을 하나로 고정했습니다."))
    rows = [["PLL ↔ 왼쪽부터 뒤집힘", "겉보기", "현상 구성을 맞춘 뒤 [95% 구간]"],
            ["긴 쌍 − 짧은 쌍, LLaDA", "+7.3%p", "+2.6 [+1.4, +3.8]"],
            ["긴 쌍 − 짧은 쌍, Dream", "+5.6%p", "+0.6 [−0.6, +1.9]"],
            ["처음→끝 위치, LLaDA 짧은 쌍", "−14.8%p", "+2.3 [−9.6, +12.3]"],
            ["처음→끝 위치, Dream 짧은 쌍", "−9.0%p", "+7.0 [−12.4, +26.2]"],
            ["처음→끝 위치, LLaDA 긴 쌍", "−7.8%p", "−9.3 [−18.8, −1.2]"],
            ["처음→끝 위치, Dream 긴 쌍", "−6.9%p", "−10.5 [−19.6, −1.5]"]]
    table(s, 0.6, 1.75, [4.0, 1.5, 3.2], rows, row_h=0.55, size=15, name="length position")
    box(s, 9.65, 1.75, 3.05, 4.95)
    text(s, 9.9, 1.95, 2.6, 0.45, "또 하나의 자유 선택", size=17, bold=True, color=CORAL, name="h8 head")
    text(s, 9.9, 2.5, 2.6, 0.5, "문장 앞뒤에 붙이는 토큰", size=15, bold=True, name="h8 sub")
    chips(s, 9.9, 3.1, [("<eos>", {"fill": INK, "color": WHITE}), ("문장", {"fill": WHITE, "color": TEXT, "line": GRID}), ("<eos>", {"fill": INK, "color": WHITE})], size=13, h=0.42, gap=0.08)
    text(s, 9.9, 3.75, 2.6, 2.8, ["이것만 바꿔도 판정이 1–16% 바뀐다 (개발용)", "점수 순위는 18가지 설정 모두에서 같았다",
                                   "본 실험은 앞뒤 <|endoftext|>로 고정"], size=13, bullets=True, after=6, name="h8 body")
    text(s, 0.6, 5.85, 8.8, 0.9, "BLiMP에서는 길이와 위치가 문법 현상과 얽혀 있다. 원 데이터 그대로 나누면 길이 효과를 LLaDA에서 약 3배 과대평가한다.",
         size=14, color=TEXT, name="takeaway")

    # ------------------------------------------------------------ 24 examples + hard pairs (new)
    s = d.slide("새 분석 · 예시와 어려운 쌍", "PLL은 맞고 왼쪽부터는 틀린 예, 그리고 누구도 못 푸는 쌍",
                source="results/analysis_slides/S4_examples.csv, S2_all_wrong_by_phenomenon.csv",
                notes=("왼쪽은 두 모델 모두에서 PLL은 맞고 왼쪽부터는 틀린 쌍의 예입니다. 이런 쌍이 3.5%이고, 반대 경우는 1.2%입니다. "
                       "문장 아래 숫자는 LLaDA의 점수 차(nat)로, 양수면 맞는 문장을 고른 것입니다. "
                       "오른쪽은 모델 2개 × 점수 4개, 8가지 조합 모두 틀리는 쌍의 비율입니다. 전체의 3.7%이고, 양화사와 채움어–빈자리 의존에서 8%가 넘습니다."))
    pick = [p for p in (17654, 31633, 46084) if p in ex.index]
    y = 1.8
    for p in pick:
        r = ex.loc[p]
        box(s, 0.6, y, 6.9, 1.5)
        text(s, 0.85, y + 0.12, 6.4, 0.3, PHEN.get(r.phenomenon, r.phenomenon), size=12, bold=True, color=MUTED, name=f"ex {p} phen")
        text(s, 0.85, y + 0.42, 6.4, 0.38, [[("✓ ", {"color": GOOD, "bold": True}), (r.sentence_good, {})]], size=14, name=f"ex {p} good")
        text(s, 0.85, y + 0.78, 6.4, 0.38, [[("✗ ", {"color": CORAL, "bold": True}), (r.sentence_bad, {})]], size=14, name=f"ex {p} bad")
        text(s, 0.85, y + 1.12, 6.4, 0.3, f"LLaDA 점수 차: PLL {r['pll margin (LLaDA)']:+.1f} nat (맞음) · 왼쪽부터 {r['l2r margin (LLaDA)']:+.1f} nat (틀림)".replace("-", "−"),
             size=12, color=CORAL, name=f"ex {p} margins")
        y += 1.65
    hard = allw.sort_values()
    chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 7.75, 1.6, 5.1, 5.3, [PHEN[p] for p in hard.index], [("8개 조합 모두 틀림", list(hard.values))],
          [INK], vmin=0, vmax=10, gap=40, legend=False, label_size=10, name="hard pairs")
    text(s, 7.9, 1.5, 4.9, 0.3, "8개 조합 모두 틀린 쌍 (%) · 전체 3.7%", size=12, color=MUTED, name="chart caption")

    # ------------------------------------------------------------ 25 limitations
    s = d.slide("한계", "이 결론이 닿지 않는 곳",
                source="1205_종합정리.md §6, paper_draft.md §7",
                notes=("한계를 솔직하게 말하면 다음과 같습니다. 모델 둘, 영어 시험지 하나입니다. 정확한 계산은 8토큰 이하에서만 했습니다. "
                       "권고는 C1 규칙을 어떻게 읽느냐에 달려 있고 Dream은 기준선입니다. 원인 분석은 상관 수준이며 모델 내부를 본 것은 아닙니다."))
    lim = [("범위", "모델 둘(LLaDA, Dream), 시험지 하나(BLiMP), 영어만"),
           ("정확한 계산", "정확한 ELBO와 모든 순서 계산은 8토큰 이하만. 긴 문장은 표본(ELBO 512개, 순서 32개)"),
           ("개발용만", "문장 앞뒤 토큰 비교, 정확한 ELBO의 정밀도 비교, 공식 코드 실행"),
           ("규칙 해석", "C1 '9개 이상'의 읽기에 권고가 달려 있다. Dream은 딱 9개"),
           ("원인 분석", "한 토큰만 다른 쌍(약 69%)에 한정. 상관 수준이고 모델 내부는 보지 않았다"),
           ("데이터 구조", "BLiMP는 길이·위치를 현상과 독립적으로 바꾸지 않는다. paradigm 통제 비교로만 추정")]
    for k, (h_, b_) in enumerate(lim):
        x, y = 0.6 + (k % 3) * 4.1, 1.8 + (k // 3) * 2.5
        box(s, x, y, 3.8, 2.2)
        text(s, x + 0.3, y + 0.25, 3.2, 0.45, h_, size=18, bold=True, color=INK, name=f"lim {k} head")
        text(s, x + 0.3, y + 0.8, 3.2, 1.3, b_, size=14, name=f"lim {k} body")

    # ------------------------------------------------------------ 26 takeaways (dark)
    s = d.slide("정리", "Diffusion 모델로 문법을 잴 때의 체크리스트", dark=True,
                notes=("마지막으로 실용적인 권고입니다. 길이가 같은 쌍에는 PLL을 쓰고, 점수 이름과 점수 차를 같이 보고하세요. "
                       "ELBO를 쓴다면 표본 수를 기본값보다 크게 잡아야 합니다. 문장 앞뒤 토큰은 정확도가 아닌 다른 근거로 고정하고 보고합니다. "
                       "길이나 위치 효과를 말하려면 문법 현상 구성을 통제해야 합니다."))
    items = [("1", "길이가 같은 쌍에는 PLL", "두 모델 모두 정확도·재현성 규칙 통과. 길이가 다른 쌍에는 쓰지 않는다"),
             ("2", "점수 이름과 점수 차를 같이 보고", "점수 선택은 모델 선택만큼 판정을 바꾼다. 1 nat 미만 판정은 동전 던지기"),
             ("3", "ELBO는 표본을 넉넉히", "K=128에서 긴 쌍 12%가 시드만으로 뒤집힌다. 512개로도 6%"),
             ("4", "문장 앞뒤 토큰을 고정하고 보고", "이것만 바꿔도 판정이 1–16% 바뀐다"),
             ("5", "길이·위치 효과는 현상을 통제해서", "원 데이터로 나누면 효과를 약 3배 과대평가한다")]
    for k, (n_, h_, b_) in enumerate(items):
        y = 1.75 + k * 1.0
        chip(s, 0.8, y + 0.05, n_, fill=CORAL, color=WHITE, size=16, bold=True, h=0.5)
        text(s, 1.6, y, 4.6, 0.6, h_, size=19, bold=True, color=WHITE, anchor=MSO_ANCHOR.MIDDLE, name=f"item {k} head")
        text(s, 6.3, y, 6.4, 0.6, b_, size=15, color="C9D2D9", anchor=MSO_ANCHOR.MIDDLE, name=f"item {k} body")

    # ------------------------------------------------------------ 27 appendix
    s = d.slide("부록", "검증과 파일 안내",
                source="1205_종합정리.md §7, §10; tests/",
                notes=("채점 코드가 맞는지는 세 가지로 확인했습니다. GPT-2와 RoBERTa로 논문 수치 세 개를 0.1점 이내로 재현했고, "
                       "정답을 아는 작은 모델로 단위 테스트 14개를 돌렸고, 직접 채점과 조건부 표의 판정이 0.00~0.03%만 다릅니다. "
                       "자세한 수치는 1205_종합정리.md, 영어 초안은 paper_draft.md, 모든 결정 기록은 decision_log.md에 있습니다."))
    for k, (big, lab) in enumerate([("±0.1점", "GPT-2·RoBERTa로 논문 BLiMP 수치 3개 재현"), ("14개", "정답을 아는 작은 모델로 단위 테스트"),
                                    ("0.00–0.03%", "직접 채점 vs 조건부 표의 판정 차이 (보류 집합)")]):
        box(s, 0.6 + k * 4.1, 1.75, 3.8, 1.8)
        text(s, 0.9 + k * 4.1, 1.9, 3.3, 0.7, big, size=30, bold=True, color=INK, name=f"val {k}")
        text(s, 0.9 + k * 4.1, 2.65, 3.3, 0.8, lab, size=14, color=MUTED, name=f"val {k} label")
    rows = [["파일", "내용"],
            ["1205_종합정리.md", "결론과 근거 (한국어, 최신)"],
            ["STUDY_GUIDE.md", "다시 공부하기 위한 쉬운 설명 + 예상 질문"],
            ["paper_draft.md", "영어 논문 초안"],
            ["decision_log.md", "날짜별 결정과 발견의 전체 기록"],
            ["scripts/analyze_slides.py", "이 발표의 새 분석 (점수 vs 모델, 점수 차, 예시)"],
            ["slides/make_deck.py", "이 발표 파일을 만드는 스크립트"]]
    table(s, 0.6, 3.9, [4.2, 7.9], rows, row_h=0.42, size=14, name="files")
    return d


def main():
    d = build()
    for slide in d.prs.slides:
        add_ea(slide._element)
        for shp in slide.shapes:
            if shp.has_chart:
                add_ea(shp.chart._chartSpace)
    d.prs.save(OUT)
    print(f"wrote {OUT} ({d.n} slides)")
    for w in FIT_WARNINGS:
        print("FIT?", w)


if __name__ == "__main__":
    main()
