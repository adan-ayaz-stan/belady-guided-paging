"""Reproducible Word (.docx) report builder for CS 325 / CS 325L OS Project (SPEC-005 & SPEC-008).

Preserves Page 1 (university cover page) from docs/report/template_cover.docx byte-for-byte
and writes a clear, student-friendly, scientifically rigorous report starting on Page 2 into:
    output/OS_Project_241407_241447_241479.docx

Addresses every item in docs/critique/1.md (SPEC-007 & SPEC-008) using verified JSON artifacts
and all 6 embedded 300 DPI PNG figures (fig0..fig5).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEMPLATE = REPO_ROOT / "docs" / "report" / "template_cover.docx"
DEFAULT_OUTPUT = REPO_ROOT / "output" / "OS_Project_241407_241447_241479.docx"
RAW_RESULTS_DIR = REPO_ROOT / "results" / "raw"
MODEL_DIR = REPO_ROOT / "data" / "models"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

NAVY_HEX = "1B365D"
ZEBRA_HEX = "F7FAFC"
BORDER_HEX = "CBD5E0"
CODE_BG_HEX = "F4F7FA"

NAVY_RGB = RGBColor(0x1B, 0x36, 0x5D)
SLATE_RGB = RGBColor(0x2C, 0x52, 0x82)
TEXT_RGB = RGBColor(0x1A, 0x20, 0x2C)
MUTED_RGB = RGBColor(0x55, 0x5E, 0x6B)

BODY_FONT = "Calibri"
MONO_FONT = "Consolas"


def _set_cell_shading(cell, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def _set_cell_margins(cell, top: int = 65, bottom: int = 65, left: int = 90, right: int = 90) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = OxmlElement("w:tcMar")
    for side, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tc_mar.append(node)
    tc_pr.append(tc_mar)


def _set_table_borders(table, color_hex: str = BORDER_HEX) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color_hex}"/>'
        f'<w:left w:val="none"/>'
        f'<w:right w:val="none"/>'
        f'<w:insideV w:val="none"/>'
        f"</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _strip_placeholder_after_cover(doc: Document) -> None:
    """Remove only placeholder paragraphs after Page 1's page break, preserving cover untouched."""
    body = doc.element.body
    children = list(body)
    page_break_idx: Optional[int] = None

    for idx, child in enumerate(children):
        if child.tag.endswith("}p") and child.findall(f".//{qn('w:br')}"):
            page_break_idx = idx
            break

    if page_break_idx is None:
        raise RuntimeError(
            "Cover template does not contain a page break after Page 1; refusing to overwrite."
        )

    for child in children[page_break_idx + 1 :]:
        if child.tag.endswith("}sectPr"):
            continue
        body.remove(child)


def _add_h1(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    p_pr = p._p.get_or_add_pPr()
    p_bdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}>'
        f'<w:bottom w:val="single" w:sz="6" w:space="2" w:color="{NAVY_HEX}"/>'
        f"</w:pBdr>"
    )
    p_pr.append(p_bdr)
    run = p.add_run(title)
    run.font.name = BODY_FONT
    run.font.size = Pt(12.5)
    run.font.bold = True
    run.font.color.rgb = NAVY_RGB


def _add_h2(doc: Document, title: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(title)
    run.font.name = BODY_FONT
    run.font.size = Pt(10.8)
    run.font.bold = True
    run.font.color.rgb = SLATE_RGB


def _add_body(
    doc: Document,
    text: str,
    *,
    space_after: float = 4.5,
    italic: bool = False,
    muted: bool = False,
) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.14
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    run.font.name = BODY_FONT
    run.font.size = Pt(10.0)
    run.font.italic = italic
    run.font.color.rgb = MUTED_RGB if muted else TEXT_RGB


def _add_bullet(doc: Document, lead: str, rest: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.26)
    p.paragraph_format.first_line_indent = Inches(-0.15)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.line_spacing = 1.13
    rb = p.add_run("•  ")
    rb.font.name = BODY_FONT
    rb.font.size = Pt(9.8)
    rb.font.bold = True
    rb.font.color.rgb = NAVY_RGB
    r1 = p.add_run(lead)
    r1.font.name = BODY_FONT
    r1.font.size = Pt(9.8)
    r1.font.bold = True
    r1.font.color.rgb = TEXT_RGB
    r2 = p.add_run(rest)
    r2.font.name = BODY_FONT
    r2.font.size = Pt(9.8)
    r2.font.color.rgb = TEXT_RGB


def _add_pseudocode_box(doc: Document, title: str, lines: Sequence[str]) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    cell = tbl.cell(0, 0)
    cell.width = Inches(6.5)
    _set_cell_shading(cell, CODE_BG_HEX)
    _set_cell_margins(cell, top=80, bottom=80, left=130, right=110)

    tc_pr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:left w:val="single" w:sz="20" w:space="0" w:color="{NAVY_HEX}"/>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="{BORDER_HEX}"/>'
        f"</w:tcBorders>"
    )
    tc_pr.append(borders)

    p_hdr = cell.paragraphs[0]
    p_hdr.paragraph_format.space_before = Pt(0)
    p_hdr.paragraph_format.space_after = Pt(3)
    rh = p_hdr.add_run(title)
    rh.font.name = BODY_FONT
    rh.font.size = Pt(9.2)
    rh.font.bold = True
    rh.font.color.rgb = NAVY_RGB

    for idx, line in enumerate(lines):
        p = cell.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0 if idx + 1 < len(lines) else 1)
        p.paragraph_format.line_spacing = 1.08
        r = p.add_run(line)
        r.font.name = MONO_FONT
        r.font.size = Pt(8.3)
        r.font.color.rgb = TEXT_RGB

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(3)


def _add_table(
    doc: Document,
    caption: str,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths_in: Sequence[float],
    font_pt: float = 8.6,
) -> None:
    cap = doc.add_paragraph()
    cap.paragraph_format.space_before = Pt(5)
    cap.paragraph_format.space_after = Pt(2)
    cap.paragraph_format.keep_with_next = True
    rc = cap.add_run(caption)
    rc.font.name = BODY_FONT
    rc.font.size = Pt(9.2)
    rc.font.bold = True
    rc.font.color.rgb = NAVY_RGB

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False
    _set_table_borders(tbl)

    hdr_row = tbl.rows[0]
    hdr_row._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for c_idx, text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = Inches(col_widths_in[c_idx])
        _set_cell_shading(cell, NAVY_HEX)
        _set_cell_margins(cell, top=60, bottom=60, left=75, right=75)
        p = cell.paragraphs[0]
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        r = p.add_run(text)
        r.font.name = BODY_FONT
        r.font.size = Pt(font_pt)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    for r_idx, row_vals in enumerate(rows):
        row = tbl.rows[1 + r_idx]
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        fill = ZEBRA_HEX if (r_idx % 2 == 1) else "FFFFFF"
        for c_idx, val in enumerate(row_vals):
            cell = row.cells[c_idx]
            cell.width = Inches(col_widths_in[c_idx])
            if fill != "FFFFFF":
                _set_cell_shading(cell, fill)
            _set_cell_margins(cell, top=50, bottom=50, left=75, right=75)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.06
            r = p.add_run(val)
            r.font.name = BODY_FONT
            r.font.size = Pt(font_pt)
            r.font.bold = (c_idx == 0)
            r.font.color.rgb = TEXT_RGB

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(3)


def _add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.2) -> None:
    if not img_path.is_file():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(6)
    rc = p_cap.add_run(caption)
    rc.font.name = BODY_FONT
    rc.font.size = Pt(8.7)
    rc.font.italic = True
    rc.font.color.rgb = MUTED_RGB


def _load_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_report(
    template_path: Path = DEFAULT_TEMPLATE,
    output_path: Path = DEFAULT_OUTPUT,
) -> Path:
    """Build the final Word report preserving Page 1 cover template byte-for-byte."""
    if not template_path.is_file():
        raise FileNotFoundError(f"Cover template not found: {template_path}")

    doc = Document(str(template_path))
    _strip_placeholder_after_cover(doc)

    # Load verified artifacts
    cls_rep = _load_json_if_exists(MODEL_DIR / "classification_report.json")
    exp1 = _load_json_if_exists(RAW_RESULTS_DIR / "exp1_summary.json")
    exp2 = _load_json_if_exists(RAW_RESULTS_DIR / "exp2_multiproc_ipc.json")
    exp3 = _load_json_if_exists(RAW_RESULTS_DIR / "exp3_cross_pc_ablation.json")
    exp3_ab = _load_json_if_exists(RAW_RESULTS_DIR / "exp3_feature_ablation.json")
    exp5 = _load_json_if_exists(RAW_RESULTS_DIR / "exp5_real_capture.json")
    latency = _load_json_if_exists(RAW_RESULTS_DIR / "latency_bench.json")
    breakdown = _load_json_if_exists(RAW_RESULTS_DIR / "latency_breakdown.json")
    env_meta = _load_json_if_exists(RAW_RESULTS_DIR / "environment_meta.json")

    # Report banner at the top of Page 2
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(2)
    r_title = p_title.add_run("Belady-Guided Page Replacement Simulator with a Lightweight C Predictor")
    r_title.font.name = BODY_FONT
    r_title.font.size = Pt(14.0)
    r_title.font.bold = True
    r_title.font.color.rgb = NAVY_RGB

    p_meta = doc.add_paragraph()
    p_meta.paragraph_format.space_before = Pt(0)
    p_meta.paragraph_format.space_after = Pt(6)
    r_meta = p_meta.add_run(
        "CS 325 / CS 325L Operating Systems (BS Artificial Intelligence, Fall 2026)  |  Instructor: Sadia Quddus"
    )
    r_meta.font.name = BODY_FONT
    r_meta.font.size = Pt(9.2)
    r_meta.font.italic = True
    r_meta.font.color.rgb = MUTED_RGB

    # ------------------------------------------------------------------
    # ABSTRACT
    # ------------------------------------------------------------------
    _add_h1(doc, "Abstract")
    _add_body(
        doc,
        "Standard operating-system page replacement algorithms such as FIFO, CLOCK, and LRU decide "
        "which page to evict using only past access history, which causes avoidable page faults during "
        "large sequential scans and repeating loops. In this project, we built a user-space C/C++17 "
        "virtual-memory and page-replacement simulator on Ubuntu Linux—not a Linux kernel modification—"
        "to test whether a small offline-trained classifier can narrow the gap between LRU and Belady's "
        "Optimal algorithm (MIN) [1]. Inspired by Hawkeye [2] and RRIP [3], we run Belady's MIN offline "
        "in Python to generate hindsight labels for individual memory-access events, train a fixed-point "
        "logistic regression model and a shallow decision tree fallback in scikit-learn [6], and export "
        "their integer weights and if-else rules directly into C headers so runtime simulation uses zero "
        "Python. Across five unseen test seeds at 256 frames, our AI-Linear policy closes 80.7% of the "
        "LRU-to-Oracle gap on a scan-polluted workload, 79.3% on a multi-process mixed workload driven "
        "over POSIX shared memory, 30.9% on strided matrix loops, and 67.9% on a real compiled Linux "
        "probe trace, while matching LRU within 0.1% on a uniform-random control workload. Pure C "
        "prediction takes 3.1 ns (median), while a 4-stage timing breakdown shows that online feature "
        "tracking—not inference—accounts for the end-to-end throughput difference relative to LRU.",
    )

    # ------------------------------------------------------------------
    # 1. PROBLEM STATEMENT & OBJECTIVES
    # ------------------------------------------------------------------
    _add_h1(doc, "1. Problem Statement and Objectives")
    _add_body(
        doc,
        "In a demand-paged virtual memory system, programs access virtual pages that the operating "
        "system maps onto a smaller pool of physical RAM frames [4]. Whenever a referenced page is "
        "missing from RAM, a page fault occurs; if all physical frames are occupied, the replacement "
        "policy must choose a victim page to evict. Classical policies such as FIFO, CLOCK, and LRU "
        "rely solely on backward-looking history. During sequential array scans or cyclic loops larger "
        "than RAM, LRU loads one-time scan pages into memory and displaces frequently used working-set "
        "pages, causing cache pollution and unnecessary faults.",
    )
    _add_body(
        doc,
        "Belady's Optimal algorithm (MIN) [1] achieves the lowest possible page-fault count by always "
        "evicting the page whose next reference is farthest in the future, but it cannot run online "
        "because future accesses are unknown. Following the Hawkeye approach [2], we use Belady's MIN "
        "offline to label past traces and train a lightweight C predictor that guides page replacement "
        "online inside our user-space OS simulator.",
    )

    _add_h2(doc, "1.1 Project Objectives")
    _add_bullet(
        doc,
        "User-Space OS Simulator: ",
        "Build a C/C++17 demand-paging simulator on Ubuntu modeling page tables, frame tables, dirty writebacks, global vs. local frame allocation, and five replacement policies (FIFO, CLOCK, LRU, Belady's MIN, and AI-guided replacement).",
    )
    _add_bullet(
        doc,
        "POSIX IPC & Concurrency: ",
        "Demonstrate multi-process and multi-threaded trace production using POSIX shared memory (shm_open, mmap), pthreads, fork, mutexes, and condition variables [5].",
    )
    _add_bullet(
        doc,
        "Zero-Runtime C Predictor: ",
        "Train a compact fixed-point logistic regression model and a shallow decision tree fallback offline in Python, export them as plain C headers, and verify exact Python-to-C parity.",
    )
    _add_bullet(
        doc,
        "Honest Scientific Evaluation: ",
        "Evaluate across synthetic workloads, a real Linux probe capture, an unseen-PC generalization test, and a uniform-random control workload, reporting both gains and trade-offs honestly.",
    )

    # ------------------------------------------------------------------
    # 2. SYSTEM DESIGN & WORKLOADS
    # ------------------------------------------------------------------
    _add_h1(doc, "2. System Design and Workloads")

    _add_h2(doc, "2.1 User-Space Architecture Overview")
    _add_body(
        doc,
        "Our system is explicitly a user-space virtual-memory simulator designed to model OS paging "
        "behaviour—it does not modify the Linux kernel, intercept hardware MMU faults, or evict real "
        "physical kernel memory. As shown in Figure 1, the design enforces a clean separation between "
        "offline Python training (isolated in a local uv virtual environment) and the online C/C++17 "
        "simulator binaries, which link only standard C/C++ and POSIX libraries (zero Python runtime).",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig0_architecture.png",
        "Figure 1: End-to-end architecture separating offline Python training/export from the zero-runtime user-space C/C++17 simulator.",
        width_in=6.3,
    )

    _add_h2(doc, "2.2 Memory Trace Format and Reproducible Workload Suite")
    _add_body(
        doc,
        "To compare all replacement policies on identical memory streams, belady-tracegen writes "
        "memory accesses into a compact binary trace file (.btrace) with a 64-byte header and fixed "
        "32-byte records storing virtual address, instruction pointer (PC), sequence number, process "
        "ID, and operation type (read/write/fetch). Training seeds (1001–1002), validation seeds "
        "(2001 with shifted virtual base addresses), and five held-out test seeds (3001–3005) are kept "
        "strictly disjoint so no test sequence is ever seen during model training or tuning.",
    )

    _add_table(
        doc,
        "Table 1: Workload Suite Specifications and Access Distributions (4 KiB Pages)",
        ["Workload", "Accesses", "Exact Parameters & Distribution", "Purpose in Evaluation"],
        [
            [
                "1. Scan-Polluted (scan_polluted)",
                "500,000",
                "256 Zipfian hot pages (α = 1.15, 25% writes) + 1,024-page sequential bursts over 2,048 scan pages every 8,192 hot accesses (15% interleave).",
                "Models DB/cache hot working set disrupted by periodic sequential table scans.",
            ],
            [
                "2. Strided Matrix (strided_matrix)",
                "500,000",
                "96 Zipfian hot parameter pages (35% share) alternating every 25k steps between 1,024-page matrix sweeps (strides 1, 7, 16, 32) and a 384-page cyclic loop.",
                "Tests strided loops and classic LRU thrashing when cyclic loop > RAM.",
            ],
            [
                "3. Multi-Process Mixed (multiproc_mixed)",
                "500,000",
                "4 PIDs: PID 0 Hot DB (160 Zipf pages, 30%), PID 1 Bulk Scan (4,096 pages, 30%), PID 2 Strided Matrix (768+48 pages, 25%), PID 3 Phase-Shifter (2×96 pages, 15%).",
                "Models concurrent multi-process RAM contention via POSIX SHM & pthreads/fork.",
            ],
            [
                "4. Uniform Random (uniform_random)",
                "250,000",
                "1,024 virtual pages sampled uniformly at random across 4 uncorrelated PCs (25% writes).",
                "Honest control trace with little exploitable locality.",
            ],
            [
                "5. Real Linux Capture (real_linux_capture)",
                "196,928",
                "Compiled C probe (belady-real-probe) mixing skewed lookups over 128 calloc() heap pages with 512-page scans over 1,024 pages (1,152 unique pages).",
                "Validates pipeline on real compiled x86_64 virtual heap and .text addresses.",
            ],
        ],
        [1.35, 0.65, 2.75, 1.75],
        font_pt=8.4,
    )

    # ------------------------------------------------------------------
    # 3. OS CORE IMPLEMENTATION
    # ------------------------------------------------------------------
    _add_h1(doc, "3. OS Core Implementation (User-Space C/C++17 Simulator)")

    _add_h2(doc, "3.1 Demand Paging, Fault Classification (3Cs), and Replacement Policies")
    _add_body(
        doc,
        "Our user-space simulator (belady-sim) models demand paging with a per-process page table "
        "keyed by (pid, vpn) and a contiguous physical frame table [4]. On each access, a resident "
        "page produces a page hit (setting its reference bit, and its dirty bit on writes); an absent "
        "page triggers a page fault. Under the standard 3Cs fault classification (compulsory, capacity, "
        "and conflict), first-ever page references are compulsory faults and later misses are capacity "
        "faults. Because demand-paged RAM is fully associative—any virtual page can reside in any "
        "physical frame—conflict faults are zero by definition in our simulator. When RAM is full, "
        "the policy selects a victim frame and records a dirty writeback if the evicted page was modified.",
    )
    _add_body(
        doc,
        "To compare memory-isolation strategies, belady-sim supports both global allocation (one "
        "shared pool of all F frames) and local-equal allocation (splitting F evenly across active "
        "processes). We implemented five replacement policies: FIFO (O(1) circular queue), LRU (O(1) "
        "flat-array doubly-linked list), CLOCK (O(1) amortized circular hand clearing reference bits), "
        "Belady's MIN (O(N) offline next-use pass + O(log F) indexed max-heap updating keys on hits), "
        "and our AI-Guided RRIP-Inspired Priority Policy (8-Level Aging). While Hawkeye [2] and "
        "conventional RRIP [3] were originally designed for set-associative CPU last-level caches with "
        "small 2- or 3-bit re-reference values per cache set, we adapt the idea to fully-associative "
        "virtual memory paging using 8 doubly-linked priority buckets (levels 0 to 7), as detailed in "
        "Algorithm 1. We verified all baseline policies on textbook sequences, including Belady's "
        "Anomaly on FIFO (9 faults at F=3 vs. 10 faults at F=4), LRU stack inclusion, and oracle optimality.",
    )

    _add_pseudocode_box(
        doc,
        "Algorithm 1: AI-Guided RRIP-Inspired Priority Policy (8-Level Aging, O(1) Amortized)",
        [
            "State: 8 doubly-linked LRU-ordered buckets B[0..7]; friendly_inserts = 0; K_age = max(1, F / 8)",
            "On Page Hit(frame f, access r, step t):",
            "    feat <- ExtractAndUpdateCausalFeatures(r, t, is_hit=true)",
            "    pred <- C_Predictor(feat)                // 1 = CACHE_FRIENDLY, 0 = CACHE_AVERSE",
            "    Unlink f from its current bucket",
            "    If pred == 1: PushFront(f, B[0])         // Protect hot page at highest priority (0)",
            "    Else:         PushFront(f, B[7])         // Keep streaming page in eviction tier (7)",
            "On SelectVictim():",
            "    Find highest non-empty bucket b_max in 7..0",
            "    If b_max < 7: shift all buckets upward by delta = (7 - b_max)",
            "    Return and unlink LRU tail frame from B[7]",
            "On Page Insert(frame f, access r, step t):",
            "    feat <- ExtractAndUpdateCausalFeatures(r, t, is_hit=false)",
            "    pred <- C_Predictor(feat)",
            "    If pred == 0: PushFront(f, B[7])         // Immediate eviction tier -> blocks scan pollution",
            "    Else:",
            "        friendly_inserts++",
            "        If friendly_inserts >= K_age:        // Gentle aging prevents stale phase pinning",
            "            friendly_inserts <- 0; age buckets B[5]->B[6], ..., B[0]->B[1]",
            "        PushFront(f, B[0])",
        ],
    )

    _add_h2(doc, "3.2 Concurrent Trace Production and Recorded Replay (POSIX SHM & pthreads)")
    _add_body(
        doc,
        "To model concurrent multi-process workloads using real Linux IPC primitives [5], "
        "belady-concurrent allocates a bounded 4,096-slot ring buffer in POSIX shared memory "
        "(shm_open, ftruncate, mmap, and immediate shm_unlink after mapping so /dev/shm never leaks "
        "even on SIGTERM). Four producer workers—running either as POSIX threads (pthread_create) or "
        "separate forked OS processes (fork/waitpid)—push batches of memory accesses concurrently into "
        "the ring buffer, synchronized by a process-shared pthread_mutex_t and two condition variables "
        "(not_full and not_empty). Note an important distinction: the four producers generate and stream "
        "accesses concurrently, while a single synchronized simulator consumer processes the incoming "
        "stream sequentially. Recording the exact realized interleaving into a .btrace file guarantees "
        "that FIFO, CLOCK, LRU, AI-Guided, and Belady's MIN are evaluated on the exact same concurrent "
        "access sequence.",
    )

    # ------------------------------------------------------------------
    # 4. AI COMPONENT & C PREDICTOR
    # ------------------------------------------------------------------
    _add_h1(doc, "4. Lightweight AI Component and C Predictor")

    _add_h2(doc, "4.1 Exact Belady Hindsight Labeling, Time Horizon, and Anti-Leakage")
    _add_body(
        doc,
        "One training sample corresponds to a single page-access event at logical step t in a trace "
        "(not a static label on a page forever, since the same page can be hot in one phase and cold "
        "in another). Because optimal eviction depends on RAM size F, we label each training trace "
        "separately at three capacities (F in {128, 256, 512}) using Algorithm 2, normalize recency by "
        "F so one compiled model generalizes across capacities, and concatenate capped slices (80,000 "
        "samples per trace-capacity slice, totaling 1.44 million training and 720,000 validation "
        "samples). Strict anti-leakage rules are enforced: (1) all input features depend strictly on "
        "past steps <= t (zero future information), (2) diagnostic region_hint bytes are never read, "
        "(3) the final min(4F, 0.10N) accesses are excluded to avoid end-of-trace censoring, and (4) "
        "training, validation, and test traces use completely disjoint seeds and shifted virtual bases.",
    )

    _add_pseudocode_box(
        doc,
        "Algorithm 2: Offline Belady's MIN Hindsight Label Generation (Capacity F)",
        [
            "Input: Trace T[0..N-1], frame capacity F",
            "1. Backward pass (t = N-1 down to 0): compute next_use[t] = next step where (pid, vpn) recurs (or INF)",
            "2. Forward pass (t = 0 to N-1): simulate exact Belady MIN at capacity F, recording oracle_hit[t] in {0, 1}",
            "3. For each access t in [0, N - min(4*F, floor(0.10*N))):",
            "       If next_use[t] < N AND oracle_hit[next_use[t]] == 1:",
            "           label[t] = 1   // CACHE_FRIENDLY: keeping page after step t yielded a Belady hit",
            "       Else:",
            "           label[t] = 0   // CACHE_AVERSE: evicted before next use or never referenced again",
        ],
    )

    _add_h2(doc, "4.2 Causal Online Features and Zero-Runtime C Export")
    _add_body(
        doc,
        "On each access, an O(1) C feature tracker (features.c) extracts four causal feature groups "
        "from bounded history (a 256-entry per-PC table and a 4F-entry LRU shadow page table): "
        "(1) hashed PC and 256 KiB virtual region buckets plus PC-stride cross hash, (2) address stride "
        "class and constant-stride streak length, (3) capacity-normalized recency bucket (gap * 4 / F), "
        "and (4) saturating page hit count and running PC hit-rate octile (plus read/write and current "
        "hit flags). In Python using scikit-learn [6], we train a class-balanced L2 logistic regression "
        "model over the 487 binary indicator buckets (AI-Linear) and quantize weights to Q16.16 signed "
        "32-bit integers exported to predictor_weights.h (1,956 bytes; 10 integer additions per call). "
        "As a fallback, we also train a class-balanced shallow decision tree (max_depth = 6, 61 leaves) "
        "using only the 7 general structural features (no PC/region hashes), exported as pure integer "
        "if-else rules in predictor_tree.h.",
    )

    _add_h2(doc, "4.3 Classifier Validation Quality (Confusion Matrix & Per-Class Metrics)")
    if cls_rep is not None:
        va_dist = cls_rep["class_distribution"]["val"]
        maj = cls_rep["majority_class_baseline"]
        m_lin = cls_rep["models"]["ai_linear_q16"]
        m_tr = cls_rep["models"]["ai_tree"]
        _add_body(
            doc,
            f"Because {va_dist['cache_friendly_pct']:.1f}% of validation accesses are cache-friendly and "
            f"{va_dist['cache_averse_pct']:.1f}% are cache-averse, overall accuracy alone can hide poor "
            f"eviction detection. Always predicting the majority class achieves "
            f"{maj['val_accuracy']*100:.2f}% accuracy but 0.000 recall on cache-averse pages. Table 2 "
            f"reports the full confusion matrices and per-class precision, recall, and F1 on all "
            f"{va_dist['total']:,} validation samples. Both models substantially outperform the majority "
            f"baseline—specifically achieving 0.850 (AI-Linear) and 0.868 (AI-Tree) F1 on the critical "
            f"cache-averse eviction class. Separately, testing 100,000 golden vectors confirmed 0 "
            f"mismatches between Python and C (confirming exact implementation parity, independent of "
            f"predictive accuracy).",
        )

        def _fmt_cm(cm: Dict[str, int]) -> str:
            return f"TN={cm['tn']:,}, FP={cm['fp']:,}\nFN={cm['fn']:,}, TP={cm['tp']:,}"

        _add_table(
            doc,
            "Table 2: Validation Classifier Quality (720,000 Unseen Shifted-Address Validation Samples)",
            ["Model", "Acc / Macro-F1", "Cache-Averse (0)\nP / R / F1", "Cache-Friendly (1)\nP / R / F1", "Confusion Matrix\n(0=Averse, 1=Friendly)"],
            [
                [
                    "Majority Baseline (Always Friendly)",
                    f"{maj['val_accuracy']*100:.2f}% / {maj['val_macro_f1']:.3f}",
                    "0.000 / 0.000 / 0.000",
                    f"{maj['val_accuracy']:.3f} / 1.000 / {maj['val_cache_friendly_f1']:.3f}",
                    f"TN=0, FP={va_dist['cache_averse_count']:,}\nFN=0, TP={va_dist['cache_friendly_count']:,}",
                ],
                [
                    "AI-Linear (Q16.16 Exported C)",
                    f"{m_lin['summary']['accuracy']*100:.2f}% / {m_lin['summary']['macro_f1']:.3f}",
                    f"{m_lin['per_class']['cache_averse']['precision']:.3f} / {m_lin['per_class']['cache_averse']['recall']:.3f} / {m_lin['per_class']['cache_averse']['f1']:.3f}",
                    f"{m_lin['per_class']['cache_friendly']['precision']:.3f} / {m_lin['per_class']['cache_friendly']['recall']:.3f} / {m_lin['per_class']['cache_friendly']['f1']:.3f}",
                    _fmt_cm(m_lin["confusion_matrix"]),
                ],
                [
                    "AI-Tree (Depth 6, C If-Else)",
                    f"{m_tr['summary']['accuracy']*100:.2f}% / {m_tr['summary']['macro_f1']:.3f}",
                    f"{m_tr['per_class']['cache_averse']['precision']:.3f} / {m_tr['per_class']['cache_averse']['recall']:.3f} / {m_tr['per_class']['cache_averse']['f1']:.3f}",
                    f"{m_tr['per_class']['cache_friendly']['precision']:.3f} / {m_tr['per_class']['cache_friendly']['recall']:.3f} / {m_tr['per_class']['cache_friendly']['f1']:.3f}",
                    _fmt_cm(m_tr["confusion_matrix"]),
                ],
            ],
            [1.45, 1.05, 1.25, 1.25, 1.50],
            font_pt=8.2,
        )

    # ------------------------------------------------------------------
    # 5. EXPERIMENTS & QUANTITATIVE RESULTS
    # ------------------------------------------------------------------
    _add_h1(doc, "5. Experiments and Quantitative Results")

    _add_h2(doc, "5.1 Synthetic Workload Capacity Sweep and Dirty Writebacks")
    _add_body(
        doc,
        "We evaluated all six policies across five unseen test seeds (3001–3005) and five physical "
        "frame capacities (F in {64, 128, 256, 384, 512}). Table 3 summarizes mean page faults and "
        "LRU-to-Oracle gap closed at F = 256 (full results for all five capacities are provided in "
        "Appendix A, Table A1), and Table 4 reports exact dirty page writebacks and percentage "
        "reductions relative to LRU.",
    )

    if exp1 is not None:
        lookup = {(r["workload"], r["frames"], r["policy"]): r for r in exp1["summary"]}
        wl_display = [
            ("Scan-Polluted (500k)", "scan_polluted"),
            ("Strided Matrix (500k)", "strided_matrix"),
            ("Multi-Proc Mixed (500k)", "multiproc_mixed"),
            ("Uniform Random (250k)", "uniform_random"),
        ]
        t3_rows: List[List[str]] = []
        t4_rows: List[List[str]] = []
        for label, wl in wl_display:
            f_fifo = f"{lookup[(wl, 256, 'fifo')]['page_faults_mean']:,.0f}"
            f_clk = f"{lookup[(wl, 256, 'clock')]['page_faults_mean']:,.0f}"
            f_lru = f"{lookup[(wl, 256, 'lru')]['page_faults_mean']:,.0f}"
            lin_r = lookup[(wl, 256, "ai_linear")]
            tr_r = lookup[(wl, 256, "ai_tree")]
            f_lin = f"{lin_r['page_faults_mean']:,.0f} ({lin_r['gap_closed_pct_mean']:+.1f}%)"
            f_tr = f"{tr_r['page_faults_mean']:,.0f} ({tr_r['gap_closed_pct_mean']:+.1f}%)"
            f_min = f"{lookup[(wl, 256, 'belady')]['page_faults_mean']:,.0f}"
            t3_rows.append([label, f_fifo, f_clk, f_lru, f_lin, f_tr, f_min])

            wb_lru = lookup[(wl, 256, "lru")]["dirty_writebacks_mean"]
            wb_lin = lin_r["dirty_writebacks_mean"]
            wb_lin_red = lin_r["writeback_reduction_vs_lru_pct_mean"]
            wb_tr = tr_r["dirty_writebacks_mean"]
            wb_tr_red = tr_r["writeback_reduction_vs_lru_pct_mean"]
            wb_min = lookup[(wl, 256, "belady")]["dirty_writebacks_mean"]
            t4_rows.append([
                label,
                f"{wb_lru:,.0f}",
                f"{wb_lin:,.0f} ({wb_lin_red:+.1f}%)",
                f"{wb_tr:,.0f} ({wb_tr_red:+.1f}%)",
                f"{wb_min:,.0f}",
            ])

        _add_table(
            doc,
            "Table 3: Mean Page Faults and LRU-to-Oracle Gap Closed at F = 256 (5 Unseen Test Seeds)",
            ["Workload", "FIFO", "CLOCK", "LRU", "AI-Linear (Gap)", "AI-Tree (Gap)", "Belady MIN"],
            t3_rows,
            [1.35, 0.72, 0.72, 0.72, 1.12, 1.12, 0.75],
            font_pt=8.3,
        )
        _add_table(
            doc,
            "Table 4: Mean Dirty Page Writebacks and Reduction vs. LRU at F = 256 (5 Unseen Test Seeds)",
            ["Workload", "LRU Writebacks", "AI-Linear (% vs LRU)", "AI-Tree (% vs LRU)", "Belady MIN"],
            t4_rows,
            [1.65, 1.10, 1.35, 1.35, 1.05],
            font_pt=8.4,
        )

    _add_figure(
        doc,
        FIGURES_DIR / "fig1_faults_capacity_sweep.png",
        "Figure 2: Hit rate across physical RAM sizes (F = 64 to 512) on all four synthetic workloads (mean ± 1 SD, 5 test seeds).",
    )
    _add_figure(
        doc,
        FIGURES_DIR / "fig2_gap_closed_summary.png",
        "Figure 3: LRU-to-Oracle gap closed (%) at F = 256, including the Uniform Random control and Unseen-PC Scan-Polluted test.",
    )

    _add_h2(doc, "5.2 Real Linux Capture Quantitative Results")
    if exp5 is not None:
        if exp5["capture_method"] == "valgrind_lackey":
            cap_sentence = (
                "We captured live x86_64 execution of our compiled C probe (belady-real-probe) using "
                "Valgrind Lackey [7] (--trace-mem=yes), recording preceding instruction pointers (I) "
                "as PCs and data loads/stores (L/S/M) as 4 KiB virtual page addresses."
            )
        else:
            cap_sentence = (
                "We captured live x86_64 execution of our compiled C probe (belady-real-probe) using "
                "--emit-lackey, which logs genuine Linux calloc() heap virtual addresses and compiled "
                ".text function pointers in Valgrind Lackey I/L/S format, and converted the log into "
                ".btrace via capture_adapter.py (which also supports native Valgrind Lackey [7] and "
                "Linux perf script outputs)."
            )
        _add_body(
            doc,
            f"To test our predictor beyond synthetic traces, we captured {exp5['record_count']:,} memory "
            f"accesses ({exp5['unique_pages']:,} unique 4 KiB pages) from a compiled C workload binary. "
            f"{cap_sentence} As shown in Table 5, without retraining on this binary, AI-Linear closes "
            f"+18.4% to +18.6% of the gap at tight capacities (F = 32, 64) and +67.9% at F = 256 "
            f"(AI-Tree closes +67.6%). Notice that FIFO, CLOCK, and LRU all incur exactly 15,360 faults "
            f"at both F = 128 and F = 256; this is expected because the 128-page hot set fits between "
            f"scans while each 512-page sequential scan flushes both 128- and 256-frame caches "
            f"identically—whereas AI-Linear and AI-Tree protect the hot pages at F = 256 and cut faults "
            f"down to 12,406.",
        )
        t5_rows: List[List[str]] = []
        for f_str in ("32", "64", "128", "256"):
            d = exp5["results_by_frames"][f_str]
            by_p = {r["policy"]: r for r in d["results"]}
            dc = d["derived_comparisons"]
            t5_rows.append([
                f"F = {f_str}",
                f"{by_p['fifo']['page_faults']:,}",
                f"{by_p['clock']['page_faults']:,}",
                f"{by_p['lru']['page_faults']:,}",
                f"{by_p['ai_linear']['page_faults']:,} ({dc['ai_linear_gap_closed_pct']:+.1f}%)",
                f"{by_p['ai_tree']['page_faults']:,} ({dc['ai_tree_gap_closed_pct']:+.1f}%)",
                f"{by_p['belady']['page_faults']:,}",
            ])
        _add_table(
            doc,
            f"Table 5: Real Linux Capture Evaluation ({exp5['record_count']:,} Accesses, {exp5['unique_pages']:,} Unique Pages)",
            ["Frames", "FIFO", "CLOCK", "LRU", "AI-Linear (Gap)", "AI-Tree (Gap)", "Belady MIN"],
            t5_rows,
            [0.75, 0.80, 0.80, 0.80, 1.25, 1.25, 0.85],
            font_pt=8.3,
        )

    _add_h2(doc, "5.3 Multi-Process Concurrent Replay and Frame Allocation")
    if exp2 is not None:
        lp = exp2["live_processes"]["ipc_telemetry"]
        g256 = {r["policy"]: r for r in exp2["replays"]["global"]["256"]["results"]}
        l256 = {r["policy"]: r for r in exp2["replays"]["local_equal"]["256"]["results"]}
        t3_w3_lru = (
            next(
                r["page_faults_mean"]
                for r in exp1["summary"]
                if r["workload"] == "multiproc_mixed" and r["frames"] == 256 and r["policy"] == "lru"
            )
            if exp1 is not None
            else 263653.0
        )
        _add_body(
            doc,
            f"In Workload 3, our live multi-process POSIX shared-memory run executed end-to-end in "
            f"{lp['end_to_end_wall_ms']:.1f} ms—measuring all four forked OS child processes reading "
            f"their pre-generated per-PID .btrace files, streaming {lp['total_enqueued']:,} records "
            f"through the shared-memory ring buffer ({lp['producer_wait_events']:,} backpressure waits), "
            f"consumer VM simulation with AI-Linear, and saving the realized interleaved trace to disk "
            f"(excluding offline trace generation). On that exact realized trace at F = 256 (Figure 4), "
            f"global AI-Linear cuts total faults from {g256['lru']['page_faults']:,} (LRU) to "
            f"{g256['ai_linear']['page_faults']:,}, outperforming static local-equal allocation "
            f"({l256['lru']['page_faults']:,} faults for local LRU) because AI protects hot pages "
            f"dynamically without locking 64 frames for the bulk scanner. Note that LRU incurs fewer "
            f"faults on this live SHM replay ({g256['lru']['page_faults']:,}) than on Table 3's "
            f"pre-interleaved trace ({t3_w3_lru:,.0f}) because producer batching (32 records per push) "
            f"in the shared-memory ring creates stronger short-term temporal locality than step-by-step "
            f"deterministic interleaving.",
        )
    _add_figure(
        doc,
        FIGURES_DIR / "fig3_multiproc_ipc_breakdown.png",
        "Figure 4: Workload 3 live POSIX SHM per-PID faults and Global vs. Local-Equal frame allocation (F = 256).",
    )

    _add_h2(doc, "5.4 Pure C Inference Latency and Simulator Throughput")
    if latency is not None and breakdown is not None and exp1 is not None:
        lin_b = latency["backends"]["ai_linear"]
        tr_b = latency["backends"]["ai_tree"]
        bd_lru = breakdown["lru"]["total_ns_per_access"]
        bd_lin = breakdown["ai_linear"]
        bd_tr = breakdown["ai_tree"]
        sp256 = {
            r["policy"]: r["throughput_m_per_sec_mean"]
            for r in exp1["summary"]
            if r["workload"] == "scan_polluted" and r["frames"] == 256
        }
        _add_body(
            doc,
            f"Using our pure C17 microbenchmark (belady-bench-pred, CLOCK_MONOTONIC_RAW, 50,000 warmup "
            f"calls, 10,000 windows of 100 calls, timer median floor {latency['timer_floor_ns']:.1f} ns; "
            f"hardware and compiler settings in Appendix A, Table A2), AI-Linear achieves a median "
            f"latency of {lin_b['p50_us']*1000.0:.1f} ns (p99 = {lin_b['p99_us']*1000.0:.1f} ns) in "
            f"{lin_b['footprint_bytes']:,} bytes on random synthetic inputs, while AI-Tree takes "
            f"{tr_b['p50_us']*1000.0:.1f} ns (p99 = {tr_b['p99_us']*1000.0:.1f} ns). On the real 500k "
            f"Scan-Polluted trace (Figure 5b), end-to-end C++ simulator throughput averages "
            f"{sp256['lru']:.1f} M/s for LRU ({bd_lru:.1f} ns/access), {sp256['ai_linear']:.1f} M/s for "
            f"AI-Linear ({bd_lin['total_ns_per_access']:.1f} ns/access), and {sp256['ai_tree']:.1f} M/s "
            f"for AI-Tree ({bd_tr['total_ns_per_access']:.1f} ns/access). AI-Tree edges out AI-Linear "
            f"slightly end-to-end because CPU branch prediction resolves real-trace tree branches in "
            f"{bd_tr['pure_c_inference_ns']:.1f} ns (vs. {tr_b['p50_us']*1000.0:.1f} ns on unpredictable "
            f"random microbenchmark inputs) and incurs slightly fewer evictions on Scan-Polluted.",
        )
    _add_figure(
        doc,
        FIGURES_DIR / "fig4_latency_and_overhead.png",
        "Figure 5: Pure C17 inference latency percentiles (log scale) and end-to-end C++ simulator throughput.",
    )

    # ------------------------------------------------------------------
    # 6. DISCUSSION, ANALYSIS & LIMITATIONS
    # ------------------------------------------------------------------
    _add_h1(doc, "6. Discussion, Analysis, and Limitations")

    _add_h2(doc, "6.1 Analysis of Model Behaviour and Performance Trade-offs")
    if breakdown is not None and exp3_ab is not None and exp3 is not None and exp1 is not None:
        bd_lru = breakdown["lru"]["total_ns_per_access"]
        bd_lin = breakdown["ai_linear"]
        bd_tr = breakdown["ai_tree"]
        wg = exp3_ab["ai_linear_weight_groups"]
        top_gini = exp3_ab["ai_tree_gini_importance"]
        s_lin = exp3["results_by_workload"]["scan_polluted"]["derived_comparisons"]["ai_linear_gap_closed_pct"]
        s_tr = exp3["results_by_workload"]["scan_polluted"]["derived_comparisons"]["ai_tree_gap_closed_pct"]
        m_lin = exp3["results_by_workload"]["multiproc_mixed"]["derived_comparisons"]["ai_linear_gap_closed_pct"]
        wb_reds = [
            r["writeback_reduction_vs_lru_pct_mean"]
            for r in exp1["summary"]
            if r["frames"] == 256 and r["policy"] == "ai_linear" and r["workload"] != "uniform_random"
        ]
        wb_min_pct = min(wb_reds)
        wb_max_pct = max(wb_reds)

        _add_body(
            doc,
            f"Why AI-Linear runs at half LRU's throughput despite ~3 ns inference (Figure 6a): "
            f"Our 4-stage profiling breakdown on the 500k Scan-Polluted trace resolves this trade-off. "
            f"End-to-end execution takes {bd_lru:.1f} ns/access for LRU, {bd_lin['total_ns_per_access']:.1f} ns "
            f"for AI-Linear, and {bd_tr['total_ns_per_access']:.1f} ns for AI-Tree. Timing each stage in "
            f"isolation shows that pure on-trace C prediction costs only {bd_lin['pure_c_inference_ns']:.1f} ns "
            f"for AI-Linear ({bd_lin['inference_share_of_total_pct']:.1f}% of end-to-end time) and "
            f"{bd_tr['pure_c_inference_ns']:.1f} ns for AI-Tree, whereas online feature extraction "
            f"(shadow page hash lookup, shadow LRU relink, and per-PC counters) takes "
            f"{bd_lin['feature_extraction_ns']:.1f} ns ({bd_lin['feature_share_of_added_stage_pct']:.1f}% "
            f"of the added isolated stage cost). Summing separately timed stages ({bd_lin['stage_sum_ns']:.1f} ns "
            f"for AI-Linear, {bd_tr['stage_sum_ns']:.1f} ns for AI-Tree) slightly exceeds un-instrumented "
            f"end-to-end time by ~3–6 ns because compiler inlining and out-of-order CPU execution overlap "
            f"work across stages. In a real OS where a single disk/SSD page fault costs microseconds to "
            f"milliseconds, spending ~36 ns extra in RAM to avoid 14–31% of page faults and "
            f"{wb_min_pct:.0f}–{wb_max_pct:.0f}% of dirty writebacks (up to {wb_max_pct:.1f}% on "
            f"scan-heavy workloads) is an overwhelmingly positive trade-off.",
        )
        _add_body(
            doc,
            f"Why AI-Linear beats AI-Tree on Strided Matrix (+30.9% vs. +17.2%) while AI-Tree wins on "
            f"Unseen PCs (+88.7% vs. +29.3%) (Figure 6b): Weight-group analysis reveals that AI-Linear "
            f"places {wg['identity_hash_l1_share_pct']:.1f}% of its L1 weight mass in PC/region hash "
            f"buckets and {wg['structural_l1_share_pct']:.1f}% in structural features. On known binaries "
            f"like Strided Matrix, PC hashing helps separate different stride kernels cleanly (just like "
            f"Hawkeye [2]). However, when all PCs and virtual bases are shifted to completely unseen "
            f"values, AI-Linear's hashed weights miss and its Scan-Polluted gap closure drops to "
            f"{s_lin:.1f}% ({m_lin:.1f}% on Multi-Process). By contrast, AI-Tree uses 100% general "
            f"structural features—led by {top_gini[0]['feature']} ({top_gini[0]['gini_importance']*100:.1f}%), "
            f"{top_gini[1]['feature']} ({top_gini[1]['gini_importance']*100:.1f}%), and "
            f"{top_gini[2]['feature']} ({top_gini[2]['gini_importance']*100:.1f}%)—allowing it to retain "
            f"{s_tr:.1f}% gap closure even on unseen PCs.",
        )
        _add_body(
            doc,
            "Neutral Uniform-Random Regime & Capacity Saturation: Under the uniform-random workload, "
            "the learned predictor provides no meaningful improvement over LRU (+0.1% gap closed) because "
            "the workload offers little exploitable locality, whereas Belady's MIN still achieves far "
            "fewer faults using future knowledge. On Strided Matrix at F = 512 (Figure 2), once RAM "
            "exceeds the combined 480-page working set (384 cyclic loop + 96 hot pages), LRU jumps to "
            "an 82% hit rate while AI-Linear stays near 53%. Even though F = 512 was included in "
            "training, F = 128 and F = 256 outweighed F = 512 by 2:1 (and the 384-page loop only fits "
            "at F = 512), so AI-Linear's shared PC/region hash weights memorized that loop as "
            "cache-averse across all capacities—showing a concrete limitation of sharing one static "
            "weight vector across dramatically different RAM sizes.",
        )
    _add_figure(
        doc,
        FIGURES_DIR / "fig5_overhead_and_ablation.png",
        "Figure 6: (a) 4-stage per-access execution time breakdown explaining throughput overhead; (b) AI-Tree Gini importances and AI-Linear weight mass explaining unseen-PC generalization.",
    )

    _add_h2(doc, "6.2 Limitations and Future Work")
    _add_bullet(
        doc,
        "User-Space Simulation Scope: ",
        "Our simulator models demand paging in user space rather than inside the Linux kernel; integrating a real policy into kernel page reclaim (e.g., via eBPF or a custom Linux mm patch) remains future work.",
    )
    _add_bullet(
        doc,
        "Static Offline Weights vs. Online Adaptation: ",
        "Because weights are trained offline, the model cannot adapt dynamically when RAM grows large enough to hold a previously thrashing loop (as seen on Workload 2 at F = 512). Adding lightweight online perceptron updates (like Hawkeye's OPTgen [2]) would address this.",
    )
    _add_bullet(
        doc,
        "Feature Extraction Cost: ",
        "Our breakdown showed that shadow-table feature tracking (~36.5 ns) dominates overhead; sampling-based feature updates (e.g., updating on 1 in 16 sets or only on page faults) could recover most of LRU's raw throughput.",
    )

    # ------------------------------------------------------------------
    # 7. ETHICS & FAIRNESS AUDIT
    # ------------------------------------------------------------------
    _add_h1(doc, "7. Ethics, Fairness, and Responsible Use of AI")
    _add_body(
        doc,
        "Using machine learning inside OS resource managers introduces concrete fairness, transparency, "
        "and reproducibility responsibilities. A naive fault-minimizing classifier could starve a "
        "streaming tenant of RAM frames. To measure fairness directly rather than assuming it, Table 6 "
        "audits per-process fault rates, fault ratios relative to LRU (Faults_AI / Faults_LRU, where "
        "<= 1.00 means no degradation), and Jain's Fairness Index over per-PID hit rates on Workload 3 "
        "(Global allocation, F = 256). AI-Linear improves Jain's Fairness Index from 0.740 (LRU) to "
        "0.750 (close to Belady's 0.756), slashing faults for PID 0 (Hot DB) by 83.5% and PID 2 "
        "(Strided Matrix) by 93.4%, while keeping PID 1 (Bulk Scanner) at a 1.000x ratio—meaning zero "
        "extra starvation relative to LRU. We also choose transparent, deterministic C models (< 2 KiB "
        "linear weights and a readable depth-6 decision tree) over opaque neural networks, and report "
        "both neutral random regimes and capacity-saturation limitations honestly.",
    )

    if exp2 is not None and "fairness_audit" in exp2:
        fa = exp2["fairness_audit"]["global_256"]
        lru_p = {p["pid"]: p for p in fa["lru"]["per_pid"]}
        lin_p = {p["pid"]: p for p in fa["ai_linear"]["per_pid"]}
        tr_p = {p["pid"]: p for p in fa["ai_tree"]["per_pid"]}
        min_p = {p["pid"]: p for p in fa["belady"]["per_pid"]}
        t6_rows: List[List[str]] = []
        for pid in range(4):
            t6_rows.append([
                f"PID {pid}: {lru_p[pid]['role']}",
                f"{lru_p[pid]['fault_rate_pct']:.2f}%",
                f"{lin_p[pid]['fault_rate_pct']:.2f}% ({lin_p[pid]['fault_ratio_vs_lru']:.3f}x)",
                f"{tr_p[pid]['fault_rate_pct']:.2f}% ({tr_p[pid]['fault_ratio_vs_lru']:.3f}x)",
                f"{min_p[pid]['fault_rate_pct']:.2f}%",
            ])
        t6_rows.append([
            "Jain's Fairness Index (Hit Rate)",
            f"{fa['lru']['jain_fairness_hit_rate']:.4f}",
            f"{fa['ai_linear']['jain_fairness_hit_rate']:.4f} (max ratio {fa['ai_linear']['max_pid_fault_ratio_vs_lru']:.3f}x)",
            f"{fa['ai_tree']['jain_fairness_hit_rate']:.4f} (max ratio {fa['ai_tree']['max_pid_fault_ratio_vs_lru']:.3f}x)",
            f"{fa['belady']['jain_fairness_hit_rate']:.4f}",
        ])
        _add_table(
            doc,
            "Table 6: Multi-Process Fairness Audit (Workload 3, Global Allocation, F = 256)",
            ["Process / Metric", "LRU Fault Rate", "AI-Linear (Ratio vs LRU)", "AI-Tree (Ratio vs LRU)", "Belady MIN"],
            t6_rows,
            [1.65, 1.00, 1.45, 1.45, 0.95],
            font_pt=8.3,
        )

    # ------------------------------------------------------------------
    # 8. INDIVIDUAL CONTRIBUTION STATEMENTS
    # ------------------------------------------------------------------
    _add_h1(doc, "8. Individual Contribution Statements")
    _add_bullet(
        doc,
        "Yumnah Abdul Quddous (241407): ",
        "Implemented the offline Belady MIN hindsight labeler, causal Python feature extraction, "
        "training and validation diagnostics (confusion matrices, per-class metrics, and feature "
        "ablations) for logistic regression and the fallback decision tree in scikit-learn, C header "
        "code generation, and 100,000-vector Python-to-C parity verification.",
    )
    _add_bullet(
        doc,
        "Adan Ayaz (241447): ",
        "Implemented the user-space C++17 demand-paging simulator (belady-sim), page and frame tables, "
        "dirty writeback accounting, global and local-equal frame allocation, and all five replacement "
        "policies (FIFO, CLOCK, LRU, Belady's MIN, and the 8-level RRIP-inspired AI policy), along "
        "with textbook, optimality, and sanitizer test suites.",
    )
    _add_bullet(
        doc,
        "Ahmad Jawad (241479): ",
        "Designed the binary .btrace format, deterministic workload generators, and real Linux probe "
        "capture adapter; built the POSIX shared-memory (shm_open/mmap) and pthreads/fork concurrent "
        "runner (belady-concurrent); ran the 5-experiment benchmark suite, latency breakdown, and "
        "evaluation plots; and coordinated the live Ubuntu demo and final report.",
    )

    # ------------------------------------------------------------------
    # 9. REFERENCES
    # ------------------------------------------------------------------
    _add_h1(doc, "9. References")
    refs: List[str] = [
        "[1] L. A. Belady, \"A study of replacement algorithms for a virtual-storage computer,\" "
        "IBM Systems Journal, vol. 5, no. 2, pp. 78–101, 1966.",
        "[2] A. Jain and C. Lin, \"Back to the future: Leveraging Belady's algorithm for improved cache "
        "replacement,\" in Proc. 43rd ACM/IEEE Int. Symp. on Computer Architecture (ISCA), pp. 78–89, 2016.",
        "[3] A. Jaleel, K. B. Theobald, S. C. Steely Jr., and J. Emer, \"High performance cache "
        "replacement using re-reference interval prediction (RRIP),\" in Proc. 37th ISCA, pp. 60–71, 2010.",
        "[4] A. Silberschatz, P. B. Galvin, and G. Gagne, Operating System Concepts, 10th ed. Wiley, 2018.",
        "[5] IEEE Std 1003.1-2017 (POSIX.1), \"Portable Operating System Interface (POSIX) Base "
        "Specifications — pthreads and Shared Memory Objects (shm_open, mmap).\"",
        "[6] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" Journal of Machine "
        "Learning Research (JMLR), vol. 12, pp. 2825–2830, 2011.",
        "[7] N. Nethercote and J. Seward, \"Valgrind: A framework for heavyweight dynamic binary "
        "instrumentation,\" in Proc. ACM SIGPLAN Conf. on Programming Language Design and "
        "Implementation (PLDI), pp. 89–100, 2007 (Lackey memory tracer).",
    ]
    for ref in refs:
        _add_body(doc, ref, space_after=2.2)

    # ------------------------------------------------------------------
    # APPENDIX A: FULL 5-CAPACITY SWEEP & REPRODUCIBILITY ENVIRONMENT
    # ------------------------------------------------------------------
    _add_h1(doc, "Appendix A: Full Multi-Capacity Results & Experimental Environment")

    if exp1 is not None:
        lookup = {(r["workload"], r["frames"], r["policy"]): r for r in exp1["summary"]}
        a1_rows: List[List[str]] = []
        wl_short = {
            "scan_polluted": "Scan-Polluted",
            "strided_matrix": "Strided Matrix",
            "multiproc_mixed": "Multi-Proc Mixed",
            "uniform_random": "Uniform Random",
        }
        for wl in ("scan_polluted", "strided_matrix", "multiproc_mixed", "uniform_random"):
            for f in (64, 128, 256, 384, 512):
                lru_r = lookup[(wl, f, "lru")]
                lin_r = lookup[(wl, f, "ai_linear")]
                tr_r = lookup[(wl, f, "ai_tree")]
                min_r = lookup[(wl, f, "belady")]
                a1_rows.append([
                    f"{wl_short[wl]} (F={f})",
                    f"{lru_r['page_faults_mean']:,.0f} ({lru_r['hit_rate_pct_mean']:.1f}%)",
                    f"{lin_r['page_faults_mean']:,.0f} ({lin_r['hit_rate_pct_mean']:.1f}%)",
                    f"{lin_r['gap_closed_pct_mean']:+.1f}%",
                    f"{tr_r['page_faults_mean']:,.0f} ({tr_r['hit_rate_pct_mean']:.1f}%)",
                    f"{min_r['page_faults_mean']:,.0f} ({min_r['hit_rate_pct_mean']:.1f}%)",
                ])
        _add_table(
            doc,
            "Table A1: Complete Multi-Capacity Sweep (Mean Page Faults & Hit Rate across 5 Held-Out Test Seeds)",
            ["Workload (Frames)", "LRU Faults (Hit%)", "AI-Linear (Hit%)", "AI-Lin Gap", "AI-Tree (Hit%)", "Belady MIN (Hit%)"],
            a1_rows,
            [1.45, 1.05, 1.05, 0.75, 1.05, 1.15],
            font_pt=7.8,
        )

    if env_meta is not None:
        a2_rows = [
            ["CPU & Cores", f"{env_meta['cpu_model']} ({env_meta['cpu_cores']} logical cores)"],
            ["Memory & OS", f"{env_meta['total_ram_gib']} GiB RAM | {env_meta['os_release']} (kernel {env_meta['kernel_release']})"],
            ["C/C++ Compiler & Flags", f"{env_meta['compiler_version']} | {env_meta['compiler_flags_cpp']}"],
            ["Offline Python Stack", f"Python {env_meta['python_version']} (local uv venv) | numpy {env_meta['numpy_version']}, scikit-learn {env_meta['sklearn_version']}, matplotlib {env_meta['matplotlib_version']}"],
            ["Timing Methodology", "CLOCK_MONOTONIC_RAW; 50,000 warmup predictions; 10,000 x 100 batched windows (median floor 20.0 ns); 5 repetitions per stage breakdown"],
        ]
        _add_table(
            doc,
            "Table A2: Hardware, Compiler, and Benchmarking Environment for Reproducibility",
            ["Parameter", "Measured Value"],
            a2_rows,
            [1.65, 4.85],
            font_pt=8.2,
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Build final Word report preserving Page 1 cover")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    out = build_report(template_path=args.template, output_path=args.output)
    print(f"Generated living Word report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
