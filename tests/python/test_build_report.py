"""Tests verifying living .docx report builder preserves Page 1 cover template verbatim."""

from __future__ import annotations

from pathlib import Path
import zipfile

from docx import Document
import pytest

from belady_ml.build_report import DEFAULT_TEMPLATE, build_report


@pytest.mark.skipif(
    not DEFAULT_TEMPLATE.is_file(),
    reason="Local cover template docs/report/template_cover.docx is gitignored on fresh clones",
)
def test_build_report_preserves_cover_and_populates_sections(tmp_path: Path) -> None:
    out_docx = tmp_path / "test_report.docx"
    result = build_report(template_path=DEFAULT_TEMPLATE, output_path=out_docx)
    assert result == out_docx
    assert out_docx.is_file()

    # Verify cover logo image and footer are still inside the docx package
    with zipfile.ZipFile(out_docx) as z:
        names = set(z.namelist())
        assert "word/media/image1.png" in names
        assert "word/footer1.xml" in names

    doc = Document(str(out_docx))
    tpl_doc = Document(str(DEFAULT_TEMPLATE))

    # First table MUST still be byte-for-byte XML identical to the untouched cover-page template
    assert len(doc.tables) >= 3  # Cover table + Workload table + Results summary table
    assert doc.tables[0]._tbl.xml == tpl_doc.tables[0]._tbl.xml

    # Verify nested table text inside cover table still contains all member roll numbers
    cover_xml_text = " ".join(doc.tables[0]._tbl.itertext())
    assert "Belady Guided Paging" in cover_xml_text
    assert "241407" in cover_xml_text
    assert "241447" in cover_xml_text
    assert "241479" in cover_xml_text

    full_para_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Start writing here.." not in full_para_text
    assert "[To be " not in full_para_text
    for heading in (
        "Abstract",
        "1. Problem Statement and Objectives",
        "2. System Design and Workloads",
        "3. OS Core Implementation (User-Space C/C++17 Simulator)",
        "4. Lightweight AI Component and C Predictor",
        "5. Experiments and Quantitative Results",
        "6. Discussion, Analysis, and Limitations",
        "7. Ethics, Fairness, and Responsible Use of AI",
        "8. Individual Contribution Statements",
        "9. References",
        "Appendix A: Full Multi-Capacity Results & Experimental Environment",
    ):
        assert heading in full_para_text
