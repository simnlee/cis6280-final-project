"""Render the report using verified experiment summaries and attach the code."""

import argparse
from pathlib import Path
import tempfile
import zipfile

from pypdf import PdfReader, PdfWriter
from pypdf.generic import (
    NameObject as Name,
    TextStringObject as Str,
    DictionaryObject,
    ArrayObject,
    NumberObject,
    FloatObject,
)

from layout import Report, ROOT, N, load
from results import front, ablations, ranking
from method import method, calibration, footerpage
from analysis_page import failure
from interpretation import interpretation
from early_page import early


def attach(writer, path, x, caption):
    file = writer.add_attachment(path.name, path.read_bytes())
    file.description = Str(caption)
    file.size = NumberObject(path.stat().st_size)
    name_tree = writer.root_object["/Names"]["/EmbeddedFiles"]["/Names"]
    spec = name_tree[name_tree.index(path.name) + 1]
    annot = DictionaryObject(
        {
            Name("/Type"): Name("/Annot"),
            Name("/Subtype"): Name("/FileAttachment"),
            Name("/Rect"): ArrayObject(
                [NumberObject(k) for k in (x, 584, x + 23, 608)]
            ),
            Name("/Name"): Name("/Paperclip"),
            Name("/FS"): spec,
            Name("/C"): ArrayObject([FloatObject(k) for k in (0.65, 0.93, 0.86)]),
            Name("/Contents"): Str(caption),
        }
    )
    writer.add_annotation(page_number=N - 1, annotation=annot)


def render(outfile, archive, notebook, code_url=None):
    v = load("outputs/validation_summary.json")
    b = load("outputs/train_summary.json")
    a = load("experiment_a/confirm/ranking.json")["report"]
    e = load("experiment_a/early_summary.json")
    t = load("timing/validation_bound.json")
    assert all(v[k]["n"] == 900 for k in ("single", "planner", "script"))
    assert a["n"] == 48 and e["n"] == b["ablate"]["full"]["n"] == 64
    assert t["validation_bound_with_observed_subset"]["script_episodes"] == 900
    assert archive.name == "team27-code.zip" and notebook.name == "team27-frozen.ipynb"
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        for name in (
            "final.json",
            "controller.py",
            "geometry.py",
            "camera.npz",
            "evaluate_script.py",
            "run_validation.py",
            "outputs/train_summary.json",
            "outputs/validation_summary.json",
            "experiment_a/early_summary.json",
            "experiment_a/confirm/ranking.json",
            "COMMANDS.md",
        ):
            assert (ROOT / name).read_bytes() == z.read("team27/" + name), name
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "report.pdf"
        d = Report(raw)
        front(d, v)
        method(d)
        calibration(d)
        ablations(d, b)
        ranking(d, a)
        early(d, e)
        failure(d)
        interpretation(d, v, t)
        footerpage(d, code_url)
        d.save()
        w = PdfWriter(clone_from=raw)
        attach(
            w, archive, 460, "Complete code, experiments and original evaluation JSONs"
        )
        attach(w, notebook, 516, "Frozen evaluation notebook")
        outfile.parent.mkdir(parents=True, exist_ok=True)
        with outfile.open("wb") as f:
            w.write(f)
    pdf = PdfReader(outfile)
    assert len(pdf.pages) == N and len(pdf.outline) == N
    assert all(
        pdf.attachments[f.name][0] == f.read_bytes() for f in [archive, notebook]
    )
    for i, p in enumerate(pdf.pages):
        assert "Code & commands" in p.extract_text(), i + 1
    print("Verified", outfile, N, "pages and", len(pdf.attachments), "attachments")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--directory",
        type=Path,
        required=True,
        help="Contains team27-code.zip and team27-frozen.ipynb",
    )
    p.add_argument("--code-url", help="Optional HTTPS link to the same frozen code")
    args = p.parse_args()
    if args.code_url and not args.code_url.startswith("https://"):
        p.error("Expected an HTTPS repository or archive link")
    folder = args.directory
    render(
        folder / "Team-27-Report.pdf",
        folder / "team27-code.zip",
        folder / "team27-frozen.ipynb",
        args.code_url,
    )
