import argparse
import contextlib
import hashlib
import json
import os
import re
import sys
import tempfile
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class NotebookExport:
    def __init__(self, directory: Path, plt):
        self.directory = directory
        self.plt = plt
        self.cell = 0
        self.section = "Experiments"
        self.figures = []
        self.tables = []

    def show(self, *args, **kwargs):
        for number in self.plt.get_fignums():
            figure = self.plt.figure(number)
            titles = [axis.get_title() for axis in figure.axes if axis.get_title()]
            title = figure._suptitle.get_text() if figure._suptitle else "; ".join(titles)
            title = title or self.section
            slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:90]
            stem = f"figure-{len(self.figures) + 1:02d}-{slug or 'plot'}"
            for extension in ("png", "pdf"):
                figure.savefig(
                    self.directory / f"{stem}.{extension}",
                    dpi=180,
                    bbox_inches="tight",
                )
            self.figures.append({
                "title": title,
                "section": self.section,
                "notebook_cell": self.cell,
                "png": f"{stem}.png",
                "pdf": f"{stem}.pdf",
            })
            self.plt.close(figure)

    def display(self, *objects, **kwargs):
        for item in objects:
            render = getattr(item, "_repr_html_", None)
            if render is None:
                continue
            body = render()
            if not body:
                continue
            filename = f"table-{len(self.tables) + 1:02d}.html"
            (self.directory / filename).write_text(
                html_page(self.section, body), encoding="utf-8",
            )
            self.tables.append({
                "section": self.section,
                "notebook_cell": self.cell,
                "html": filename,
            })

    def write_index(self):
        parts = ["<h1>Hopfield experiment figures</h1>"]
        parts.append("<p>Figures are available as PNG and PDF. Cell numbers start at 1.</p>")
        for index, item in enumerate(self.figures, 1):
            parts.append(
                f"<h2>Figure {index}: {escape(item['title'])}</h2>"
                f"<p>{escape(item['section'])}; notebook cell {item['notebook_cell']}. "
                f"<a href='{item['png']}'>PNG</a> · <a href='{item['pdf']}'>PDF</a></p>"
                f"<img src='{item['png']}' alt='{escape(item['title'], quote=True)}'>"
            )
        parts.append("<h2>Tables and source credits</h2><ul>")
        for index, item in enumerate(self.tables, 1):
            parts.append(
                f"<li><a href='{item['html']}'>Table {index}: "
                f"{escape(item['section'])}</a> (cell {item['notebook_cell']})</li>"
            )
        parts.append("</ul><p><a href='results.json'>Numerical results</a> · "
                     "<a href='manifest.json'>Export manifest</a></p>")
        (self.directory / "index.html").write_text(
            html_page("Hopfield experiment figures", "\n".join(parts)),
            encoding="utf-8",
        )


def html_page(title: str, body: str) -> str:
    return (
        "<!doctype html><html lang='en'><meta charset='utf-8'>"
        f"<title>{escape(title)}</title><style>"
        "body{font-family:system-ui,sans-serif;max-width:1200px;margin:2rem auto;padding:0 1rem}"
        "img{max-width:100%;height:auto}table{border-collapse:collapse;font-size:14px}"
        "th,td{border:1px solid #ccc;padding:6px;text-align:left}"
        f"</style><body>{body}</body></html>"
    )


def json_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def main():
    parser = argparse.ArgumentParser(
        description="Run the experiment notebook and export every figure as PNG and PDF.",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/report")
    args = parser.parse_args()
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hopfield-matplotlib"),
    )
    sys.path.insert(0, str(ROOT / "src"))

    import IPython.display
    import matplotlib.pyplot as plt

    plt.switch_backend("Agg")
    notebook_path = ROOT / "notebooks/experiments.ipynb"
    notebook_bytes = notebook_path.read_bytes()
    notebook = json.loads(notebook_bytes)
    export = NotebookExport(directory, plt)
    original_show = plt.show
    original_display = IPython.display.display
    plt.show = export.show
    IPython.display.display = export.display
    namespace = {"__name__": "__main__"}
    code_count = sum(cell["cell_type"] == "code" for cell in notebook["cells"])
    completed = 0

    try:
        with contextlib.chdir(ROOT), (directory / "execution.log").open("w", encoding="utf-8") as log:
            for index, cell in enumerate(notebook["cells"], 1):
                source = "".join(cell["source"])
                if cell["cell_type"] == "markdown":
                    headings = re.findall(r"^## (.+)$", source, flags=re.MULTILINE)
                    if headings:
                        export.section = headings[-1]
                    continue
                if cell["cell_type"] != "code":
                    continue
                export.cell = index
                completed += 1
                print(f"Running code cell {completed}/{code_count}: {export.section}", flush=True)
                print(f"\nNotebook cell {index}: {export.section}", file=log, flush=True)
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    exec(compile(source, f"{notebook_path.name}:cell-{index}", "exec"), namespace)
                    export.show()
                log.flush()
    finally:
        plt.show = original_show
        IPython.display.display = original_display
        plt.close("all")

    results = {
        key: value for key, value in namespace.items()
        if key.endswith(("_results", "_rows")) and isinstance(value, list)
    }
    (directory / "results.json").write_text(
        json.dumps(results, indent=2, default=json_value) + "\n", encoding="utf-8",
    )
    manifest = {
        "notebook": "notebooks/experiments.ipynb",
        "notebook_sha256": hashlib.sha256(notebook_bytes).hexdigest(),
        "code_cells_executed": completed,
        "png_dpi": 180,
        "figures": export.figures,
        "tables": export.tables,
    }
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8",
    )
    export.write_index()
    print(f"Exported {len(export.figures)} figures as PNG and PDF to {directory}")
    print(f"Saved {len(export.tables)} HTML outputs, numerical results and index.html")


if __name__ == "__main__":
    main()
