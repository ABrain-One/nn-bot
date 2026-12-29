"""Shared file formats and safe publication of replay results."""

from contextlib import contextmanager
import csv
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value, *, allow_nan=True):
    path.write_text(json.dumps(value, indent=2, allow_nan=allow_nan) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_svg(figure, path, salt):
    """Keep SVG identifiers, timestamps and whitespace reproducible."""
    from matplotlib import rc_context

    svg = StringIO()
    with rc_context({"svg.hashsalt": salt, "svg.fonttype": "none"}):
        figure.savefig(svg, format="svg", metadata={"Date": None})
    path.write_text("\n".join(line.rstrip() for line in svg.getvalue().split("\n")), encoding="utf-8")


@contextmanager
def staged_directory(output, *, source=None):
    """Publish a complete directory only after all checks and writes succeed."""
    if output.exists():
        raise ValueError(f"{output} already exists. Choose a new archive or analysis directory")
    if source is not None and source.resolve() in output.resolve().parents:
        raise ValueError("Choose a new archive directory outside the raw data")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "results"
        staged.mkdir()
        yield staged
        staged.rename(output)
