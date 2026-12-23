"""Human-readable per-instance results, separate from the grader's tour files."""
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def atomic_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False)
    try:
        with stream:
            stream.write(text)
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def report_path(output):
    output = Path(output)
    stem = "all" if output.stem == "all_result" else output.stem
    return output.with_name(stem + "_length.txt")


def gap_text(length, reference):
    if reference is None:
        return "N/A"
    if not math.isfinite(reference) or reference <= 0:
        raise ValueError("Reference length must be finite and positive")
    gap = 100 * (float(length) / float(reference) - 1)
    if not math.isfinite(gap):
        raise ValueError("Non-finite Gap, check the input coordinates and reference")
    return f"{gap:.2f}%"


def _number(value):
    return str(int(value)) if float(value).is_integer() else format(float(value), ".15g")


def _fields(name, length, seconds, reference):
    if not math.isfinite(length) or length < 0:
        raise ValueError("Invalid closed-tour length")
    if seconds is not None and (not math.isfinite(seconds) or seconds < 0):
        raise ValueError("Invalid inference time")
    label = str(name).replace("\t", " ").replace("\r", " ").replace("\n", " ")
    return (label, _number(length), "N/A" if seconds is None else f"{seconds:.6f}",
            "N/A" if reference is None else _number(reference), gap_text(length, reference))


def print_result(name, length, seconds, reference=None):
    label, total, duration, ref, gap = _fields(name, length, seconds, reference)
    elapsed = duration if seconds is None else duration + " s"
    print(f"{label} | length={total} | time={elapsed} | reference={ref} | Gap={gap}", flush=True)


def write_report(path, rows):
    lines = ["instance\tlength\tseconds\treference\tgap\n"]
    lines.extend("\t".join(_fields(*row)) + "\n" for row in rows)
    atomic_text(path, "".join(lines))
    print(f"Per-instance results: {path}", flush=True)
