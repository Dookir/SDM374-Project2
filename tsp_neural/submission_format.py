"""Course TSPLIB output, independent scoring, and route certificates."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .checkpoints import sha256
from .closing_decode import certify_output
from .data import read_tsp
from .direct_decode import SQUARE
from .tour_geometry import path_lengths, validate_tour


def _atomic_text(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    try:
        with stream:
            stream.write(text)
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def generate_routes(solver, variant, instances, output):
    rows = []
    for file in instances:
        digest = sha256(file)
        points = read_tsp(file)
        row = solver.solve_many(points[None], mode=SQUARE, metric="EUC_2D", include_views=True)[0]
        certify_output(points, row, 8, "EUC_2D")
        # Certificates retain zero-based actions. The course output uses one-based city IDs.
        input_path = os.path.relpath(file.resolve(), output.parent.resolve())
        rows.append(dict(row, variant=variant, mode=SQUARE, windows=0,
                         generated_tour=row["tour"], tour=[city + 1 for city in row["tour"]],
                         file=input_path, input_sha256=digest))
    _atomic_text(output, json.dumps(rows, indent=2) + "\n")


def _read_case(routes, row):
    point_path = routes.resolve().parent / row["file"]
    if "input_sha256" in row and sha256(point_path) != row["input_sha256"]:
        raise ValueError(f"Input changed since route generation: {point_path}")
    return read_tsp(point_path)


def verify(path):
    rows = json.loads(path.read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected at least one certified submission")
    for row in rows:
        if row["mode"] != SQUARE or row["windows"] != 0:
            raise ValueError("Expected eight direct views without reconstruction")
        if any(type(city) is not int for city in row["tour"]):
            raise ValueError("Expected integer city IDs")
        if [city - 1 for city in row["tour"]] != row["generated_tour"]:
            raise ValueError("The one-based submission differs from the generated tour")
        certify_output(_read_case(path, row), dict(row, tour=row["generated_tour"]), 8, "EUC_2D")
    return len(rows)


def validate_references(references, count):
    if len(references) != count or any(not np.isfinite(ref) or ref <= 0 for ref in references):
        raise ValueError("Provide one positive reference length per instance in input order")


def score_submission(routes, references, output):
    """Write ordered, one-based tours. Append a Gap only when references are known."""
    rows = json.loads(routes.read_text())
    if references is not None:
        validate_references(references, len(rows))
    inputs = {(routes.resolve().parent / row["file"]).resolve() for row in rows}
    if output.resolve() == routes.resolve() or output.resolve() in inputs:
        raise ValueError("The output must differ from the certificate and input instances")
    lines = []
    for index, row in enumerate(rows):
        coords = _read_case(routes, row)
        tour = validate_tour(np.asarray(row["tour"], dtype=np.int64) - 1, len(coords))
        line = " ".join(map(str, tour + 1))
        if references is not None:
            length = float(path_lengths(coords[tour], integer=True, closed=True))
            gap = 100 * (length / float(references[index]) - 1)
            if not np.isfinite(gap):
                raise ValueError("Non-finite Gap, check the input coordinates and reference")
            line += f" {gap:.2f}%"
        lines.append(line + "\n")
    _atomic_text(output, "".join(lines))
