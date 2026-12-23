"""Course TSPLIB output, independent scoring, and route certificates."""
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

from .checkpoints import sha256
from .closing_decode import certify_output
from .data import read_tsp
from .direct_decode import SQUARE
from .reporting import atomic_text, gap_text, print_result, report_path, write_report
from .tour_geometry import path_lengths, validate_tour


# The supplied example is recognized by coordinates, never by filename.
EXAMPLE_COORDINATES_SHA256 = "3263b74ccd44a9360a57b864b3af180c02419a8d626179dc6da31c8712514e9d"


def _reference(points, references, index):
    if references is not None:
        return references[index]
    if hashlib.sha256(points.astype("<f8", copy=False).tobytes()).hexdigest() == EXAMPLE_COORDINATES_SHA256:
        return 444.0
    return None


def generate_routes(solver, variant, instances, output, *, references=None):
    rows = []
    for file in instances:
        digest = sha256(file)
        points = read_tsp(file)
        started = time.perf_counter()
        row = solver.solve_many(points[None], mode=SQUARE, metric="EUC_2D", include_views=True)[0]
        row.setdefault("seconds", time.perf_counter() - started)
        certify_output(points, row, 8, "EUC_2D")
        # Certificates retain zero-based actions. The course output uses one-based city IDs.
        input_path = os.path.relpath(file.resolve(), output.parent.resolve())
        print_result(input_path, row["length"], row["seconds"], _reference(points, references, len(rows)))
        rows.append(dict(row, variant=variant, mode=SQUARE, windows=0,
                         generated_tour=row["tour"], tour=[city + 1 for city in row["tour"]],
                         file=input_path, input_sha256=digest))
    atomic_text(output, json.dumps(rows, indent=2) + "\n")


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


def score_submission(routes, references, output, *, replay=False):
    """Write ordered, one-based tours. Append a Gap only when references are known."""
    rows = json.loads(routes.read_text())
    if references is not None:
        validate_references(references, len(rows))
    inputs = {(routes.resolve().parent / row["file"]).resolve() for row in rows}
    details = report_path(output)
    destinations = {output.resolve(), details.resolve()}
    if len(destinations) != 2 or destinations.intersection(inputs | {routes.resolve()}):
        raise ValueError("The outputs must differ from the certificate and input instances")
    lines, reports = [], []
    for index, row in enumerate(rows):
        coords = _read_case(routes, row)
        tour = validate_tour(np.asarray(row["tour"], dtype=np.int64) - 1, len(coords))
        line = " ".join(map(str, tour + 1))
        # Recompute the closed tour on the original coordinates even for blind inputs.
        length = float(path_lengths(coords[tour], integer=True, closed=True))
        if length != row["length"]:
            raise ValueError("Recorded length does not match the verified route")
        reference = _reference(coords, references, index)
        if reference is not None:
            line += " " + gap_text(length, reference)
        lines.append(line + "\n")
        reports.append((row["file"], length, row.get("seconds"), reference))
    if replay:
        print("Replaying saved routes. Times are from the original inference.")
        for record in reports:
            print_result(*record)
    write_report(details, reports)
    atomic_text(output, "".join(lines))
    return sum(ref is None for _, _, _, ref in reports)
