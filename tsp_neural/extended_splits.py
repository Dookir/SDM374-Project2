"""Freeze unused IRIDIA/INViT cases and official TSPLIB reference problems."""
import argparse
from collections import Counter
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import ssl
from urllib.request import urlopen

import numpy as np

from .construction_data import FAMILIES, invit_cases, iridia_cases, sha256
from .data import instance_id, read_tsp, save_arrays, ttpl_cases, write_json
from .direct_metrics import Cohort
from .direct_splits import atomic_bytes, checked_file, orbit_key
from .next_gate_eval import excluded_orbits


TSPLIB_ROOT = "https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/"
TSPLIB_OPTIMA = TSPLIB_ROOT + "TSP-BEST.html"
TSPLIB = {
    "rat783": (783, 8806, "b9535dc5e44549f613bf6e34ee8667eed6f7a13e6b74c0b0451de95a480cabde"),
    "pr1002": (1002, 259045, "2211b491e3b8c6ad087d58ead2a8480f9b1bb006fc4b9a245fc594cedd2ee8a7"),
    "u1060": (1060, 224094, "b650149d3662588d39be22024c04b68df2957c0c7ab2a351ef84b30e780505c0"),
    "vm1084": (1084, 239297, "37bdb51ff01b47f7f76189ff366f9ee11ae56799860ca9cf53dbb2175376a34d"),
    "pcb1173": (1173, 56892, "14f0665de450385aa6a59a6f002e8e99103d4550550d38525fa6deb5169d5920"),
    "rl1304": (1304, 252948, "5ff734892f9500f46491340b0cd58e844a322a373ec6a07e026687a253e568be"),
    "nrw1379": (1379, 56638, "3795847d716a49f196bdb17000eef8982a375c66f9f1b27e905e8bf98aa1c9e8"),
}


def _inputs(root):
    datasets = root / "datasets"
    iridia = datasets / "iridia-rue"
    invit = datasets / "invit-msvdrp"
    closing = datasets / "tsp-neural-closing/splits/splits.json"
    prior_splits = [datasets / name / "splits.json" for name in (
        "tsp-neural-direct/splits", "tsp-neural-direct-next/splits-v2",
        "tsp-neural-direct-next/splits", "tsp-neural-closing/splits")]
    gate = root / "outputs/tsp-neural-gate-next/cohorts"
    previous_iridia = [iridia / name / "manifest.json" for name in ("validation200", "validation-new100")]
    previous_invit = invit / "tsp1000-holdout200/manifest.json"
    course_tsplib = datasets / "ttpl/data/TSP/test/TSPlib_scale_ge_1K_n33_ascending.txt"
    return datasets, iridia, invit, closing, prior_splits, gate, previous_iridia, previous_invit, course_tsplib


def _frozen_history(root, previous, gate, manifests, previous_iridia, previous_invit):
    iridia_used = {str(case["name"]) for path in previous_iridia
                   for case in json.loads(path.read_text())["instances"]}
    invit_used = {(case["distribution"], str(case["published_row_1based"]))
                  for case in json.loads(previous_invit.read_text())["instances"]}
    for path in manifests:
        history = json.loads(path.read_text())["splits"]
        iridia_used.update(str(case["name"]) for case in history["holdout-iridia"]["instances"])
        invit_used.update((case["family"], str(case["name"])) for name in ("dev-invit", "holdout-invit")
                          for case in history[name]["instances"])
    print("Auditing historical training and evaluation coordinates for public residuals", flush=True)
    seen, known_raw = excluded_orbits(root, previous)
    gate_manifest = json.loads((gate / "splits.json").read_text())
    for cohort, metadata in gate_manifest["splits"].items():
        path = gate / f"{cohort}.npz"
        checked_file(path, metadata["sha256"])
        with np.load(path, allow_pickle=False) as archive:
            seen.update(archive["orbits"].tolist())
    return iridia_used, invit_used, seen, known_raw


def _fresh(candidates, seen):
    for case in candidates:
        orbit = orbit_key(case.points)
        if orbit not in seen:
            seen.add(orbit)
            yield case, orbit


def _residuals(root, iridia, invit, previous, gate, previous_splits, previous_iridia, previous_invit, smoke):
    iridia_used, invit_used, seen, known_raw = _frozen_history(
        root, previous, gate, previous_splits, previous_iridia, previous_invit
    )
    uniform = list(_fresh((row for row in iridia_cases(iridia) if row.name not in iridia_used), seen))
    groups = invit_cases(invit)
    by_family = {family: list(_fresh((row for row in groups[family]
                                     if (family, row.name) not in invit_used), seen)) for family in FAMILIES}
    counts = {family: len(rows) for family, rows in by_family.items()}
    if not uniform or not all(counts.values()):
        raise ValueError(f"No usable published residual in at least one distribution: {len(uniform)}, {counts}")
    audit = {"historical_raw_1000_city_graphs": known_raw, "available_iridia": len(uniform),
             "available_invit": counts, "identity_check": "published identity plus D16 coordinate fingerprints"}
    nonuniform = [row for family in FAMILIES for row in by_family[family][:1] if smoke] if smoke else [
        row for family in FAMILIES for row in by_family[family]]
    return uniform[:1] if smoke else uniform, nonuniform, audit


def _fetch_tsplib(name, output):
    _, _, digest = TSPLIB[name]
    url = TSPLIB_ROOT + f"{name}.tsp.gz"
    path = output / f"{name}.tsp"
    if not path.exists():
        trust = ssl.create_default_context()
        system_certs = Path("/etc/ssl/cert.pem")
        if not trust.cert_store_stats()["x509_ca"] and system_certs.is_file():
            trust.load_verify_locations(cafile=str(system_certs))
        with urlopen(url, context=trust, timeout=30) as response:
            content = gzip.decompress(response.read())
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Hash of official TSPLIB coordinates changed: {name}")
        atomic_bytes(path, content)
    checked_file(path, digest)
    return path, url


def _save_cohort(output, name, keys, points, refs, families, metadata):
    path = output / f"{name}.npz"
    save_arrays(path, keys=np.asarray(keys), points=points, references=refs, families=np.asarray(families))
    return dict(metadata, sha256=sha256(path), counts=dict(Counter(families)), cities=int(points.shape[1]))


def _save_residual(output, name, rows, *, integer):
    keys = [row.name if integer else f"{row.family}/{row.name}" for row, _ in rows]
    points = np.stack([row.points for row, _ in rows])
    references = np.asarray([row.reference for row, _ in rows])
    if integer:
        points = np.rint(points * 1e6)
        references = np.rint(references * 1e6)
    families = [row.family for row, _ in rows]
    metadata = {"dataset": "IRIDIA" if integer else "INViT", "status": "publication residual holdout",
                "metric": "EUC_2D" if integer else "euclidean",
                "reference": "published proven optimum" if integer else "published best of ten LKH3 tours",
                "instances": [{"id": key, "family": row.family, "fingerprint": orbit,
                               "coordinate_id": instance_id(row.points)} for key, (row, orbit) in zip(keys, rows)]}
    return _save_cohort(output, name, keys, points, references, families, metadata)


def _build(root, output, smoke):
    _, iridia, invit, previous, history, gate, previous_iridia, previous_invit, course_tsplib = _inputs(root)
    uniform, nonuniform, audit = _residuals(
        root, iridia, invit, previous, gate, history, previous_iridia, previous_invit, smoke
    )
    sources = [*history, *previous_iridia, previous_invit, gate / "splits.json", course_tsplib,
               iridia / "RUE.Instances.1000.tar.bz2", iridia / "optimum-and-bestknown-RUE.txt", invit / "INViT_data.zip"]
    cohorts = {
        "iridia-residual": _save_residual(output, "iridia-residual", uniform, integer=True),
        "invit-residual": _save_residual(output, "invit-residual", nonuniform, integer=False),
    }
    print(f"Locked {len(uniform)} unused IRIDIA and {len(nonuniform)} unused INViT cases", flush=True)
    course_cases = {name: (points, ref) for name, points, ref in ttpl_cases(course_tsplib, csv=True)}
    cache = output / "tsplib-source"
    cache.mkdir(exist_ok=True)
    for name in list(TSPLIB)[:1] if smoke else TSPLIB:
        count, reference, digest = TSPLIB[name]
        path, url = _fetch_tsplib(name, cache)
        coords = read_tsp(path)
        if coords.shape != (count, 2) or not np.isfinite(coords).all():
            raise ValueError(f"Incorrect official instance dimension or coordinates: {name}")
        if name in course_cases:
            original, original_reference = course_cases[name]
            if instance_id(original) != instance_id(coords) or original_reference != reference:
                raise ValueError(f"Course copy differs from the official TSPLIB case: {name}")
        key = f"tsplib-{name}"
        cohorts[key] = _save_cohort(output, key, [name], coords[None], np.asarray([reference]),
                                   ["tsplib"], {"dataset": "TSPLIB95", "status": "standard public benchmark",
                                                "metric": "EUC_2D", "course_suite_overlap": name in course_cases,
                                                "reference": "published proven optimum", "coordinate_source": url,
                                                "coordinate_sha256": digest, "reference_source": TSPLIB_OPTIMA})
    manifest = {"smoke": smoke, "audit": audit, "sources": {str(path): sha256(path) for path in sources},
                "cohorts": cohorts}
    write_json(output / "public-splits.json", manifest)
    return manifest


def prepare_public(root, output, smoke=False):
    """Return fixed-size cohorts with frozen files and immutable source metadata."""
    root, output = Path(root).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / "public-splits.json"
    with (output / ".public-splits.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        manifest = json.loads(target.read_text()) if target.exists() else _build(root, output, smoke)
        if manifest["smoke"] != smoke:
            raise ValueError("Existing public split uses a different smoke status")
        cohorts = {}
        for name, metadata in manifest["cohorts"].items():
            path = output / f"{name}.npz"
            checked_file(path, metadata["sha256"])
            with np.load(path, allow_pickle=False) as data:
                cohorts[name] = Cohort(data["keys"].tolist(), data["points"], data["references"],
                                       data["families"].tolist(), metadata["metric"])
        return cohorts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/nfs1"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    for name, cohort in prepare_public(args.root, args.output, args.smoke).items():
        print(f"{name}: {len(cohort.keys)} cases; {cohort.metric}")


if __name__ == "__main__":
    main()
