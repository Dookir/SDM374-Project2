"""Verify the package, then exercise the included models and adapters on CPU."""
import argparse
import hashlib
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hashes-only", action="store_true", help="No PyTorch or NumPy required")
    args = parser.parse_args()
    entries = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    if not entries:
        raise SystemExit("Empty checksum manifest")
    for entry in entries:
        digest, name = entry.split("  ", 1)
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Missing or changed file: {name}")
    print(f"Verified {len(entries)} bundled files.", flush=True)
    if args.hashes_only:
        return
    import torch
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.discover(str(ROOT / "checks"), pattern="check_*.py")
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    if not result.testsRun or not result.wasSuccessful() or result.skipped:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
