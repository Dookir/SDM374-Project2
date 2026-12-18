"""SDM374's TTPL command and main_test interface, backed by D24-W128."""
from pathlib import Path
import sys

# Running this file directly puts lehd/TSP on sys.path, not the submitted root.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluate_transformer import add_common_args, main, main_test  # noqa: E402

if __name__ == "__main__":
    main()
