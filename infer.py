"""Run video super-resolution from a source checkout."""
from pathlib import Path
import sys

if __name__ == "__main__":
    # Portable Python's ._pth file can exclude the directory of this script.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from h3vsr.cli import main

    main()
