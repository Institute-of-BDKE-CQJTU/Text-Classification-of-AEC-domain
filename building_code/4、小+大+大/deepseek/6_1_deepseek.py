"""Compatibility entry point. Run with --help for the options."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from inference import main


if __name__ == "__main__":
    main('building_codes', 'sbb', 'deepseek', 'auxiliary')
