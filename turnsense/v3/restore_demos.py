"""Restore the optional audio panel from the benchmark shard without inference."""
import argparse
from pathlib import Path

from turnsense.v3.panels import URL, load_panels, restore_waveforms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parquet", type=Path, help=URL)
    first, second, _ = load_panels(parser.parse_args().parquet)
    restore_waveforms(first + second)
