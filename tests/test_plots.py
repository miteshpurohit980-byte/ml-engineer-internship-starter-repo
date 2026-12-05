"""Test for src/plots.py."""

import os

from src.cleaning import clean_telemetry_pipeline
from src.plots import main

RAW_CSV = "data/raw/attenomy_telemetry_raw.csv"


def test_main_makes_8_figures(tmp_path):
    clean_path = str(tmp_path / "clean.parquet")
    clean_telemetry_pipeline(RAW_CSV, clean_path)

    figure_dir = str(tmp_path / "figures")
    paths = main(data_path=clean_path, out_dir=figure_dir)

    assert len(paths) == 8
    names = sorted(os.listdir(figure_dir))
    assert len(names) == 8
    assert names[0] == "fig1_distributions.png"
    assert names[-1] == "fig8_retry_error_heatmap.png"
    for path in paths:
        assert os.path.getsize(path) > 10_000
