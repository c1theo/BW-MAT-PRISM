"""
Standalone Verification & Zero-Leakage Audit Suite for BW-MAT-PRISM (LBNL Matbench v0.1).
"""
from __future__ import annotations

import ast
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from matbench.bench import MatbenchBenchmark
from matbench.leaderboard import prepare_classification_scores

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "results"
SUMMARY_PATH = RES_DIR / "matbench_prism_summary.json"
GZ_PATH = RES_DIR / "results.json.gz"

sys.path.insert(0, str(ROOT))


def test_01_zero_noncommercial_weights_and_hygiene():
    """AST & text audit confirming zero non-commercial weights and clean public hygiene."""
    banned = [
        r"tabpfn[-_ ]?v?2\.5",
        r"v2\.5-(regressor|classifier)",
        r"sk-or-v1-",
        r"ghp_",
        r"gho_",
        r"C:\\Users\\",
    ]
    pat = re.compile("|".join(banned), re.IGNORECASE)
    for fp in sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("*.md")):
        if fp.name == "test_matbench_op16.py":
            continue
        txt = fp.read_text(encoding="utf-8", errors="ignore")
        assert pat.search(txt) is None, f"Forbidden token in {fp.name}"
        if fp.suffix == ".md":
            assert chr(0x2014) not in txt, f"Em dash found in {fp.name}"
            assert chr(0x2013) not in txt, f"En dash found in {fp.name}"
        if fp.suffix == ".py":
            ast.parse(txt)


def test_02_stateless_featurizer_row_invariance():
    """Prove featurizing any single formula yields bit-exact identical features to batch featurization."""
    from mat_prism_featurizer import featurize_compositions

    formulas = ["Fe0.80Cr0.15Ni0.05", "Al2O3", "CuZr", "SiO2", "GaAs"]
    X_batch = featurize_compositions(formulas).to_numpy(dtype=np.float64)
    X_single = featurize_compositions([formulas[2]]).to_numpy(dtype=np.float64)
    assert X_batch.shape[1] > 350
    diff = float(np.nanmax(np.abs(X_batch[2] - X_single[0])))
    assert diff == 0.0, f"Stateless invariance violated: max_abs_diff={diff}"


def test_03_official_matbench_results_gz_and_probability_gate():
    """Validate results.json.gz via MatbenchBenchmark.from_file() and official probability classification scorer."""
    assert GZ_PATH.exists(), f"Missing {GZ_PATH}"
    mb = MatbenchBenchmark.from_file(str(GZ_PATH))
    assert mb.is_valid is True, "MatbenchBenchmark.is_valid failed!"
    assert mb.is_recorded is True, "MatbenchBenchmark.is_recorded failed!"
    task_names = [t.dataset_name for t in mb.tasks]
    assert set(task_names) == {
        "matbench_steels",
        "matbench_expt_gap",
        "matbench_expt_is_metal",
        "matbench_glass",
    }

    packet = {"results": mb}
    prepare_classification_scores({"submission": packet})
    for task in mb.tasks:
        if task.metadata.task_type != "classification":
            continue
        entry = packet["classification_scores"][task.dataset_name]
        assert entry["eligible"] is True
        assert entry["auc_available"] is True
        assert entry["ba_available"] is True
        for fold_key, recomputed in entry["fold_scores"].items():
            stored = task.results[fold_key]["scores"]
            for metric, actual in recomputed.items():
                submitted = stored[metric]
                assert math.isclose(submitted, actual, rel_tol=1e-8, abs_tol=1e-10)


def test_04_zero_overlap_and_shuffled_null_controls():
    """Verify 0 train/test fold overlaps and chance-level 5-seed shuffled-target null controls across all 4 tasks."""
    js = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    for tname, rec in js["tasks"].items():
        for fo in rec["fold_overlaps"]:
            assert fo["id_overlap"] == 0
            assert fo["formula_overlap"] == 0
        null_sc = rec["op16_shuffled_null_5seed_fold0"]
        if rec["task_type"] == "classification":
            assert 0.42 <= null_sc <= 0.58, f"Suspicious null AUC on {tname}: {null_sc}"
        else:
            assert null_sc > rec["prism_5fold_mean"] * 1.8, f"Suspicious null MAE on {tname}: {null_sc}"


def test_05_official_metric_replay_and_summary_parity():
    """Independently replay all 4 tasks x 5 folds from results.json.gz and verify exact parity with matbench_prism_summary.json."""
    mb = MatbenchBenchmark.from_file(str(GZ_PATH))
    js = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    for task in mb.tasks:
        tname = task.dataset_name
        rec = js["tasks"][tname]
        if task.metadata.task_type == "classification":
            official_auc = float(task.scores["rocauc"]["mean"])
            assert np.isclose(official_auc, rec["prism_5fold_mean"], atol=1e-6)
        else:
            official_mae = float(task.scores["mae"]["mean"])
            assert np.isclose(official_mae, rec["prism_5fold_mean"], atol=1e-6)
