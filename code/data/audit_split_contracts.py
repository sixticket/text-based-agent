#!/usr/bin/env python3
"""Reproduce and record every active single/three-domain split contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import datasets
import numpy as np
import sklearn
from datasets import load_from_disk
from sklearn.model_selection import train_test_split


REPO_ROOT = Path(__file__).resolve().parents[1]
WORK_ROOT = Path(
    os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
)
HYDRO_WORK_ROOT = Path(
    os.environ.get(
        "HYDRO_WORK_ROOT", "/work/hdd/bhqp/yplee/hydro_testbed/training_outputs_state"
    )
)
OUTPUT = REPO_ROOT / "data/active_split_manifest.json"
SEED = 42
TEST_SIZE = 0.2
N_BINS = 10


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ids_sha256(ids: list[object]) -> str:
    return hashlib.sha256("\n".join(str(value) for value in ids).encode()).hexdigest()


def materialized_ids(cpt_path: Path, sft_path: Path) -> dict[str, list[object]]:
    cpt = load_from_disk(str(cpt_path))
    sft = load_from_disk(str(sft_path))
    result = {}
    for split, expected in (("train", 8_000), ("validation", 2_000)):
        cpt_ids = list(cpt[split]["id"])
        sft_ids = list(sft[split]["id"])
        if len(cpt_ids) != expected or len(sft_ids) != expected:
            raise RuntimeError(f"{cpt_path.name}/{split}: expected {expected} records")
        if [str(value) for value in cpt_ids] != [str(value) for value in sft_ids]:
            raise RuntimeError(f"{cpt_path.name}/{split}: CPT/SFT ID order differs")
        result[split] = cpt_ids
    if {str(value) for value in result["train"]} & {
        str(value) for value in result["validation"]
    }:
        raise RuntimeError(f"{cpt_path.name}: train/validation ID overlap")
    return result


def reproduce_nuclear(raw: list[dict]) -> dict[str, list[object]]:
    powers = np.asarray([item["input"]["power_final_MW"] for item in raw])
    bins = np.linspace(powers.min(), powers.max(), N_BINS + 1)
    labels = np.digitize(powers, bins[:-1]) - 1
    train_idx, validation_idx = train_test_split(
        np.arange(len(raw)),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=labels,
    )
    return {
        "train": [raw[index]["id"] for index in train_idx],
        "validation": [raw[index]["id"] for index in validation_idx],
    }


def reproduce_gas(raw: list[dict]) -> dict[str, list[object]]:
    powers = np.asarray([item["Output_Electrical_Power_MW"] for item in raw])
    bins = np.linspace(powers.min(), powers.max(), N_BINS + 1)
    labels = np.digitize(powers, bins[:-1]) - 1
    unique, counts = np.unique(labels, return_counts=True)
    for value, count in zip(unique, counts):
        if count < 2:
            labels[labels == value] = 0
    train_idx, validation_idx = train_test_split(
        np.arange(len(raw)),
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=labels,
    )
    return {
        "train": [raw[index]["idx"] for index in train_idx],
        "validation": [raw[index]["idx"] for index in validation_idx],
    }


def require_same_ids(name: str, left: dict, right: dict) -> None:
    for split in ("train", "validation"):
        if [str(value) for value in left[split]] != [str(value) for value in right[split]]:
            raise RuntimeError(f"{name}/{split}: reproduced IDs differ from materialized IDs")


def split_record(ids: dict[str, list[object]]) -> dict:
    return {
        split: {
            "records": len(values),
            "ids_sha256_ordered": ids_sha256(values),
            "ids": values,
        }
        for split, values in ids.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="reproduce and validate the contract without rewriting the manifest",
    )
    args = parser.parse_args()
    data_root = WORK_ROOT / "train_data"
    three_root = Path(os.environ.get('THREE_DOMAIN_DATA_ROOT', data_root / 'three_domain_state'))
    nuclear_source = REPO_ROOT / "data/nuscale_reasoning_augmented.json"
    gas_source = REPO_ROOT / "data/boiler_reasoning_augmented.json"
    hydro_source = REPO_ROOT / "hydro_testbed/data/hydro_measurements_10000.csv"
    hydro_manifest_path = REPO_ROOT / "hydro_testbed/data/hydro_split_manifest_10000.json"

    nuclear_raw = json.loads(nuclear_source.read_text(encoding="utf-8"))
    gas_raw = json.loads(gas_source.read_text(encoding="utf-8"))
    nuclear_ids = materialized_ids(data_root / "cpt_dataset", data_root / "sft_dataset")
    gas_ids = materialized_ids(
        data_root / "gas_cpt_dataset", data_root / "gas_sft_dataset"
    )
    require_same_ids("nuclear", reproduce_nuclear(nuclear_raw), nuclear_ids)
    require_same_ids("gas", reproduce_gas(gas_raw), gas_ids)

    hydro_manifest = json.loads(hydro_manifest_path.read_text(encoding="utf-8"))
    if file_sha256(hydro_source) != hydro_manifest["source_sha256"]:
        raise RuntimeError("Hydro source SHA-256 differs from its split manifest")
    hydro_ids = materialized_ids(
        HYDRO_WORK_ROOT / "train_data/hydro_cpt_dataset",
        HYDRO_WORK_ROOT / "train_data/hydro_sft_dataset",
    )
    manifest_hydro_ids = {
        "train": hydro_manifest["train_ids"],
        "validation": hydro_manifest["validation_ids"],
    }
    require_same_ids("hydro", manifest_hydro_ids, hydro_ids)

    three_cpt = load_from_disk(str(three_root / "three_domain_cpt_dataset"))
    three_sft = load_from_disk(str(three_root / "three_domain_sft_dataset"))
    for split, expected in (("train", 24_000), ("validation", 6_000)):
        cpt_ids = list(three_cpt[split]["id"])
        sft_ids = list(three_sft[split]["id"])
        if cpt_ids != sft_ids or len(cpt_ids) != expected:
            raise RuntimeError(f"three-domain/{split}: CPT/SFT IDs or counts differ")
        expected_ids = {
            f"{domain}_{value}"
            for domain, ids in (
                ("nuclear", nuclear_ids),
                ("gas", gas_ids),
                ("hydro", hydro_ids),
            )
            for value in ids[split]
        }
        if set(cpt_ids) != expected_ids:
            raise RuntimeError(f"three-domain/{split}: not the exact single-domain union")

    payload = {
        "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "generator": "data/audit_split_contracts.py",
        "software": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "datasets": datasets.__version__,
        },
        "common": {"seed": SEED, "train_fraction": 0.8, "validation_fraction": 0.2},
        "domains": {
            "nuclear": {
                "source": str(nuclear_source),
                "source_sha256": file_sha256(nuclear_source),
                "split_code": "olmo/cpt/nuclear_prepare_cpt_data.py",
                "method": "sklearn train_test_split stratified by 10 equal-width target-power bins",
                "reproduced_from_source": True,
                **split_record(nuclear_ids),
            },
            "gas": {
                "source": str(gas_source),
                "source_sha256": file_sha256(gas_source),
                "split_code": "olmo/cpt/gas_cpt_prepare_data.py",
                "method": "sklearn train_test_split stratified by 10 equal-width target-power bins",
                "reproduced_from_source": True,
                **split_record(gas_ids),
            },
            "hydro": {
                "source": str(hydro_source),
                "source_sha256": file_sha256(hydro_source),
                "split_code": "hydro_testbed/data/create_split.py",
                "source_manifest": str(hydro_manifest_path),
                "method": hydro_manifest["method"],
                "trajectory_block_operations": hydro_manifest[
                    "trajectory_block_operations"
                ],
                "power_strata_per_source": hydro_manifest["power_strata_per_source"],
                "group_overlap": hydro_manifest["group_overlap"],
                **split_record(hydro_ids),
            },
        },
        "three_domain": {
            "method": "exact union of fixed single-domain IDs; no resplitting",
            "build_code": "three_domain/prepare_data.py",
            "cpt_dataset": str(three_root / "three_domain_cpt_dataset"),
            "sft_dataset": str(three_root / "three_domain_sft_dataset"),
            "train_records": 24_000,
            "validation_records": 6_000,
            "records_per_domain": {"train": 8_000, "validation": 2_000},
            "exact_single_domain_union": True,
            "cpt_sft_ids_equal": True,
            "split_overlap": 0,
        },
    }
    if args.check_only:
        recorded = json.loads(OUTPUT.read_text(encoding="utf-8"))
        # The generation time is expected to differ; every scientific field must not.
        recorded.pop("generated_utc", None)
        payload.pop("generated_utc", None)
        if recorded != payload:
            raise RuntimeError(
                f"recorded split manifest differs from the reproduced contract: {OUTPUT}"
            )
        print(f"PASS: active split contract reproduced; manifest unchanged: {OUTPUT}")
    else:
        OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        OUTPUT.chmod(0o644)
        print(f"PASS: active split contract reproduced and saved to {OUTPUT}")


if __name__ == "__main__":
    main()
