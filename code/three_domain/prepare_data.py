#!/usr/bin/env python3
"""Build one fixed nuclear + gas + Hydro dataset shared by both backbones."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk


SEED = 42
TBA_ROOT = Path(
    os.environ.get("TBA_WORK_ROOT", "/work/hdd/bhqp/yplee/last_experiment")
)
HYDRO_ROOT = Path(
    os.environ.get(
        "HYDRO_WORK_ROOT", "/work/hdd/bhqp/yplee/hydro_testbed/training_outputs_state"
    )
)
OUTPUT_ROOT = Path(os.environ.get("THREE_DOMAIN_DATA_ROOT", TBA_ROOT / "train_data/three_domain_state"))
CPT_OUTPUT = OUTPUT_ROOT / "three_domain_cpt_dataset"
SFT_OUTPUT = OUTPUT_ROOT / "three_domain_sft_dataset"
MANIFEST = OUTPUT_ROOT / "three_domain_manifest.json"

SOURCES = {
    "nuclear": {
        "cpt": TBA_ROOT / "train_data/cpt_dataset",
        "sft": TBA_ROOT / "train_data/sft_dataset",
        "tag": "[Nuclear Reactor]\n",
    },
    "gas": {
        "cpt": TBA_ROOT / "train_data/gas_cpt_dataset",
        "sft": TBA_ROOT / "train_data/gas_sft_dataset",
        "tag": "[Gas Boiler]\n",
    },
    "hydro": {
        "cpt": HYDRO_ROOT / "train_data/hydro_cpt_dataset",
        "sft": HYDRO_ROOT / "train_data/hydro_sft_dataset",
        "tag": "",
    },
}


def digest_ids(records: list[dict]) -> str:
    payload = "\n".join(sorted(record["id"] for record in records)).encode()
    return hashlib.sha256(payload).hexdigest()


def load_and_validate() -> tuple[DatasetDict, DatasetDict, dict]:
    cpt_records = {"train": [], "validation": []}
    sft_records = {"train": [], "validation": []}
    report: dict = {"seed": SEED, "domains": {}}

    for domain, source in SOURCES.items():
        for kind in ("cpt", "sft"):
            if not source[kind].is_dir():
                raise FileNotFoundError(f"missing {domain} {kind} dataset: {source[kind]}")
        cpt = load_from_disk(str(source["cpt"]))
        sft = load_from_disk(str(source["sft"]))
        report["domains"][domain] = {}

        for split, expected in (("train", 8_000), ("validation", 2_000)):
            if len(cpt[split]) != expected or len(sft[split]) != expected:
                raise RuntimeError(
                    f"{domain}/{split} must contain {expected} CPT and SFT records; "
                    f"got {len(cpt[split])} and {len(sft[split])}"
                )
            cpt_by_id = {str(item["id"]): item for item in cpt[split]}
            sft_by_id = {str(item["id"]): item for item in sft[split]}
            if set(cpt_by_id) != set(sft_by_id):
                raise RuntimeError(f"{domain}/{split} CPT and SFT IDs differ")

            for source_id in sorted(cpt_by_id):
                cpt_item = cpt_by_id[source_id]
                sft_item = sft_by_id[source_id]
                record_id = f"{domain}_{source_id}"
                input_text = source["tag"] + sft_item["input_text"]
                output_text = sft_item["output_text"]
                text = source["tag"] + cpt_item["text"]
                if text != input_text + output_text:
                    raise RuntimeError(
                        f"{domain}/{split}/{source_id}: CPT text != SFT input + output"
                    )
                cpt_records[split].append(
                    {"id": record_id, "domain": domain, "text": text}
                )
                sft_records[split].append(
                    {
                        "id": record_id,
                        "domain": domain,
                        "input_text": input_text,
                        "output_text": output_text,
                    }
                )

            report["domains"][domain][split] = {
                "records": expected,
                "id_sha256": digest_ids(
                    [record for record in cpt_records[split] if record["domain"] == domain]
                ),
            }

    for split, expected in (("train", 24_000), ("validation", 6_000)):
        ids = [record["id"] for record in cpt_records[split]]
        if len(ids) != expected or len(ids) != len(set(ids)):
            raise RuntimeError(f"{split}: expected {expected} unique IDs")
        counts = Counter(record["domain"] for record in cpt_records[split])
        if counts != Counter({"nuclear": expected // 3, "gas": expected // 3, "hydro": expected // 3}):
            raise RuntimeError(f"{split}: unexpected domain counts: {counts}")
        report[split] = {"records": expected, "domain_counts": dict(sorted(counts.items()))}

    if set(record["id"] for record in cpt_records["train"]) & set(
        record["id"] for record in cpt_records["validation"]
    ):
        raise RuntimeError("train/validation ID overlap")

    cpt_dataset = DatasetDict(
        {
            split: Dataset.from_list(records).shuffle(seed=SEED)
            for split, records in cpt_records.items()
        }
    )
    sft_dataset = DatasetDict(
        {
            split: Dataset.from_list(records).shuffle(seed=SEED)
            for split, records in sft_records.items()
        }
    )
    return cpt_dataset, sft_dataset, report


def validate_saved(expected_cpt: DatasetDict, expected_sft: DatasetDict) -> bool:
    if not CPT_OUTPUT.is_dir() or not SFT_OUTPUT.is_dir() or not MANIFEST.is_file():
        return False
    actual_cpt = load_from_disk(str(CPT_OUTPUT))
    actual_sft = load_from_disk(str(SFT_OUTPUT))
    for split in ("train", "validation"):
        for column in ("id", "domain", "text"):
            if actual_cpt[split][column] != expected_cpt[split][column]:
                raise RuntimeError(f"saved CPT {split}/{column} differs from fixed build")
        for column in ("id", "domain", "input_text", "output_text"):
            if actual_sft[split][column] != expected_sft[split][column]:
                raise RuntimeError(f"saved SFT {split}/{column} differs from fixed build")
    return True


def main() -> None:
    cpt, sft, report = load_and_validate()
    if validate_saved(cpt, sft):
        print(f"VALID existing dataset: {CPT_OUTPUT}")
        print(f"VALID existing dataset: {SFT_OUTPUT}")
    else:
        if CPT_OUTPUT.exists() or SFT_OUTPUT.exists() or MANIFEST.exists():
            raise RuntimeError("partial three-domain output exists; inspect it before rebuilding")
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        cpt.save_to_disk(str(CPT_OUTPUT))
        sft.save_to_disk(str(SFT_OUTPUT))
        MANIFEST.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"SAVED: {CPT_OUTPUT}")
        print(f"SAVED: {SFT_OUTPUT}")
        print(f"SAVED: {MANIFEST}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
