"""
Dataset provenance audit and leakage-free mission-disjoint split builder.
Reproduces Table 2 and prepares the flight-disjoint dataset for Table 5.
"""

import argparse
import os
import shutil
from collections import Counter

import pandas as pd

from metrics import extract_mission_name


VAL_MISSIONS = {"55m-mission-6", "video6221957897232850802"}
TEST_MISSIONS = {"60-m-mission-8", "80m-mission-2"}


def main():
    parser = argparse.ArgumentParser(description="Audit UAV rooftop dataset and build mission-disjoint split.")
    parser.add_argument("--dataset-dir", required=True, help="Path to YOLO dataset root (train/val/test).")
    parser.add_argument("--out-split-dir", default="./dataset_mission_split", help="Output dir for mission-disjoint split.")
    parser.add_argument("--out-tables-dir", default="./outputs/tables", help="Directory to save audit CSV tables.")
    args = parser.parse_args()

    os.makedirs(args.out_tables_dir, exist_ok=True)

    records = []
    base_sets = {}
    for split in ["train", "val", "test"]:
        img_dir = os.path.join(args.dataset_dir, split, "images")
        lbl_dir = os.path.join(args.dataset_dir, split, "labels")
        files = sorted([f for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        bases = [f.split(".rf.")[0] for f in files]
        base_sets[split] = set(bases)
        mult_counts = Counter(Counter(bases).values())

        total_instances = 0
        for fname in files:
            lp = os.path.join(lbl_dir, os.path.splitext(fname)[0] + ".txt")
            if os.path.exists(lp):
                with open(lp, "r", encoding="utf-8") as fh:
                    total_instances += sum(1 for ln in fh if len(ln.strip().split()) >= 7)

        print(
            f"[{split.upper():5s}] Total: {len(files):3d} | Unique raw frames: {len(set(bases)):3d} | "
            f"Instances: {total_instances:4d} | Aug multiplicity: {dict(mult_counts)}"
        )

        for fname in files:
            records.append(
                {
                    "split": split,
                    "filename": fname,
                    "base_frame": fname.split(".rf.")[0],
                    "mission": extract_mission_name(fname),
                    "img_path": os.path.join(img_dir, fname),
                    "lbl_path": os.path.join(lbl_dir, os.path.splitext(fname)[0] + ".txt"),
                }
            )

    df = pd.DataFrame(records)
    print("\nExact base-frame overlap:")
    print("  Train & Val :", len(base_sets["train"] & base_sets["val"]))
    print("  Train & Test:", len(base_sets["train"] & base_sets["test"]))
    print("  Val & Test  :", len(base_sets["val"] & base_sets["test"]))

    mission_summary = df.groupby(["mission", "split"])["base_frame"].nunique().unstack(fill_value=0)
    mission_summary["total_unique_frames"] = mission_summary.sum(axis=1)
    mission_summary = mission_summary.sort_values("total_unique_frames", ascending=False)
    audit_csv = os.path.join(args.out_tables_dir, "exp1_dataset_mission_audit.csv")
    mission_summary.to_csv(audit_csv)
    print(f"Saved mission audit table -> {audit_csv}")

    # Build strictly leakage-free mission-disjoint split (225 deduplicated unique frames)
    if os.path.exists(args.out_split_dir):
        shutil.rmtree(args.out_split_dir)
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(args.out_split_dir, split, "images"), exist_ok=True)
        os.makedirs(os.path.join(args.out_split_dir, split, "labels"), exist_ok=True)

    dedup = df.drop_duplicates(subset=["base_frame"], keep="first").copy()

    def assign_split(mission: str) -> str:
        if mission in TEST_MISSIONS:
            return "test"
        if mission in VAL_MISSIONS:
            return "val"
        return "train"

    dedup["new_split"] = dedup["mission"].apply(assign_split)
    for _, row in dedup.iterrows():
        dst_img = os.path.join(args.out_split_dir, row["new_split"], "images", row["filename"])
        dst_lbl = os.path.join(
            args.out_split_dir, row["new_split"], "labels", os.path.splitext(row["filename"])[0] + ".txt"
        )
        shutil.copy2(row["img_path"], dst_img)
        if os.path.exists(row["lbl_path"]):
            shutil.copy2(row["lbl_path"], dst_lbl)

    data_yaml_path = os.path.join(args.out_split_dir, "data.yaml")
    with open(data_yaml_path, "w", encoding="utf-8") as fh:
        fh.write(
            f"path: {os.path.abspath(args.out_split_dir)}\n\n"
            "train: train/images\nval: val/images\ntest: test/images\n\n"
            "names:\n  0: solarpanel\n"
        )

    print("\n=== Leakage-Free Mission-Disjoint Split Built ===")
    for split in ["train", "val", "test"]:
        sub = dedup[dedup["new_split"] == split]
        print(
            f"  {split:5s}: {len(sub):3d} frames ({100.0 * len(sub) / len(dedup):5.2f}%) | "
            f"Missions: {sorted(sub['mission'].unique())}"
        )

    m_tr = set(dedup[dedup["new_split"] == "train"]["mission"])
    m_va = set(dedup[dedup["new_split"] == "val"]["mission"])
    m_te = set(dedup[dedup["new_split"] == "test"]["mission"])
    assert len(m_tr & m_va) == 0 and len(m_tr & m_te) == 0 and len(m_va & m_te) == 0
    print(f"VERIFIED: 0 shared flight missions across splits! data.yaml -> {data_yaml_path}")


if __name__ == "__main__":
    main()
