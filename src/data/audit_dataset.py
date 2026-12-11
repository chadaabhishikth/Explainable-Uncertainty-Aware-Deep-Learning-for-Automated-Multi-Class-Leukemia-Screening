"""Dataset integrity audit and hybrid leak-free 5-fold split generator."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def extract_slide_prefix(filename: str) -> tuple[str, bool]:
    """Extract slide-ID prefix and whether the file carries a slide identifier."""
    stem = Path(filename).stem
    prefix = stem.split("_")[0] if "_" in stem else stem
    has_slide_id = prefix.lower() != "image"
    return prefix, has_slide_id


def audit_and_split(config_path: Path) -> None:
    """Scan dataset images, verify integrity, and write leak-free 5-fold CSV."""
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    repo_root = config_path.resolve().parent.parent
    dataset_root = repo_root / cfg["paths"]["dataset_root"]
    splits_csv = repo_root / cfg["paths"]["splits_csv"]
    audit_json = repo_root / cfg["paths"]["audit_summary"]

    class_names: list[str] = cfg["data"]["class_names"]
    n_folds: int = int(cfg["data"]["n_folds"])
    seed: int = int(cfg["project"]["seed"])

    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_root}")

    records: list[dict] = []
    corrupt_files: list[dict] = []
    prefix_classes: dict[str, set[str]] = defaultdict(set)

    for label, cls_name in enumerate(class_names):
        cls_dir = dataset_root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(f"Expected class folder missing: {cls_dir}")

        for img_path in sorted(cls_dir.iterdir()):
            if not img_path.is_file():
                continue
            ext = img_path.suffix.lower()
            if ext not in VALID_EXTS:
                corrupt_files.append({"path": str(img_path), "reason": f"unsupported_ext:{ext}"})
                continue

            try:
                with Image.open(img_path) as im:
                    im.verify()
                with Image.open(img_path) as im:
                    width, height = im.size
                    mode = im.mode
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupt_files.append({"path": str(img_path), "reason": str(exc)})
                continue

            prefix, has_slide_id = extract_slide_prefix(img_path.name)
            if has_slide_id:
                prefix_classes[prefix].add(cls_name)

            records.append(
                {
                    "filepath": img_path.relative_to(repo_root).as_posix(),
                    "class_name": cls_name,
                    "label": label,
                    "ext": ext,
                    "width": width,
                    "height": height,
                    "mode": mode,
                    "slide_prefix": prefix,
                    "has_slide_id": has_slide_id,
                    "fold": -1,
                }
            )

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("No valid images found during audit.")

    # Hybrid split:
    # 1) Group-stratified split for slide-ID prefixed images (prevents same-slide leakage).
    slide_mask = df["has_slide_id"]
    if slide_mask.any():
        sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        slide_df = df.loc[slide_mask]
        for fold_idx, (_, val_idx) in enumerate(
            sgkf.split(slide_df, slide_df["label"], groups=slide_df["slide_prefix"])
        ):
            df.loc[slide_df.index[val_idx], "fold"] = fold_idx

    # 2) Stratified split for Image_* files lacking slide-IDs.
    no_slide_mask = ~slide_mask
    if no_slide_mask.any():
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        no_slide_df = df.loc[no_slide_mask]
        for fold_idx, (_, val_idx) in enumerate(skf.split(no_slide_df, no_slide_df["label"])):
            df.loc[no_slide_df.index[val_idx], "fold"] = fold_idx

    assert (df["fold"] >= 0).all(), "Some rows were not assigned a fold."

    splits_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(splits_csv, index=False)

    cross_class_prefixes = {
        p: sorted(classes) for p, classes in prefix_classes.items() if len(classes) > 1
    }
    resolution_counts = Counter(f"{w}x{h}" for w, h in zip(df["width"], df["height"]))
    fold_class_table = (
        pd.crosstab(df["fold"], df["class_name"])[class_names].to_dict(orient="index")
    )

    summary = {
        "total_valid_images": int(len(df)),
        "total_corrupt_or_skipped": int(len(corrupt_files)),
        "corrupt_files": corrupt_files,
        "class_counts": df["class_name"].value_counts().to_dict(),
        "slide_prefixed_images": int(slide_mask.sum()),
        "non_prefixed_images": int(no_slide_mask.sum()),
        "unique_slide_prefixes": int(df.loc[slide_mask, "slide_prefix"].nunique()),
        "cross_class_prefixes": cross_class_prefixes,
        "top_resolutions": dict(resolution_counts.most_common(10)),
        "image_modes": df["mode"].value_counts().to_dict(),
        "fold_class_distribution": fold_class_table,
    }

    with audit_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Audited {summary['total_valid_images']} valid images "
          f"({summary['total_corrupt_or_skipped']} corrupt/skipped).")
    print(f"Slide-prefixed: {summary['slide_prefixed_images']} "
          f"({summary['unique_slide_prefixes']} unique prefixes) | "
          f"No slide ID: {summary['non_prefixed_images']}")
    print(f"Cross-class prefixes kept in single folds: {cross_class_prefixes}")
    print("\nPer-fold class distribution:")
    print(pd.crosstab(df["fold"], df["class_name"])[class_names])
    print(f"\nSaved splits to: {splits_csv}")
    print(f"Saved audit summary to: {audit_json}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit dataset and generate 5-fold CV splits.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    args = parser.parse_args()
    audit_and_split(args.config)


if __name__ == "__main__":
    main()
