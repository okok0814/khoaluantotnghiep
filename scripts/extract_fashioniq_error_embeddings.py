"""Extract fine-tuned UniFashion (step 90,000) embeddings on FashionIQ validation images.

Runs on a Colab GPU inside the original-code workspace prepared by
notebooks/51_5_FashionIQ_Error_Analysis_tSNE_UMAP.ipynb. Encodes:
  * 1,000 exclusive validation gallery images per category (dress, shirt, toptee; seed 42),
  * all 121 shirt ∩ toptee cross-category overlap items,
  * any extra unique images referenced by the 8 annotated error cases (ref, target, top-1..3).

For every image, stores the mean-pooled L2-normalized 256-D projected Q-Former
target embedding (`extract_target_features`) in `fashioniq_val_embeddings.npz`.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from PIL import Image
import torch

from src.fashioniq_error_analysis import (
    ANNOTATED_ERROR_CASES,
    build_embedding_sample_table,
    load_galleries,
    sha256_file,
    terminal_log,
)

EXPECTED_CHECKPOINT_SHA256 = "1b41d1f442785030c51148b0538097b17fd1aec8b3d7653c0b4829adf448b9e5"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_original_checkpoint(saved, reference_result, upstream, assets):
    """Exact same checkpoint & source identity check used in Week 50 / Week 44."""
    from src.fashioniq_evaluation import digest
    from scripts.evaluate_unifashion_final import restore_source_line_endings

    ref = json.loads(Path(reference_result).read_text(encoding="utf-8"))["provenance"]
    require(saved["fingerprint"] == ref["training_fingerprint"], "Wrong original-run fingerprint")
    require(saved["config"] == ref["training_config"], "Wrong original-run config")
    require(len(saved["history"]) == 90000 and len(saved["epochs"]) == 10 and saved["cursor"] == [10, 0],
            "Expected the completed step90000 checkpoint")
    require(not any(k.startswith("attention_fusion.") for k in saved["model"]),
            "This is an attention-fusion checkpoint, not the original UniFashion run")
    for name, expected in saved["fingerprint"]["code"].items():
        candidates = [ROOT / sub / name for sub in ("src", "scripts") if (ROOT / sub / name).is_file()]
        require(len(candidates) == 1 and digest(candidates[0]) == expected,
                f"Original training code changed: {name}. Extract original_code.zip, not current main.")
    manifest_path = Path(assets) / "download_manifest.json"
    require(digest(manifest_path) == saved["fingerprint"]["assets_manifest"], "Use the original assets manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest["files"]:
        name = record["path"].replace("\\", "/")
        if name.startswith("third_party/UniFashion/src/"):
            path = (Path(upstream) / name.removeprefix("third_party/UniFashion/")).resolve()
            require(path.is_relative_to(Path(upstream).resolve()), "Unsafe upstream source path")
            restore_source_line_endings(path, record["sha256"])
        if name.startswith("checkpoints/unifashion/bert-base-uncased/"):
            require(digest(Path(assets) / "bert-base-uncased" / Path(name).name) == record["sha256"],
                    "Tokenizer/config asset differs: " + name)


def collect_error_case_asins(image_score_csv):
    df = pd.read_csv(image_score_csv).set_index("triplet_id")
    extra = {}
    for spec in ANNOTATED_ERROR_CASES:
        row = df.loc[spec["triplet_id"]]
        cat = spec["category"]
        for asin in [row["candidate"], row["target"]] + json.loads(row["top50"])[:3]:
            extra.setdefault(str(asin), cat)
    return extra


def extract(args):
    require(torch.cuda.is_available(), "Select a Colab GPU runtime")
    args.output.mkdir(parents=True, exist_ok=True)

    galleries = load_galleries(args.galleries_dir)
    extra_case_asins = collect_error_case_asins(args.image_score_csv) if args.image_score_csv.is_file() else {}
    items = build_embedding_sample_table(
        galleries,
        per_category=args.per_category,
        seed=args.seed,
        extra_case_asins=extra_case_asins,
        include_overlaps=True,
    )
    print(f"Sampling summary: total={len(items)} | by group={items.sample_group.value_counts().to_dict()} | "
          f"by category={items.category.value_counts().to_dict()}", flush=True)

    manifest = json.loads(args.images_manifest.read_text(encoding="utf-8"))
    image_paths = []
    for asin in items["asin"]:
        require(asin in manifest, f"Missing ASIN in images_manifest.json: {asin}")
        path = args.images_dir / manifest[asin]["file"]
        require(path.is_file(), f"Missing FashionIQ image file: {path}")
        image_paths.append(path)
    print(f"PASS | verified {len(image_paths)} FashionIQ image paths", flush=True)

    print("Hashing step90000 checkpoint...", flush=True)
    checkpoint_sha = sha256_file(args.checkpoint)
    require(checkpoint_sha == args.expected_checkpoint_sha256,
            f"Checkpoint SHA-256 {checkpoint_sha} is not the verified step90000 checkpoint")
    print("PASS | checkpoint SHA-256", checkpoint_sha, flush=True)

    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    check_original_checkpoint(saved, args.reference_result, args.upstream, args.assets)
    print("PASS | original-run fingerprint, config, code and assets", flush=True)

    from src.unifashion_runtime import build_model
    from src.unifashion_training import load_trainable_state
    from src.unifashion_sanity_data import preprocess
    from src.unifashion_tuning import progress
    from scripts.train_unifashion_sanity import autocast_context

    config = saved["config"]
    device = torch.device("cuda")
    torch.manual_seed(config["seed"])
    model, load_report = build_model(args.upstream, args.assets, config, device)
    load_trainable_state(model, saved["model"])
    training_progress = progress(saved)
    del saved
    model.eval()
    model.maybe_autocast = lambda *a, **kw: autocast_context(device, config["precision"])
    transform = preprocess(config)

    pooled_chunks = []
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(image_paths), args.batch_size):
            batch_paths = image_paths[i:i + args.batch_size]
            batch_imgs = []
            for path in batch_paths:
                with Image.open(path) as im:
                    batch_imgs.append(transform(im.convert("RGB")))
            with autocast_context(device, config["precision"]):
                tokens, _ = model.extract_target_features(torch.stack(batch_imgs).to(device))
            # Mean-pool the 32 projected Q-Former tokens and L2-normalize to 256-D unit vector.
            pooled = tokens.float().mean(dim=1)
            pooled = torch.nn.functional.normalize(pooled, dim=-1)
            pooled_chunks.append(pooled.cpu().numpy())
            done = min(i + args.batch_size, len(image_paths))
            if done % (args.batch_size * 10) == 0 or done == len(image_paths):
                elapsed = time.monotonic() - start
                print(f"encoded {done}/{len(image_paths)} ({done / max(elapsed, 1e-3):.1f} img/s)", flush=True)

    embeddings = np.concatenate(pooled_chunks, axis=0).astype(np.float32)
    require(embeddings.shape[0] == len(items), "Embedding row count mismatch")
    require(np.isfinite(embeddings).all(), "Non-finite embedding values detected")
    require(np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-3), "Embeddings are not L2-normalized")
    elapsed = time.monotonic() - start
    print(f"Extracted embeddings {embeddings.shape} in {elapsed:.1f}s", flush=True)

    npz_path = args.output / "fashioniq_val_embeddings.npz"
    np.savez_compressed(
        npz_path,
        asins=np.array(items["asin"].tolist()),
        categories=np.array(items["category"].tolist()),
        sample_groups=np.array(items["sample_group"].tolist()),
        embeddings=embeddings,
    )
    items.to_csv(args.output / "embedding_items.csv", index=False)

    extraction_manifest = {
        "task": "Week 19 (calendar week 51): FashionIQ validation embeddings for t-SNE/UMAP",
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": checkpoint_sha,
        **training_progress,
        "precision": config["precision"],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "encoder": {
            "method": "extract_target_features -> mean over 32 projected Q-Former tokens -> L2-normalize",
            "embedding_dim": int(embeddings.shape[1]),
            "image_size": config.get("image_size"),
        },
        "sampling": {
            "per_category_exclusive": int(args.per_category),
            "seed": int(args.seed),
            "total_items": int(len(items)),
            "group_counts": items["sample_group"].value_counts().to_dict(),
            "category_counts": items["category"].value_counts().to_dict(),
        },
        "embeddings_sha256": sha256_file(npz_path),
        "model_load": {"matched_keys": load_report.get("matched_keys")},
        "code_sha256": {
            p.name: sha256_file(p)
            for p in (Path(__file__), ROOT / "src/fashioniq_error_analysis.py")
        },
        "encoding_seconds": elapsed,
    }
    (args.output / "extraction_manifest.json").write_text(json.dumps(extraction_manifest, indent=2), encoding="utf-8")
    (args.output / "status.json").write_text(
        json.dumps({"status": "extraction_completed", "items": int(len(items)), "checkpoint_sha256": checkpoint_sha}, indent=2),
        encoding="utf-8",
    )
    print("EXTRACTION COMPLETED", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference-result", type=Path, required=True,
                   help="completion_inputs/base/unifashion_image_caption_score.json")
    p.add_argument("--galleries-dir", type=Path, default=ROOT / "data/galleries")
    p.add_argument("--images-manifest", type=Path, default=ROOT / "data/images_manifest.json")
    p.add_argument("--images-dir", type=Path, default=ROOT / "images")
    p.add_argument("--image-score-csv", type=Path,
                   default=ROOT / "logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results/unifashion_image_score_per_query.csv")
    p.add_argument("--output", type=Path, default=ROOT / "logs/week51_fashioniq_error_analysis/embeddings")
    p.add_argument("--per-category", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--expected-checkpoint-sha256", default=EXPECTED_CHECKPOINT_SHA256)
    p.add_argument("--upstream", type=Path, default=ROOT / "third_party/UniFashion")
    p.add_argument("--assets", type=Path, default=ROOT / "checkpoints/unifashion")
    args = p.parse_args()
    with terminal_log(args.output.parent / "terminal_logs", "ex2-extract-fashioniq-embeddings"):
        extract(args)


if __name__ == "__main__":
    main()
