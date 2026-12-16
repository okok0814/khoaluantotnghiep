"""Encode the locked compatibility crops with the fine-tuned UniFashion step90000 checkpoint.

Runs on a Colab GPU inside the original-code workspace prepared by
notebooks/50_6_Compatibility_Scoring_FineTuned_UniFashion.ipynb. For every
crop used by the teammate's calibration/held-out pairs it stores:
  * 32 projected Q-former image tokens (UniFashion target-image encoder),
  * the projected caption feature of a role-specific attribute description.
Outputs go to --output: item_embeddings.npz, items.csv,
extraction_manifest.json, status.json and a terminal log.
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
import torch
from PIL import Image

from src.compatibility_model import (build_item_table, load_locked_pairs, parse_label_file,
                                     sha256_file, terminal_log)

EXPECTED_CHECKPOINT_SHA256 = "1b41d1f442785030c51148b0538097b17fd1aec8b3d7653c0b4829adf448b9e5"
LABEL_FILES = ("shape_anno_all.txt", "fabric_ann.txt", "pattern_ann.txt")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def find_label_files(root):
    found = {}
    for name in LABEL_FILES:
        hits = sorted(Path(root).rglob(name))
        require(len(hits) == 1, f"Expected exactly one {name} under {root}, found {len(hits)}")
        found[name] = hits[0]
    return found


def check_original_checkpoint(saved, reference_result, upstream, assets):
    """Same identity checks as scripts/evaluate_unifashion_final.py (original run, step90000)."""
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


def extract(args):
    require(torch.cuda.is_available(), "Select a Colab GPU runtime")
    args.output.mkdir(parents=True, exist_ok=True)

    # 1) Locked pairs, reviewed crops and attribute descriptions (CPU, before loading weights).
    pairs = load_locked_pairs(args.pairs_dir)
    review = pd.read_csv(args.pairs_dir / "crop_review.csv", dtype={"product_id": str})
    label_paths, labels = {}, {}
    if args.deepfashion_dir is not None:
        label_paths = find_label_files(args.deepfashion_dir)
        labels = {n: parse_label_file(p) for n, p in label_paths.items()}
    else:
        print("WARNING | --deepfashion-dir not given: descriptions use gender + category only", flush=True)
    items = build_item_table(pairs, review, labels.get("shape_anno_all.txt"),
                             labels.get("fabric_ann.txt"), labels.get("pattern_ann.txt"))
    print(f"Items: {len(items)} crops | roles {items.role.value_counts().to_dict()} | "
          f"splits {items.split.value_counts().to_dict()}", flush=True)
    print("Attributes per description:", items.n_attributes.value_counts().sort_index().to_dict(), flush=True)
    for row in items.head(4).itertuples():
        print(f"  {row.role:6s} {row.image} -> {row.description}", flush=True)

    # 2) Every crop must be byte-identical to the one the teammate labelled.
    crop_paths = []
    for row in items.itertuples():
        path = args.crops_dir / row.crop_file
        require(path.is_file(), f"Missing crop: {path}")
        require(sha256_file(path) == row.key, f"Crop hash mismatch: {path}")
        crop_paths.append(path)
    print(f"PASS | {len(crop_paths)} crop SHA-256 values match crop_review.csv", flush=True)

    # 3) Fine-tuned checkpoint identity.
    print("Hashing checkpoint...", flush=True)
    checkpoint_sha = sha256_file(args.checkpoint)
    require(checkpoint_sha == args.expected_checkpoint_sha256,
            f"Checkpoint SHA-256 {checkpoint_sha} is not the verified step90000 checkpoint")
    print("PASS | checkpoint SHA-256", checkpoint_sha, flush=True)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    check_original_checkpoint(saved, args.reference_result, args.upstream, args.assets)
    print("PASS | original-run fingerprint, config, code and assets", flush=True)

    # Import model code only after the source identity is established.
    from src.unifashion_runtime import build_model
    from src.unifashion_training import load_trainable_state
    from src.unifashion_sanity_data import clean_caption, preprocess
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

    # 4) Encode crops and descriptions.
    tokens, texts = [], []
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(items), args.batch_size):
            batch_paths = crop_paths[i:i + args.batch_size]
            images = []
            for path in batch_paths:
                with Image.open(path) as im:
                    images.append(transform(im.convert("RGB")))
            captions = [clean_caption(t) for t in items.description.iloc[i:i + args.batch_size]]
            with autocast_context(device, config["precision"]):
                image_feats, _ = model.extract_target_features(torch.stack(images).to(device))
                text_feats = model.extract_caption_features(captions)
            tokens.append(image_feats.float().cpu().numpy())
            texts.append(text_feats.float().cpu().numpy())
            print(f"encoded {min(i + args.batch_size, len(items))}/{len(items)}", flush=True)
    tokens, texts = np.concatenate(tokens), np.concatenate(texts)
    require(tokens.shape[0] == texts.shape[0] == len(items), "Embedding count mismatch")
    require(np.isfinite(tokens).all() and np.isfinite(texts).all(), "Non-finite embeddings")
    require(np.allclose(np.linalg.norm(texts, axis=1), 1, atol=1e-3), "Text features are not normalised")
    print(f"image tokens {tokens.shape} | text {texts.shape} | {time.monotonic() - start:.1f}s", flush=True)

    # 5) Persist.
    np.savez_compressed(args.output / "item_embeddings.npz", keys=np.array(items.key.tolist()),
                        image_tokens=tokens.astype(np.float32), text=texts.astype(np.float32))
    items.to_csv(args.output / "items.csv", index=False)
    manifest = {
        "task": "Week 18 (calendar week 50): compatibility scoring with fine-tuned embeddings",
        "checkpoint": args.checkpoint.name, "checkpoint_sha256": checkpoint_sha, **training_progress,
        "precision": config["precision"], "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
        "encoder": {"image": "extract_target_features: 32 projected Q-former tokens, L2-normalised",
                    "text": "extract_caption_features: projected [CLS], L2-normalised",
                    "max_txt_len": config.get("max_txt_len"), "image_size": config.get("image_size")},
        "descriptions": "role-specific DeepFashion-MultiModal attributes" if label_paths else "gender + category only",
        "label_files_sha256": {n: sha256_file(p) for n, p in label_paths.items()},
        "pair_files_sha256_lf": {s: sha256_file(args.pairs_dir / f, normalize_newlines=True)
                                 for s, f in (("calibration", "calibration_pairs.csv"),
                                              ("held-out", "held_out_pairs.csv"))},
        "items": len(items), "embedding_dim": int(texts.shape[1]), "query_tokens": int(tokens.shape[1]),
        "embeddings_sha256": sha256_file(args.output / "item_embeddings.npz"),
        "model_load": {"matched_keys": load_report.get("matched_keys")},
        "code_sha256": {p.name: sha256_file(p) for p in (Path(__file__), ROOT / "src/compatibility_model.py")},
        "encoding_seconds": time.monotonic() - start,
    }
    (args.output / "extraction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.output / "status.json").write_text(json.dumps(
        {"status": "extraction_completed", "items": len(items), "checkpoint_sha256": checkpoint_sha}, indent=2))
    print("EXTRACTION COMPLETED", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference-result", type=Path, required=True,
                   help="completion_inputs/base/unifashion_image_caption_score.json")
    p.add_argument("--pairs-dir", type=Path, default=ROOT / "logs/week50_compatibility_evaluation")
    p.add_argument("--crops-dir", type=Path, required=True)
    p.add_argument("--deepfashion-dir", type=Path, default=None,
                   help="Folder containing shape_anno_all.txt, fabric_ann.txt and pattern_ann.txt")
    p.add_argument("--output", type=Path, default=ROOT / "logs/week50_compatibility_scoring/embeddings")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--expected-checkpoint-sha256", default=EXPECTED_CHECKPOINT_SHA256)
    p.add_argument("--upstream", type=Path, default=ROOT / "third_party/UniFashion")
    p.add_argument("--assets", type=Path, default=ROOT / "checkpoints/unifashion")
    args = p.parse_args()
    with terminal_log(args.output.parent / "terminal_logs", "ex1-extract-embeddings"):
        extract(args)


if __name__ == "__main__":
    main()
