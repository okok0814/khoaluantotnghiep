"""Extract fine-tuned UniFashion (step 90,000) & FashionCLIP embeddings on active H&M articles.

Runs on a Colab GPU inside the original-code workspace prepared by
notebooks/52_4_HM_Embedding_Purchase_Correlation.ipynb.
1. Reads H&M tabular files (`articles.parquet`/`.csv`, `transactions_train.parquet`/`.csv`)
   and optional resized images (`odins0n/h-m-image-resizer-dataset-256x256`).
2. Selects the top-N (default 2,000) active articles in the last 28 transaction days,
   builds exact same-day basket co-purchase pairs, control pairs, and the Weeks 1-3 ->
   Week-4 temporal customer evaluation table (saving compact CSVs for CPU reproduction).
3. Encodes all selected articles with:
     * Fine-tuned UniFashion step 90,000 (`extract_target_features` + `extract_caption_features`)
     * Frozen pretrained FashionCLIP 2.0 (pinned revision 7e3ba62c...1b7) as domain control
   and writes `embeddings/hm_article_embeddings.npz` + SHA-256 manifests.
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

from src.hm_embedding_correlation import (
    build_copurchase_pairs,
    build_temporal_eval_table,
    index_hm_images,
    l2_normalize,
    sample_control_pairs,
    select_active_hm_window,
    sha256_file,
    terminal_log,
)

EXPECTED_CHECKPOINT_SHA256 = "1b41d1f442785030c51148b0538097b17fd1aec8b3d7653c0b4829adf448b9e5"
FASHIONCLIP_MODEL = "patrickjohncyh/fashion-clip"
FASHIONCLIP_REVISION = "7e3ba62ce16b379a1ab479346b66f192e76f51b7"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_table(path, columns=None):
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path, columns=columns)
    kwargs = {"dtype": {"article_id": str, "customer_id": str}}
    if columns is not None:
        kwargs["usecols"] = columns
    return pd.read_csv(path, **kwargs)


def find_table(hm_dir, stem):
    hm_dir = Path(hm_dir)
    for ext in (".parquet", ".csv"):
        direct = hm_dir / f"{stem}{ext}"
        if direct.is_file():
            return direct
    hits = sorted(hm_dir.rglob(f"{stem}.parquet")) + sorted(hm_dir.rglob(f"{stem}.csv"))
    require(len(hits) >= 1, f"Could not find {stem}.parquet or {stem}.csv under {hm_dir}")
    return hits[0]


def check_original_checkpoint(saved, reference_result, upstream, assets):
    """Exact same checkpoint & original-code identity check used in Weeks 44, 50, and 51."""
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


def encode_fashionclip(articles_df, image_paths, device, batch_size):
    """Encode H&M articles with frozen pretrained FashionCLIP 2.0 (pinned revision)."""
    from transformers import CLIPModel, CLIPProcessor

    print(f"Loading FashionCLIP ({FASHIONCLIP_MODEL} @ {FASHIONCLIP_REVISION[:12]})...", flush=True)
    processor = CLIPProcessor.from_pretrained(FASHIONCLIP_MODEL, revision=FASHIONCLIP_REVISION)
    model = CLIPModel.from_pretrained(FASHIONCLIP_MODEL, revision=FASHIONCLIP_REVISION).to(device)
    model.eval()

    texts = articles_df["description"].tolist()
    img_chunks, txt_chunks = [], []
    start = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch_txt = texts[i:i + batch_size]
            t_inputs = processor(text=batch_txt, return_tensors="pt", padding=True, truncation=True, max_length=77)
            t_inputs = {k: v.to(device) for k, v in t_inputs.items()}
            t_feat = model.get_text_features(**t_inputs).float().cpu().numpy()
            txt_chunks.append(t_feat)

            if image_paths is not None:
                pil_imgs = []
                for p in image_paths[i:i + batch_size]:
                    with Image.open(p) as im:
                        pil_imgs.append(im.convert("RGB"))
                i_inputs = processor(images=pil_imgs, return_tensors="pt")
                i_inputs = {k: v.to(device) for k, v in i_inputs.items()}
                i_feat = model.get_image_features(**i_inputs).float().cpu().numpy()
                img_chunks.append(i_feat)

            done = min(i + batch_size, len(texts))
            if done % (batch_size * 10) == 0 or done == len(texts):
                print(f"[FashionCLIP] encoded {done}/{len(texts)}", flush=True)

    txt_emb = l2_normalize(np.concatenate(txt_chunks, axis=0))
    img_emb = l2_normalize(np.concatenate(img_chunks, axis=0)) if image_paths is not None else None
    elapsed = time.monotonic() - start
    del model
    torch.cuda.empty_cache()
    return img_emb, txt_emb, elapsed


def extract(args):
    require(torch.cuda.is_available(), "Select a Colab GPU runtime")
    out_root = args.output
    emb_dir = out_root / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load H&M tabular files and optional images
    articles_path = find_table(args.hm_dir, "articles")
    tx_path = find_table(args.hm_dir, "transactions_train")
    print(f"Loading H&M metadata: {articles_path}", flush=True)
    articles_raw = read_table(articles_path)
    print(f"Loading H&M transactions: {tx_path}", flush=True)
    tx_raw = read_table(tx_path, columns=["t_dat", "customer_id", "article_id"])
    print(f"Raw H&M rows: articles={len(articles_raw):,}, transactions={len(tx_raw):,}", flush=True)

    image_index = index_hm_images(args.images_dir) if args.images_dir is not None else {}
    use_images = bool(image_index)
    print(f"Indexed H&M images: {len(image_index):,} (multimodal={use_images})", flush=True)
    if args.require_images:
        require(use_images, f"No H&M images found under {args.images_dir}")

    # 2) Active 28-day window, top-N articles, basket co-purchases, controls, temporal split
    art_sub, tx_sub, hist_tx, fut_tx, window_meta = select_active_hm_window(
        tx_raw, articles_raw, image_index=image_index,
        window_days=args.window_days, future_days=args.future_days,
        top_n=args.top_n, require_images=use_images,
    )
    print("Active window:", json.dumps(window_meta), flush=True)

    copurchase_df, all_copurchased_set, basket_stats = build_copurchase_pairs(
        tx_sub, art_sub, min_co_count=args.min_co_count, max_basket_size=args.max_basket_size,
    )
    print("Basket co-purchase stats:", json.dumps(basket_stats), flush=True)
    print("Pair types:", copurchase_df["pair_type"].value_counts().to_dict() if len(copurchase_df) else {}, flush=True)

    ctrl_global_df, ctrl_same_group_df = sample_control_pairs(
        art_sub, all_copurchased_set,
        n_global=args.control_pairs, n_same_group=args.control_pairs, seed=args.seed,
    )
    temporal_df = build_temporal_eval_table(hist_tx, fut_tx, max_customers=args.max_customers, seed=args.seed)
    print(f"Controls: global={len(ctrl_global_df)}, same_group={len(ctrl_same_group_df)} | "
          f"temporal customers={len(temporal_df)}", flush=True)

    # Compute Weeks 1-3 history item popularity for popularity-matched temporal negative sampling
    hist_counts = hist_tx["article_id"].value_counts()
    art_sub["tx_count_hist_21d"] = art_sub["article_id"].map(hist_counts).fillna(0).astype(int)

    # Persist compact tabular files so CPU reproduction never needs the 31M-row H&M raw table
    keep_cols = [
        "article_id", "product_code", "prod_name", "product_type_name", "product_group_name",
        "graphical_appearance_name", "colour_group_name", "index_group_name", "section_name",
        "garment_group_name", "tx_count_28d", "tx_count_hist_21d", "description",
    ]
    keep_cols = [c for c in keep_cols if c in art_sub.columns]
    art_sub[keep_cols].to_csv(out_root / "hm_active_articles.csv", index=False)
    copurchase_df.to_csv(out_root / "hm_copurchase_pairs.csv", index=False)
    ctrl_global_df.to_csv(out_root / "hm_control_global_pairs.csv", index=False)
    ctrl_same_group_df.to_csv(out_root / "hm_control_same_group_pairs.csv", index=False)
    temporal_df.to_csv(out_root / "hm_temporal_eval_customers.csv", index=False)

    dataset_summary = {
        "raw_articles": int(len(articles_raw)),
        "raw_transactions": int(len(tx_raw)),
        "indexed_images": int(len(image_index)),
        "window": window_meta,
        "baskets": basket_stats,
        "pair_type_counts": copurchase_df["pair_type"].value_counts().to_dict() if len(copurchase_df) else {},
        "control_global_pairs": int(len(ctrl_global_df)),
        "control_same_group_pairs": int(len(ctrl_same_group_df)),
        "temporal_eval_customers": int(len(temporal_df)),
    }
    (out_root / "hm_dataset_summary.json").write_text(json.dumps(dataset_summary, indent=2), encoding="utf-8")

    # Free raw 31M-row dataframe before loading GPU checkpoints
    del tx_raw, articles_raw, tx_sub, hist_tx, fut_tx

    # 3) Verify fine-tuned UniFashion step-90,000 checkpoint & encode
    image_paths = [image_index[a] for a in art_sub["article_id"]] if use_images else None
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

    uf_img_chunks, uf_txt_chunks = [], []
    descriptions = art_sub["description"].tolist()
    t0 = time.monotonic()
    with torch.inference_mode():
        for i in range(0, len(descriptions), args.batch_size):
            captions = [clean_caption(t) for t in descriptions[i:i + args.batch_size]]
            with autocast_context(device, config["precision"]):
                txt_feats = model.extract_caption_features(captions)
                uf_txt_chunks.append(txt_feats.float().cpu().numpy())
                if image_paths is not None:
                    imgs = []
                    for p in image_paths[i:i + args.batch_size]:
                        with Image.open(p) as im:
                            imgs.append(transform(im.convert("RGB")))
                    toks, _ = model.extract_target_features(torch.stack(imgs).to(device))
                    pooled = torch.nn.functional.normalize(toks.float().mean(dim=1), dim=-1)
                    uf_img_chunks.append(pooled.cpu().numpy())
            done = min(i + args.batch_size, len(descriptions))
            if done % (args.batch_size * 10) == 0 or done == len(descriptions):
                print(f"[UniFashion] encoded {done}/{len(descriptions)}", flush=True)

    uf_txt = l2_normalize(np.concatenate(uf_txt_chunks, axis=0))
    uf_img = l2_normalize(np.concatenate(uf_img_chunks, axis=0)) if image_paths is not None else None
    uf_seconds = time.monotonic() - t0
    del model
    torch.cuda.empty_cache()

    # 4) Frozen FashionCLIP 2.0 domain control
    fc_img, fc_txt, fc_seconds = encode_fashionclip(art_sub, image_paths, device, batch_size=args.batch_size)

    # 5) Persist compressed NPZ + extraction manifest
    arrays = {
        "article_ids": np.array(art_sub["article_id"].tolist()),
        "unifashion_text": uf_txt.astype(np.float32),
        "fashionclip_text": fc_txt.astype(np.float32),
    }
    if uf_img is not None:
        arrays["unifashion_image"] = uf_img.astype(np.float32)
        arrays["fashionclip_image"] = fc_img.astype(np.float32)
    for k, arr in arrays.items():
        if k != "article_ids":
            require(arr.shape[0] == len(art_sub), f"Row mismatch in {k}")
            require(np.isfinite(arr).all(), f"Non-finite values in {k}")

    npz_path = emb_dir / "hm_article_embeddings.npz"
    np.savez_compressed(npz_path, **arrays)

    manifest = {
        "task": "Week 20 (calendar week 52): H&M embedding-purchase correlation note",
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": checkpoint_sha,
        **training_progress,
        "fashionclip_control": {"model": FASHIONCLIP_MODEL, "revision": FASHIONCLIP_REVISION},
        "precision": config["precision"],
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "multimodal_images_used": bool(use_images),
        "articles": int(len(art_sub)),
        "arrays": {k: list(v.shape) for k, v in arrays.items() if k != "article_ids"},
        "embeddings_sha256": sha256_file(npz_path),
        "model_load": {"matched_keys": load_report.get("matched_keys")},
        "code_sha256": {
            p.name: sha256_file(p)
            for p in (Path(__file__), ROOT / "src/hm_embedding_correlation.py")
        },
        "encoding_seconds": {"unifashion": uf_seconds, "fashionclip": fc_seconds},
    }
    (emb_dir / "extraction_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (emb_dir / "status.json").write_text(
        json.dumps({"status": "extraction_completed", "articles": int(len(art_sub)), "multimodal": bool(use_images)}, indent=2),
        encoding="utf-8",
    )
    print(f"EXTRACTION COMPLETED | saved {npz_path} ({npz_path.stat().st_size:,} bytes)", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--reference-result", type=Path, required=True,
                   help="completion_inputs/base/unifashion_image_caption_score.json")
    p.add_argument("--hm-dir", type=Path, required=True,
                   help="Folder containing H&M articles.parquet/csv and transactions_train.parquet/csv")
    p.add_argument("--images-dir", type=Path, default=None,
                   help="Optional folder containing resized H&M images (e.g. 256x256)")
    p.add_argument("--require-images", action="store_true",
                   help="Fail if no H&M images are found under --images-dir")
    p.add_argument("--output", type=Path, default=ROOT / "logs/week52_hm_embedding_correlation")
    p.add_argument("--window-days", type=int, default=28)
    p.add_argument("--future-days", type=int, default=7)
    p.add_argument("--top-n", type=int, default=2000)
    p.add_argument("--min-co-count", type=int, default=3)
    p.add_argument("--max-basket-size", type=int, default=20)
    p.add_argument("--control-pairs", type=int, default=20000)
    p.add_argument("--max-customers", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--expected-checkpoint-sha256", default=EXPECTED_CHECKPOINT_SHA256)
    p.add_argument("--upstream", type=Path, default=ROOT / "third_party/UniFashion")
    p.add_argument("--assets", type=Path, default=ROOT / "checkpoints/unifashion")
    args = p.parse_args()
    with terminal_log(args.output / "terminal_logs", "ex1-extract-hm-embeddings"):
        extract(args)


if __name__ == "__main__":
    main()
