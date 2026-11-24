"""Equal-update visual-backbone adaptation and resumable full-validation scoring."""
import argparse
import importlib.metadata
import json
import random
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from PIL import Image
import torch
from src.fashioniq_evaluation import CATEGORIES, digest, protocol, rank_batch, save_result
from src.paper_comparison import identity, lock_run, write_json
from src.unifashion_sanity_data import UniFashionSanityDataset, collate, clean_caption, preprocess
from src.unifashion_training import make_batches, atomic_save
from src.unifashion_backbone_ablation import (
    adaptation_state, build_adaptation, load_adapted, verify_assets, verify_parent,
    parent_embedding_diagnostics, LOADER_VERSION,
)

REFERENCE = ROOT / 'logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results/unifashion_image_score.json'
EVAL_DATA = ROOT / 'logs/week41_fashioniq_evaluation/evaluation_data'
CODE = ['scripts/run_unifashion_backbone_ablation.py', 'src/unifashion_backbone_ablation.py',
        'src/paper_model_adapters.py', 'src/paper_comparison.py', 'src/fashioniq_evaluation.py',
        'src/unifashion_sanity_data.py', 'src/fashioniq_unifashion_dataset.py', 'src/unifashion_training.py']
METHODS = ('image_score', 'image_caption_score')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state():
    np_state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [np_state[0], np_state[1].tolist(), *np_state[2:]],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    x = state['numpy']
    np.random.set_state((x[0], np.array(x[1], dtype=np.uint32), *x[2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def plans(targets, config):
    result, epoch = [], 0
    while len(result) < config['steps']:
        batches, dropped = make_batches(targets, config['batch_size'], config['seed'], epoch)
        if dropped or not batches:
            raise ValueError('Expected complete fixed batches; do not silently drop training queries')
        result.extend(batches)
        epoch += 1
    return result[:config['steps']]


def train_update(model, optimizer, batch, max_grad_norm):
    optimizer.zero_grad(set_to_none=True)
    losses = model(batch)
    if set(losses) != {'loss_itc', 'loss_itm', 'loss_ttc'}:
        raise ValueError('Unexpected UniFashion training objective')
    total = sum(losses.values())
    if not torch.isfinite(total):
        raise FloatingPointError('Nonfinite loss; previous durable checkpoint is preserved')
    total.backward()
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                        max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return {**{k: float(v.detach()) for k, v in losses.items()}, 'loss': float(total.detach()),
            'grad_norm': float(norm)}


def prepare(a):
    config = json.loads(a.config.read_text())
    if (config['precision'] != 'fp32' or config['batch_size'] != 2 or config['image_size'] != 224
            or config['steps'] < 1 or config['checkpoint_every_steps'] < 1
            or config['eval_batch_size'] < 1
            or config['backbones'] != ['eva_g', 'resnet50', 'clip', 'fashionclip']):
        raise ValueError('Use the controlled FP32/batch-2/224px four-arm configuration')
    print('Checking original checkpoint, source and audited data...', flush=True)
    parent, ref = verify_parent(a.parent, a.reference)
    parent_diagnostics = parent_embedding_diagnostics(parent['model'])
    print('Actual parent embedding/decoder check:', json.dumps(parent_diagnostics), flush=True)
    verify_assets(a.assets, a.upstream, ref)
    if digest(a.data_dir/'data_audit.json') != ref['training_fingerprint']['data_audit']:
        raise ValueError('Use the original full-data bundle')
    audit = json.loads((a.data_dir/'data_audit.json').read_text())
    for name, expected in audit['files'].items():
        if digest(a.data_dir/name) != expected:
            raise ValueError('Audited input changed: ' + name)
    queries, galleries, fingerprint = protocol(a.eval_data)
    reference = json.loads(a.reference.read_text())
    if fingerprint != reference['protocol'] or len(queries) != 6016:
        raise ValueError('Expected identical full FashionIQ validation protocol')
    caption_sha = digest(a.eval_data/'gallery_captions.json')
    if caption_sha != ref['gallery_captions_sha256']:
        raise ValueError('Released gallery captions changed')
    train = UniFashionSanityDataset(a.data_dir/'train.csv', a.images_dir, config, require_unique_targets=False)
    if len(train) != 18000:
        raise ValueError('Expected all 18000 training queries')
    manifest = json.loads((a.data_dir/'images_manifest.json').read_text())
    train_ids = set(train.data.candidate) | set(train.data.target)
    ids = train_ids | set().union(*map(set, galleries.values()))
    print(f'Verifying {len(ids)} source images (before every resumed process)...', flush=True)
    for name in sorted(ids):
        path = a.images_dir/manifest[name]['file']
        if digest(path) != manifest[name]['sha256']:
            raise ValueError('Image content differs: ' + name)
        if name in train_ids:
            if train._image_path(name).resolve() != path.resolve():
                raise ValueError('Training loader would read another image: ' + name)
    batch_plan = plans(train.data.target.tolist(), config)
    # Resolve floating model IDs once, then freeze the full revisions across sessions/arms.
    a.experiment.mkdir(parents=True, exist_ok=True)
    revisions_file = a.experiment/'backbone_revisions.json'
    if revisions_file.exists():
        revisions = json.loads(revisions_file.read_text())
    else:
        from huggingface_hub import HfApi
        revisions = {k: {'model': config[k]['model'], 'requested': config[k]['revision'],
                         'revision': HfApi().model_info(config[k]['model'], revision=config[k]['revision']).sha}
                     for k in ('clip', 'fashionclip')}
        write_json(revisions_file, revisions)
    for k in ('clip', 'fashionclip'):
        if (revisions[k]['model'] != config[k]['model'] or revisions[k]['requested'] != config[k]['revision']
                or len(revisions[k]['revision']) != 40):
            raise ValueError('Backbone registry changed; use a new experiment directory')
    specification = {'config': config, 'loader_version': LOADER_VERSION,
                     'parent_sha256': ref['checkpoint_sha256'],
                     'data_audit_sha256': ref['training_fingerprint']['data_audit'],
                     'assets_manifest_sha256': ref['training_fingerprint']['assets_manifest'],
                     'batch_plan_sha256': identity(batch_plan), 'protocol': fingerprint,
                     'gallery_captions_sha256': caption_sha, 'backbone_revisions': revisions,
                     'code_sha256': {n: digest(ROOT/n) for n in CODE},
                     'software': {n: importlib.metadata.version(n) for n in
                                  ('torch', 'torchvision', 'transformers', 'numpy', 'Pillow')}}
    spec_file = a.experiment/'experiment_spec.json'
    if spec_file.exists() and json.loads(spec_file.read_text()) != specification:
        raise ValueError('Experiment inputs, code or software changed; restore them or use a NEW experiment directory')
    write_json(spec_file, specification)
    write_json(a.experiment/'parent_checkpoint_diagnostics.json', {
        'checkpoint_sha256': ref['checkpoint_sha256'], **parent_diagnostics})
    return config, parent, train, batch_plan, queries, galleries, fingerprint, manifest, specification


def checkpoint_status(a, spec, history, path):
    done = len(history)
    write_json(a.experiment/a.backbone/'status.json', {
        'status': 'training_completed' if done == spec['config']['steps'] else 'training_partial',
        'completed_steps': done, 'planned_steps': spec['config']['steps'],
        'samples_seen': done*spec['config']['batch_size'], 'parent_steps': 90000,
        'checkpoint': path.name, 'checkpoint_sha256': digest(path),
        'training_history_sha256': digest(a.experiment/a.backbone/'training_history.csv'),
        'experiment_id': identity(spec)})


def train_model(a, model, config, dataset, batch_plan, spec, report):
    folder = a.experiment/a.backbone
    checkpoint = folder/'last.pt'
    stop = config['steps'] if a.stop_after_steps is None else a.stop_after_steps
    if not 0 < stop <= config['steps']:
        raise ValueError('--stop-after-steps must be an absolute update between 1 and planned steps')
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=config['learning_rate'], weight_decay=config['weight_decay'], betas=tuple(config['betas']), eps=config['eps'])
    history = []
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        if saved['experiment_id'] != identity(spec) or saved['backbone'] != a.backbone:
            raise ValueError('Resume checkpoint belongs to another experiment')
        load_adapted(model, saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        history = saved['history']
        if len(history) != saved['completed_steps'] or len(history) > config['steps']:
            raise ValueError('Checkpoint progress inconsistent')
        restore_rng(saved['rng'])
        del saved
        print(f'Resuming after saved adaptation step {len(history)}; next step {len(history)+1}', flush=True)
    if len(history) >= stop:
        # Recover metadata if the previous runtime ended just after the atomic checkpoint write.
        pd.DataFrame(history).to_csv(folder/'training_history.csv', index=False)
        checkpoint_status(a, spec, history, checkpoint)
        print(f'Already at {len(history)}. Increase --stop-after-steps to continue.', flush=True)
        return
    model.train()
    model.visual_encoder.eval()
    for i in range(len(history), stop):
        started = time.monotonic()
        batch = collate([dataset[j] for j in batch_plan[i]])
        batch = {k: v.to('cuda') if torch.is_tensor(v) else v for k, v in batch.items()}
        row = train_update(model, optimizer, batch, config['max_grad_norm'])
        torch.cuda.synchronize()
        row.update(step=i+1, update_seconds=time.monotonic()-started,
                   peak_vram_gib=torch.cuda.max_memory_allocated()/2**30)
        history.append(row)
        if (i+1) % 25 == 0 or i+1 == stop:
            print(json.dumps(row), flush=True)
        if (i+1) % config['checkpoint_every_steps'] == 0 or i+1 == stop:
            atomic_save({'model': adaptation_state(model), 'optimizer': optimizer.state_dict(),
                         'rng': rng_state(), 'history': history, 'completed_steps': i+1,
                         'experiment_id': identity(spec), 'backbone': a.backbone,
                         'config': config, 'model_report': report}, checkpoint)
            pd.DataFrame(history).to_csv(folder/'training_history.csv', index=False)
            checkpoint_status(a, spec, history, checkpoint)
            print(f'Saved resumable adaptation checkpoint at {i+1}/{config["steps"]}', flush=True)


def sealed_read(path, tensor=False):
    path = Path(path)
    seal = path.with_suffix(path.suffix+'.sha256.json')
    if not seal.exists():
        return None  # Interrupted write; safe to regenerate this cache part.
    if not path.exists() or digest(path) != json.loads(seal.read_text())['sha256']:
        raise ValueError('Damaged evaluation cache: ' + str(path))
    return torch.load(path, map_location='cpu', weights_only=True) if tensor else json.loads(path.read_text())


def sealed_write(path, value, tensor=False):
    if tensor:
        atomic_save(value, path)
    else:
        write_json(path, value)
    write_json(Path(path).with_suffix(Path(path).suffix+'.sha256.json'), {'sha256': digest(path)})


@torch.no_grad()
def evaluate_model(a, model, config, queries, galleries, fingerprint, manifest, spec, report):
    checkpoint = a.experiment/a.backbone/'last.pt'
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if (saved['experiment_id'] != identity(spec) or saved['backbone'] != a.backbone
            or saved['completed_steps'] != config['steps'] or len(saved['history']) != config['steps']):
        raise ValueError('Complete this arm to the planned equal budget before full validation')
    load_adapted(model, saved['model'])
    del saved
    model.eval()
    output = a.experiment/a.backbone/'evaluation'
    provenance = {'experiment_id': identity(spec), 'backbone': a.backbone,
                  'adaptation_steps': config['steps'], 'samples_seen': config['steps']*config['batch_size'],
                  'checkpoint_sha256': digest(checkpoint), 'parent_sha256': spec['parent_sha256'],
                  'gallery_captions_sha256': spec['gallery_captions_sha256'], 'model_report': report,
                  'scoring': 'Official UniFashion inference; image score primary; released gallery-caption score secondary',
                  'precision': 'fp32', 'batch_size': config['eval_batch_size']}
    lock_run(output, provenance)
    captions = json.loads((a.eval_data/'gallery_captions.json').read_text())
    transform = preprocess(config)

    def images(ids):
        values = []
        for name in ids:
            with Image.open(a.images_dir/manifest[name]['file']) as im:
                values.append(transform(im.convert('RGB')))
        return torch.stack(values).to('cuda')

    predictions = {m: [] for m in METHODS}
    chunk_size, bs = 128, config['eval_batch_size']
    for category in CATEGORIES:
        gallery = galleries[category]
        target_parts, caption_parts = [], []
        for start in range(0, len(gallery), chunk_size):
            ids = gallery[start:start+chunk_size]
            path = output/'cache'/f'{category}_gallery_{start:05d}.pt'
            chunk = sealed_read(path, tensor=True)
            if chunk is None:
                features, texts = [], []
                for offset in range(0, len(ids), bs):
                    part = ids[offset:offset+bs]
                    f, _ = model.extract_target_features(images(part))
                    t = model.extract_caption_features([clean_caption(captions[category][x]) for x in part])
                    features.append(f.float().cpu())
                    texts.append(t.float().cpu())
                chunk = {'ids': ids, 'features': torch.cat(features), 'captions': torch.cat(texts)}
                sealed_write(path, chunk, tensor=True)
            if chunk['ids'] != ids or not torch.isfinite(chunk['features']).all() or not torch.isfinite(chunk['captions']).all():
                raise ValueError('Gallery cache mapping/values differ')
            target_parts.append(chunk['features'])
            caption_parts.append(chunk['captions'])
            print(f'{category}: gallery {min(start+chunk_size,len(gallery))}/{len(gallery)}', flush=True)
        targets, texts = torch.cat(target_parts).to('cuda'), torch.cat(caption_parts).to('cuda')
        del target_parts, caption_parts
        rows = queries[queries.category == category].reset_index(drop=True)
        for start in range(0, len(rows), chunk_size):
            chunk_rows = rows.iloc[start:start+chunk_size]
            path = output/'cache'/f'{category}_queries_{start:05d}.json'
            chunk = sealed_read(path)
            if chunk is None:
                chunk = {m: [] for m in METHODS}
                for offset in range(0, len(chunk_rows), bs):
                    part = chunk_rows.iloc[offset:offset+bs]
                    reference = model.ln_vision(model.visual_encoder(images(part.candidate.tolist())))
                    combined, visual = model.inference(reference, targets, [clean_caption(x) for x in part.text], texts)
                    for method, scores in zip(METHODS, (visual, combined)):
                        chunk[method].extend(rank_batch(scores.reshape(len(part),len(gallery)).float().cpu().numpy(), part, gallery))
                sealed_write(path, chunk)
            for method in METHODS:
                actual = pd.DataFrame(chunk[method])[['category', 'candidate', 'target', 'text']].reset_index(drop=True)
                if not actual.equals(chunk_rows[['category', 'candidate', 'target', 'text']].reset_index(drop=True)):
                    raise ValueError('Query cache identity differs')
                predictions[method].extend(chunk[method])
            print(f'{category}: queries {min(start+chunk_size,len(rows))}/{len(rows)}', flush=True)
        del targets, texts
    hashes = {}
    for method, records in predictions.items():
        if len(records) != 6016:
            raise ValueError('Incomplete validation; summary refused')
        result = save_result(output, method, records, galleries, fingerprint, provenance)
        print(method, result['summary'], flush=True)
        for suffix in ('.json', '_per_query.csv'):
            name = method+suffix
            hashes[name] = digest(output/name)
    write_json(output/'status.json', {'status': 'evaluation_completed', 'queries': 6016,
                                    'experiment_id': identity(spec), 'files': hashes})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--task', choices=['preflight', 'train', 'evaluate'], required=True)
    p.add_argument('--backbone', choices=['eva_g', 'resnet50', 'clip', 'fashionclip'], default='resnet50')
    for flag in ('parent', 'experiment', 'data-dir', 'images-dir', 'assets'):
        p.add_argument('--'+flag, type=Path, required=True)
    p.add_argument('--config', type=Path, default=ROOT/'configs/unifashion_backbone_ablation.json')
    p.add_argument('--reference', type=Path, default=REFERENCE)
    p.add_argument('--eval-data', type=Path, default=EVAL_DATA)
    p.add_argument('--upstream', type=Path, default=ROOT/'third_party/UniFashion')
    p.add_argument('--original-code', type=Path, default=ROOT/'checkpoints/unifashion_week8_code.zip')
    p.add_argument('--stop-after-steps', type=int)
    a = p.parse_args()
    config, parent, dataset, batch_plan, queries, galleries, fingerprint, manifest, spec = prepare(a)
    if a.task == 'preflight':
        print('PASS: common data, completed parent and fixed batch plan. GPU runs remain pending.', flush=True)
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Training/evaluation requires a CUDA GPU; CPU tests do not provide experiment results')
    seed_all(config['seed'])
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    revision = spec['backbone_revisions'].get(a.backbone, {}).get('revision')
    model, report = build_adaptation(a.backbone, config, parent['model'], a.upstream, a.assets,
                                    a.original_code, ROOT/'.cache/backbone_runtime', torch.device('cuda'), revision)
    del parent
    lock_run(a.experiment/a.backbone, {'experiment_id': identity(spec), 'backbone': a.backbone, 'model_report': report})
    print(json.dumps(report, indent=2), flush=True)
    if a.task == 'train':
        # Backbone construction consumes different random draws; start every fresh
        # training arm from the same RNG state. Resume subsequently restores its saved RNG.
        seed_all(config['seed'])
        train_model(a, model, config, dataset, batch_plan, spec, report)
    else:
        evaluate_model(a, model, config, queries, galleries, fingerprint, manifest, spec, report)


if __name__ == '__main__':
    main()
