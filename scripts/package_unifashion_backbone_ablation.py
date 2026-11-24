"""Build the Colab notebook and a hash-manifested, weights-free source bundle."""
import hashlib
import json
from pathlib import Path
import sys
import textwrap
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fashioniq_evaluation import digest
from src.paper_comparison import write_json
from scripts.download_unifashion import SOURCE_FILES


def notebook():
    cells = []
    def md(text):
        cells.append({'cell_type':'markdown','metadata':{},'source':textwrap.dedent(text).strip()+'\n'})
    def code(text):
        cells.append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
                      'source':textwrap.dedent(text).strip()+'\n'})
    md('''
    # UniFashion visual-backbone ablation v2 — corrected checkpoint transfer

    Four equal-update adaptation runs from **original step90000**: ResNet-50, CLIP,
    FashionCLIP, and EVA-G continuation. No attention gate. Frozen vision encoder,
    trainable width adapter for replacements, and trainable original Q-former/retrieval branch.
    Default: **9000 extra updates per arm, FP32/batch 2, seed 42**. One seed and a fixed budget
    measure adaptation, not fully converged architecture quality. Evaluate all 6016 val queries.

    **v2 fix:** embedding and language decoder stay independent; every transferred tensor is
    checked against the parent before training. Old replacement-backbone checkpoints cannot
    be repaired by evaluation alone. Start fresh runs from original step90000 in the new v2 folder.

    Upload the updated `unifashion_backbone_ablation.zip` to your existing week8 `inputs` folder.
    Keep checkpoints and caches in Drive; reserve room for four large optimizer checkpoints
    plus downloaded encoders and features. This notebook does not modify the original training run.
    ''')
    md('## 1 — Persistent paths and code/data\nSelect a T4 runtime. Check the parent checkpoint path before running.')
    code('''
    from google.colab import drive
    drive.mount('/content/drive')
    from pathlib import Path
    import hashlib, json, os, subprocess, sys, zipfile

    WEEK8 = Path('/content/drive/MyDrive/Thesis/UniFashion/week8')
    CODE_ZIP = WEEK8 / 'inputs/unifashion_backbone_ablation.zip'
    DATA_ZIP = WEEK8 / 'inputs/unifashion_week8_data.zip'
    ASSETS = WEEK8 / 'pretrained_assets'
    PARENT = WEEK8 / 'evaluations/completion_fp32_step90000/fp32_step90000.pt'
    OLD_EXPERIMENT = Path('/content/drive/MyDrive/Thesis/UniFashion/backbone_ablation/fp32_b2_seed42')
    EXPERIMENT = Path('/content/drive/MyDrive/Thesis/UniFashion/backbone_ablation/fp32_b2_seed42_v2_untied')
    WORK = Path('/content/unifashion_backbone_ablation')
    WORK.mkdir(parents=True, exist_ok=True)
    for p in (CODE_ZIP, DATA_ZIP, PARENT, ASSETS / 'download_manifest.json'):
        assert p.is_file(), f'Correct this path: {p}'

    def safe_members(z):
        names = z.namelist()
        assert len(names) == len(set(names)), 'Duplicate ZIP members'
        for name in names:
            assert (WORK / name).resolve().is_relative_to(WORK.resolve()), f'Unsafe ZIP member: {name}'
        return names

    with zipfile.ZipFile(CODE_ZIP) as z:
        safe_members(z)
        manifest = json.loads(z.read('backbone_bundle_manifest.json'))
        assert set(z.namelist()) == set(manifest['files']) | {'backbone_bundle_manifest.json'}
        for name, expected in manifest['files'].items():
            assert hashlib.sha256(z.read(name)).hexdigest() == expected, name
        z.extractall(WORK)
    # Reuse only the same data ZIP in this local session; the runner verifies actual image hashes.
    data_receipt = WORK / '.data_zip_source.json'
    data_signature = {'path': str(DATA_ZIP), 'bytes': DATA_ZIP.stat().st_size,
                      'mtime_ns': DATA_ZIP.stat().st_mtime_ns}
    if not data_receipt.exists() or json.loads(data_receipt.read_text()) != data_signature:
        print('Extracting the audited data bundle to local /content storage...')
        with zipfile.ZipFile(DATA_ZIP) as z:
            safe_members(z)
            z.extractall(WORK)
        data_receipt.write_text(json.dumps(data_signature))
    os.chdir(WORK)
    # Reuse downloaded encoders, but never old training checkpoints or evaluation caches.
    ASSET_CACHE = OLD_EXPERIMENT / 'assets' if (OLD_EXPERIMENT / 'assets').is_dir() else EXPERIMENT / 'assets'
    os.environ['HF_HOME'] = str(ASSET_CACHE / 'huggingface')
    os.environ['TRANSFORMERS_CACHE'] = str(ASSET_CACHE / 'huggingface/transformers')
    os.environ['TORCH_HOME'] = str(ASSET_CACHE / 'torch')
    os.environ['MPLCONFIGDIR'] = str(WORK / '.cache/matplotlib')
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

    def run_live(command):
        with subprocess.Popen([str(x) for x in command], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
            if process.wait():
                raise RuntimeError(f'Command failed ({process.returncode}); previous saved progress is preserved.')

    print('Persistent experiment:', EXPERIMENT)
    print('Parent original step90000:', PARENT)
    ''')
    md('''
    ## 2 — Dependencies and CPU integration tests
    Keep the installed CUDA torch/torchvision pair. Model imports run in fresh subprocesses.
    These tiny tests validate the integration; passing is not evidence of real-data Recall or GPU fit.
    ''')
    code('''
    assert (3, 10) <= sys.version_info[:2] <= (3, 12), 'Use Python 3.10–3.12 for these pinned dependencies'
    dependencies = [line.strip() for line in Path('requirements-unifashion.txt').read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith('#')
                    and not line.startswith(('torch==', 'torchvision=='))]
    run_live([sys.executable, '-m', 'pip', 'install', '-q', *dependencies])
    run_live([sys.executable, '-B', '-c',
              "import torch, torchvision; print(torch.__version__, torchvision.__version__); "
              "assert torch.cuda.is_available(), 'Select a T4 GPU runtime'; print(torch.cuda.get_device_name())"])
    # pytest creates basetemp itself, but its parent must exist on a fresh runtime.
    cache_dir = WORK / '.cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    run_live([sys.executable, '-B', '-m', 'pytest', 'tests/test_unifashion_backbone_ablation.py', '-q',
              '--basetemp=' + str(cache_dir / 'pytest_backbone')])
    ''')
    md('''
    ## 3 — Preflight
    Checks all image bytes, training data, source, and the completed parent checkpoint. Resolves
    model revisions once and saves them for all arms. This may take several minutes on Drive.
    CLIP revisions are pinned to the previous experiment. The actual parent checkpoint's
    embedding and decoder comparison is printed and saved as `parent_checkpoint_diagnostics.json`.
    ''')
    code('''
    COMMON = ['--parent', PARENT, '--assets', ASSETS, '--experiment', EXPERIMENT,
              '--data-dir', WORK / 'data', '--images-dir', WORK / 'images']
    run_live([sys.executable, '-B', '-u', 'scripts/run_unifashion_backbone_ablation.py',
              '--task', 'preflight', *COMMON])
    print(Path('configs/unifashion_backbone_ablation.json').read_text())
    ''')
    md('''
    ## 4 — Train or resume one backbone
    Start with `resnet50` and stop at **1000 additional updates** to check the losses/VRAM/time.
    Then set `STOP_AFTER_STEPS = 9000` and rerun this cell with the **same backbone**.
    Automatic resume restores model, projection, optimizer and RNG from Drive. Checkpoints every 500
    updates; a usage cutoff can lose updates since the last save. This is an absolute stop, not extra steps.

    Once an arm reaches 9000, run cell 5. Repeat cells 4–5 for `clip`, `fashionclip`, then `eva_g`.
    Keep the same config for all arms. Each subprocess releases GPU memory when it exits.
    Before updates begin, the model report must show `parent_tensor_transfer_exact: true`,
    `embedding_decoder_independent: true`, and `non_adapter_trainable_parameters: 210434366`.
    The corrected loader rejects old run directories. Never copy old `last.pt` into the v2 directory.
    ''')
    code('''
    BACKBONE = 'resnet50'  # 'resnet50', 'clip', 'fashionclip', 'eva_g'
    STOP_AFTER_STEPS = 1000  # Change to 9000 after the first inspection.
    run_live([sys.executable, '-B', '-u', 'scripts/run_unifashion_backbone_ablation.py',
              '--task', 'train', '--backbone', BACKBONE, '--stop-after-steps', STOP_AFTER_STEPS, *COMMON])
    print((EXPERIMENT / BACKBONE / 'status.json').read_text())
    ''')
    md('''
    ## 5 — Full validation (after this backbone reaches 9000)
    Both image scoring and image+gallery-caption scoring, with dress/shirt/toptee and macro Recall@10/@50.
    Partial training is rejected. Completed gallery/query chunks are reused after interruption.
    If returning in a new runtime, rerun setup cells 1–3 and set `BACKBONE` below to the completed arm.
    ''')
    code('''
    # If you have not rerun cell 4 in this session, set BACKBONE = 'resnet50' (or the desired arm) here.
    run_live([sys.executable, '-B', '-u', 'scripts/run_unifashion_backbone_ablation.py',
              '--task', 'evaluate', '--backbone', BACKBONE, *COMMON])
    ''')
    md('''
    ## 6 — Report and export evidence
    Can run after any arm. Incomplete arms remain pending, and no older scores fill their places.
    After all four evaluations, send **one cumulative ZIP**. Keep `last.pt` files separately in Drive;
    this export excludes all checkpoints, encoders and feature caches.
    ''')
    code('''
    run_live([sys.executable, '-B', 'scripts/export_unifashion_backbone_ablation.py',
              '--experiment', EXPERIMENT, '--output', WORK / 'backbone_ablation_evidence.zip'])
    from IPython.display import Markdown, display, Image
    display(Markdown((EXPERIMENT / 'report/weekly_report.md').read_text()))
    curve = EXPERIMENT / 'report/training_curves.png'
    if curve.exists():
        display(Image(filename=str(curve)))
    from google.colab import files
    files.download(str(WORK / 'backbone_ablation_evidence.zip'))
    ''')
    obj={'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                                'language_info':{'name':'python'},'accelerator':'GPU'},
         'nbformat':4,'nbformat_minor':5}
    for i,cell in enumerate(cells):
        cell['id']=f'backbone-{i:02d}'
    path=ROOT/'notebooks/47_09_UniFashion_Backbone_Ablation.ipynb'
    path.write_text(json.dumps(obj,indent=1,ensure_ascii=False)+'\n',encoding='utf-8')
    for i,cell in enumerate(cells):
        if cell['cell_type']=='code':
            compile(cell['source'],f'{path.name}:cell{i}','exec')


def main():
    notebook()
    names = ['configs/unifashion_backbone_ablation.json','requirements-unifashion.txt',
             'docs/UniFashion_Backbone_Ablation.md','notebooks/47_09_UniFashion_Backbone_Ablation.ipynb',
             'src/unifashion_backbone_ablation.py','src/paper_model_adapters.py','src/paper_comparison.py',
             'src/fashioniq_evaluation.py','src/unifashion_training.py','src/unifashion_sanity_data.py',
             'src/fashioniq_unifashion_dataset.py','scripts/run_unifashion_backbone_ablation.py',
             'scripts/report_unifashion_backbone_ablation.py','scripts/export_unifashion_backbone_ablation.py',
             'tests/test_unifashion_backbone_ablation.py','checkpoints/unifashion_week8_code.zip',
             'logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results/unifashion_image_score.json']
    content = {name:ROOT/name for name in names}
    for p in (ROOT/'logs/week41_fashioniq_evaluation/evaluation_data').iterdir():
        if p.suffix in ('.csv','.json'):
            content[p.relative_to(ROOT).as_posix()]=p
    for name in SOURCE_FILES:
        if not name.startswith('dataset/'):
            content['third_party/UniFashion/'+name]=ROOT/'third_party/UniFashion'/name
    for p in (ROOT/'checkpoints/unifashion/bert-base-uncased').iterdir():
        if p.suffix in ('.json','.txt'):
            content[p.relative_to(ROOT).as_posix()]=p
    with zipfile.ZipFile(ROOT/'checkpoints/unifashion_week8_code.zip') as z:
        runtime=z.read('src/unifashion_runtime.py')
    if hashlib.sha256(runtime).hexdigest() != 'ab27b7634b40bf271957f67311a775bc7d976184311676dcd957eda875ceed66':
        raise ValueError('Protected original runtime differs')
    manifest={'files':{name:digest(p) for name,p in sorted(content.items())},
              'contains_model_weights':False,'contains_images':False,'original_runtime_only':True}
    output=ROOT/'checkpoints/unifashion_backbone_ablation.zip'
    with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED) as z:
        for name,p in sorted(content.items()):
            z.write(p,name)
        z.writestr('backbone_bundle_manifest.json',json.dumps(manifest,indent=2))
    receipt={'file':output.name,'bytes':output.stat().st_size,'sha256':digest(output),**manifest}
    write_json(ROOT/'logs/unifashion_backbone_ablation/bundle.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('file','bytes','sha256')},indent=2))


if __name__ == '__main__':
    main()
