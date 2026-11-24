"""Export small, audited evidence; exclude checkpoints, downloaded weights and feature caches."""
import argparse
import json
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fashioniq_evaluation import digest
from scripts.report_unifashion_backbone_ablation import build_report, BACKBONES, METHODS


def export(experiment, output):
    experiment, output = Path(experiment), Path(output)
    build_report(experiment, experiment/'report')
    paths = [experiment/n for n in ('experiment_spec.json', 'backbone_revisions.json',
                                   'parent_checkpoint_diagnostics.json') if (experiment/n).is_file()]
    for backbone in BACKBONES:
        folder = experiment/backbone
        for name in ('run_spec.json','status.json','training_history.csv'):
            if (folder/name).is_file():
                paths.append(folder/name)
        evaluation = folder/'evaluation'
        for name in ['run_spec.json','status.json'] + [m+s for m in METHODS for s in ('.json','_per_query.csv')]:
            if (evaluation/name).is_file():
                paths.append(evaluation/name)
    paths += [p for p in (experiment/'report').iterdir() if p.suffix in ('.md','.csv','.json','.png')]
    content = {p.relative_to(experiment).as_posix():p for p in paths}
    for prefix in ('src','scripts','configs','tests'):
        for p in (ROOT/prefix).glob('*backbone_ablation*'):
            if p.suffix in ('.py','.json'):
                content['code/'+p.relative_to(ROOT).as_posix()] = p
    for p in [ROOT/'docs/UniFashion_Backbone_Ablation.md', ROOT/'notebooks/47_09_UniFashion_Backbone_Ablation.ipynb']:
        content['code/'+p.relative_to(ROOT).as_posix()] = p
    # Include every dependency bound by the experiment specification.
    spec = experiment/'experiment_spec.json'
    if spec.is_file():
        expected = json.loads(spec.read_text())['code_sha256']
        for name, sha in expected.items():
            if digest(ROOT/name) != sha:
                raise ValueError('Export source differs from actual run: '+name)
            content['code/'+name] = ROOT/name
    manifest = {'files':{n:digest(p) for n,p in sorted(content.items())},
                'contains_checkpoints':False,'contains_feature_caches':False,
                'note':'Partial runs stay pending. Keep Drive last.pt files separately for resume/reuse.'}
    output.parent.mkdir(parents=True,exist_ok=True)
    temp = output.with_suffix('.zip.tmp')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for name,path in sorted(content.items()):
            z.write(path,name)
        z.writestr('evidence_manifest.json',json.dumps(manifest,indent=2))
    temp.replace(output)
    print(json.dumps({'file':str(output),'bytes':output.stat().st_size,'sha256':digest(output)},indent=2))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    export(a.experiment,a.output)
