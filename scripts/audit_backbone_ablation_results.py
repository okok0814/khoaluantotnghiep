"""Audit an extracted ablation export and derive report statistics without GPU runs.

The small weight-tying probe is a code-behaviour fixture, NOT training evidence.
Original exported files are never modified.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.fashioniq_evaluation import digest
from src.paper_comparison import write_json


def weight_tying_probe(output, evidence):
    import torch
    from torch import nn
    from src.paper_model_adapters import original_runtime, module_file
    historical = module_file('audited_historical_backbone_loader', evidence/'code/src/unifashion_backbone_ablation.py')
    load_parent = historical.load_parent
    torch.set_num_threads(2)
    helper = original_runtime(ROOT/'checkpoints/unifashion_week8_code.zip', ROOT/'.cache/backbone_audit_runtime')
    helper.import_retrieval_class(ROOT/'third_party/UniFashion')
    from lavis.models.blip2_models.Qformer import BertConfig, BertLMHeadModel

    def create():
        model = nn.Module()
        cfg = BertConfig(vocab_size=31, hidden_size=16, num_hidden_layers=2,
                         num_attention_heads=4, intermediate_size=32, encoder_width=16,
                         add_cross_attention=True, cross_attention_freq=2, query_length=4)
        model.Qformer = BertLMHeadModel(cfg)
        model.Qformer.resize_token_embeddings(32)
        return model

    emb = 'Qformer.bert.embeddings.word_embeddings.weight'
    dec = 'Qformer.cls.predictions.decoder.weight'
    parent = create()
    originally_tied = parent.state_dict()[emb].data_ptr() == parent.state_dict()[dec].data_ptr()
    # The protected original runtime assigns pretrained BERT embeddings, but its
    # domain-pretraining state omits Qformer.cls.*, leaving the LM head separate.
    parent.load_state_dict({emb: torch.full_like(parent.state_dict()[emb], 2.)}, strict=False, assign=True)
    separated_by_assign = parent.state_dict()[emb].data_ptr() != parent.state_dict()[dec].data_ptr()
    with torch.no_grad():
        parent.Qformer.cls.predictions.decoder.weight.fill_(7.)
    state = {k:v.detach().clone() for k,v in parent.state_dict().items()}
    replacement = create()
    before = replacement.state_dict()[emb].data_ptr() == replacement.state_dict()[dec].data_ptr()
    load_parent(replacement, state)
    actual = replacement.state_dict()[emb]
    result = {
        'scope': 'Tiny synthetic Q-former fixture; uses protected upstream class and verified exported load_parent',
        'original_constructor_ties_embedding_decoder': originally_tied,
        'original_partial_assign_separates_parameters': separated_by_assign,
        'replacement_tied_before_load': before,
        'parent_embedding_preserved_after_load': torch.equal(actual, state[emb]),
        'embedding_equals_parent_decoder_after_load': torch.equal(actual, state[dec]),
        'fixture_parent_embedding_value': 2., 'fixture_parent_decoder_value': 7.,
        'fixture_loaded_embedding_value': float(actual[0,0]),
        'production_embedding_shape': [30523,768], 'production_embedding_parameters': 30523*768,
        'limitation': 'Export contains no checkpoint tensors; actual parent embedding/decoder differences are not measured here.'}
    assert originally_tied and separated_by_assign and before
    assert not result['parent_embedding_preserved_after_load'] and result['embedding_equals_parent_decoder_after_load']
    write_json(output/'weight_tying_probe.json', result)
    return result


def audit(evidence, output, archive=None):
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((evidence/'evidence_manifest.json').read_text(encoding='utf-8'))
    for name, sha in manifest['files'].items():
        path = (evidence/name).resolve()
        if not path.is_relative_to(evidence.resolve()) or digest(path) != sha:
            raise ValueError('Evidence hash/path mismatch: '+name)
    spec = json.loads((evidence/'experiment_spec.json').read_text())
    for name, sha in spec['code_sha256'].items():
        if digest(evidence/'code'/name) != sha:
            raise ValueError('Archived source differs from run: '+name)
    stats, parameters = [], []
    for name in spec['config']['backbones']:
        history = pd.read_csv(evidence/name/'training_history.csv')
        report = json.loads((evidence/name/'run_spec.json').read_text())['model_report']
        parameters.append({'backbone':name, 'trainable_parameters': report['trainable_parameters'],
                           'adapter_parameters':report['adapter_parameters'],
                           'non_adapter_trainable_parameters':report['trainable_parameters']-report['adapter_parameters']})
        if not np.allclose(history.loss,history[['loss_itc','loss_itm','loss_ttc']].sum(axis=1),rtol=1e-5,atol=1e-6):
            raise ValueError('Loss components do not sum to total')
        stats.append({'backbone':name,'saved_updates':len(history),
                      'first_500_mean_loss':history.loss.iloc[:500].mean(),
                      'last_500_mean_loss':history.loss.iloc[-500:].mean(),
                      'updates_grad_norm_above_clip':int((history.grad_norm>spec['config']['max_grad_norm']).sum()),
                      'max_grad_norm_before_clipping':history.grad_norm.max(),
                      'mean_update_seconds':history.update_seconds.mean(),
                      'recorded_update_hours_excluding_checkpoint_io':history.update_seconds.sum()/3600,
                      'peak_allocated_vram_gib':history.peak_vram_gib.max()})
    pd.DataFrame(stats).to_csv(output/'training_diagnostics.csv',index=False)
    pd.DataFrame(parameters).to_csv(output/'parameter_audit.csv',index=False)
    # Reference comparison is historical, not a new equal-budget arm.
    reference = ROOT/'logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results'
    comparison=[]
    for method in ('image_score','image_caption_score'):
        old=json.loads((reference/('unifashion_'+method+'.json')).read_text())
        new=json.loads((evidence/'eva_g/evaluation'/(method+'.json')).read_text())
        assert old['provenance']['checkpoint_sha256']==spec['parent_sha256']
        assert old['protocol']==new['protocol']==spec['protocol']
        assert old['provenance']['gallery_captions_sha256']==spec['gallery_captions_sha256']
        a=next(r for r in old['summary'] if r['category']=='MACRO')
        b=next(r for r in new['summary'] if r['category']=='MACRO')
        for metric in ('Recall@10','Recall@50'):
            comparison.append({'scoring':method,'metric':metric,'parent_step90000':a[metric],
                               'eva_continuation_plus9000':b[metric],'delta_pp':b[metric]-a[metric],
                               'parent_evaluation_torch':old['provenance']['torch'],
                               'ablation_torch':spec['software']['torch']})
    pd.DataFrame(comparison).to_csv(output/'eva_vs_parent.csv',index=False)
    probe=weight_tying_probe(output, evidence)
    eva=next(r for r in parameters if r['backbone']=='eva_g')['non_adapter_trainable_parameters']
    deficits={r['backbone']:eva-r['non_adapter_trainable_parameters'] for r in parameters if r['backbone']!='eva_g'}
    assert all(n==30523*768 for n in deficits.values())
    result={'archive_sha256':digest(archive) if archive else None,'manifest_files_verified':len(manifest['files']),
            'run_source_files_verified':len(spec['code_sha256']),
            'checkpoint_tensors_in_export':False,'gpu_scoring_replayed':False,
            'completion_verification':'See verification.json: recalculated from all per-query records',
            'experiment_execution_status':'four arms completed; metrics retained',
            'controlled_backbone_comparison_status':'needs correction of nonvisual parameter tying before causal interpretation',
            'non_adapter_parameter_deficit_vs_eva':deficits,
            'weight_tying_probe':probe,
            'interpretation':'Scores are observed results of exported implementations, not proof of intrinsic backbone ranking.'}
    write_json(output/'evidence_audit.json',result)
    # Keep execution completion distinct from validity of a controlled ablation.
    verification_path = output/'verification.json'
    if verification_path.exists():
        verification = json.loads(verification_path.read_text())
        verification['controlled_backbone_comparison_ready'] = False
        verification['interpretation_audit'] = 'evidence_audit.json'
        write_json(verification_path, verification)
    report_path = output/'weekly_report.md'
    if report_path.exists():
        text = report_path.read_text(encoding='utf-8')
        warning = ('> **Lưu ý hậu kiểm:** Bốn lượt chạy đã hoàn tất, nhưng chưa đủ điều kiện kết luận '
                   'ablation chỉ thay backbone. Có khác biệt chia sẻ trọng số embedding/decoder ở nhánh '
                   'ngoài thị giác; xem [báo cáo tuần đã phân tích](../weekly_report.md) và '
                   '[kiểm chứng bổ sung](evidence_audit.json). Bảng dưới giữ nguyên số liệu đã chạy.')
        if '> **Lưu ý hậu kiểm:**' not in text:
            title, body = text.split('\n',1)
            report_path.write_text(title+'\n\n'+warning+'\n'+body,encoding='utf-8')
    print(json.dumps({'parameter_counts':parameters,'training':stats,'historical_comparison':comparison,
                      'weight_tying_probe':probe},indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--archive',type=Path)
    args=parser.parse_args()
    audit(args.evidence,args.output,args.archive)
