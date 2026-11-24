"""CPU integration fixtures only: these are not backbone experiment results."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from src.unifashion_backbone_ablation import SpatialVision, VisionBridge, adaptation_state, load_parent, load_adapted, make_vision, EMBEDDING_KEY, DECODER_KEY, parent_embedding_diagnostics
from src.paper_model_adapters import original_runtime
from src.unifashion_training import atomic_save
from scripts.run_unifashion_backbone_ablation import plans, rng_state, restore_rng, seed_all, train_update, sealed_write, sealed_read
from scripts.report_unifashion_backbone_ablation import build_report, verify_predictions, EVAL_DATA
from src.fashioniq_evaluation import digest, protocol, save_result
from src.paper_comparison import identity, write_json


def tiny_official(tmp):
    torch.set_num_threads(2)
    seed_all(42)
    helper = original_runtime(ROOT/'checkpoints/unifashion_week8_code.zip', tmp)
    official = helper.import_retrieval_class(ROOT/'third_party/UniFashion')
    from lavis.models.blip2_models.Qformer import BertConfig, BertLMHeadModel
    from transformers import BertTokenizer

    class TinyVision(nn.Module):
        num_features = 16
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(3,12,4,stride=4)
        def forward(self, x):
            return self.conv(x).flatten(2).transpose(1,2)

    class TinyModel(official):
        @classmethod
        def init_tokenizer(cls):
            t = BertTokenizer.from_pretrained(str(ROOT/'checkpoints/unifashion/bert-base-uncased'), local_files_only=True)
            t.add_special_tokens({'bos_token':'[DEC]'})
            return t
        def init_vision_encoder(self, *args):
            self.vit_name = 'eva_clip_g'
            return TinyVision(), VisionBridge(12,16)
        @classmethod
        def init_Qformer(cls, n, width, freq):
            cfg = BertConfig(vocab_size=30523, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                             intermediate_size=64, encoder_width=width, add_cross_attention=True,
                             cross_attention_freq=2, query_length=n)
            return BertLMHeadModel(cfg), nn.Parameter(torch.randn(1,n,32)*.02)
    model = TinyModel(embed_dim=16,max_txt_len=12)
    assert TinyModel.forward is official.forward and not hasattr(model,'attention_fusion')
    parent = {k:v.clone() for k,v in adaptation_state(model).items() if not k.startswith('ln_vision.projection.')}
    parent[DECODER_KEY].add_(.4)  # Original parent may have an unused decoder differing from trained embeddings.
    tied_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert model.Qformer.get_input_embeddings().weight is model.Qformer.cls.predictions.decoder.weight
    model.load_state_dict(parent, strict=False)  # Reproduce the old loader failure.
    assert not torch.equal(model.state_dict()[EMBEDDING_KEY], parent[EMBEDDING_KEY])
    with pytest.raises(ValueError, match='must be independent'):
        load_adapted(model, adaptation_state(model))
    assert load_parent(model,parent) == ['ln_vision.projection.bias','ln_vision.projection.weight']
    assert model.Qformer.get_input_embeddings().weight is not model.Qformer.cls.predictions.decoder.weight
    assert model.Qformer.cls.predictions.bias is model.Qformer.cls.predictions.decoder.bias
    assert not model.Qformer.config.tie_word_embeddings
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == tied_count+parent[EMBEDDING_KEY].numel()
    for key, value in parent.items():
        torch.testing.assert_close(model.state_dict()[key], value, rtol=0, atol=0)
    assert not parent_embedding_diagnostics(parent)['embedding_equals_decoder']
    with pytest.raises(ValueError,match='partial warm start'):
        load_parent(model,{k:v for k,v in parent.items() if k != 'query_tokens'})
    batch = {'image':torch.randn(2,3,16,16),'target':torch.randn(2,3,16,16),
             'text_input':['make it red','longer sleeves'], 'reference_caption':['blue dress','white shirt'],
             'target_caption':['red dress','shirt with long sleeves']}
    frozen = {k:v.clone() for k,v in model.visual_encoder.state_dict().items()}
    adapter = model.ln_vision.projection.weight.detach().clone()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    row = train_update(model,optimizer,batch,1.)
    assert np.isfinite(list(row.values())).all()
    assert model.ln_vision.projection.weight.grad.abs().sum() > 0
    assert model.Qformer.get_input_embeddings().weight.grad is not None
    assert model.Qformer.cls.predictions.decoder.weight.grad is None
    assert not torch.equal(adapter, model.ln_vision.projection.weight)
    assert all(torch.equal(frozen[k],v) for k,v in model.visual_encoder.state_dict().items())
    assert all(p.grad is None for p in model.visual_encoder.parameters())
    saved = {k:v.clone() for k,v in adaptation_state(model).items()}
    assert 'ln_vision.projection.weight' in saved and not any(k.startswith('visual_encoder.') for k in saved)
    with torch.no_grad():
        model.ln_vision.projection.weight.add_(1)
        model.Qformer.get_input_embeddings().weight.add_(.1)
        model.Qformer.cls.predictions.decoder.weight.add_(.2)
    parameter_ids = [id(p) for group in optimizer.param_groups for p in group['params']]
    load_adapted(model,saved)
    assert parameter_ids == [id(p) for p in model.parameters() if p.requires_grad]
    for key,value in saved.items():
        torch.testing.assert_close(model.state_dict()[key],value,rtol=0,atol=0)
    torch.testing.assert_close(model.ln_vision.projection.weight,saved['ln_vision.projection.weight'])
    with pytest.raises(ValueError,match='Incomplete'):
        load_adapted(model,parent)
    # Other alias conflicts must fail loudly instead of silently losing a source tensor.
    conflicting = {k:v.clone() for k,v in saved.items()}
    conflicting['Qformer.cls.predictions.decoder.bias'].add_(1)
    with pytest.raises(ValueError, match='tensor values changed'):
        load_adapted(model, conflicting)
    load_adapted(model,saved)
    model.eval()
    # Exercise real upstream retrieval with a singleton final query and bridge tokens.
    with torch.no_grad():
        targets,_ = model.extract_target_features(batch['target'])
        captions = model.extract_caption_features(batch['target_caption'])
        ref = model.ln_vision(model.visual_encoder(batch['image'][:1]))
        combined, visual = model.inference(ref,targets,batch['text_input'][:1],captions)
        assert combined.reshape(1,2).isfinite().all() and visual.reshape(1,2).isfinite().all()


def test_original_forward_bridge_backward_reload_and_inference(tmp_path):
    # LAVIS has a process-global registry; isolate from teammate's gate tests.
    env = dict(os.environ, HF_HOME=str(ROOT/'.cache/hf'), TORCH_HOME=str(ROOT/'.cache/torch'),
               TRANSFORMERS_CACHE=str(ROOT/'.cache/hf/transformers'), PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run([sys.executable,'-B',str(Path(__file__).resolve()),str(tmp_path)],
                            cwd=ROOT,env=env,capture_output=True,text=True)
    assert result.returncode == 0, result.stdout+'\n'+result.stderr


def test_frozen_spatial_encoders_and_normalization():
    spatial = SpatialVision(nn.Identity(),'resnet50',3)
    pixels = torch.randn(2,3,4,4)
    expected = ((pixels*spatial.clip_std+spatial.clip_mean-spatial.imagenet_mean)/spatial.imagenet_std)
    torch.testing.assert_close(spatial(pixels),expected.flatten(2).transpose(1,2))
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__(); self.weight = nn.Parameter(torch.ones(1))
        def forward(self,pixel_values,return_dict):
            return SimpleNamespace(last_hidden_state=pixel_values.flatten(2).transpose(1,2)*self.weight)
    clip = SpatialVision(Encoder(),'clip',3)
    clip.train(True)
    assert not clip.encoder.training and not clip.encoder.weight.requires_grad
    assert not clip(pixels).requires_grad


def test_clip_vision_loads_full_checkpoint_and_rejects_partial_weights(tmp_path):
    # Match production token width/grid, with just one small transformer block.
    from transformers import CLIPConfig, CLIPModel
    torch.set_num_threads(2)
    full = CLIPModel(CLIPConfig(
        text_config={'vocab_size':100,'hidden_size':32,'intermediate_size':32,'num_hidden_layers':1,'num_attention_heads':4},
        vision_config={'hidden_size':768,'intermediate_size':32,'num_hidden_layers':1,
                       'num_attention_heads':12,'patch_size':32,'image_size':224}, projection_dim=16)).eval()
    full.save_pretrained(tmp_path,safe_serialization=False)
    visual,report=make_vision('clip',{'clip':{'model':str(tmp_path)}},revision=None)
    pixels=torch.randn(1,3,224,224)
    with torch.no_grad():
        expected=full.vision_model(pixel_values=pixels).last_hidden_state
    torch.testing.assert_close(visual(pixels),expected)
    assert visual(pixels).shape==(1,50,768) and report['encoder_tensor_sha256']
    state=full.state_dict()
    del state['vision_model.embeddings.patch_embedding.weight']
    torch.save(state,tmp_path/'pytorch_model.bin')
    with pytest.raises(ValueError,match='not completely pretrained'):
        make_vision('clip',{'clip':{'model':str(tmp_path)}},revision=None)


def test_fresh_optimizer_resume_matches_uninterrupted(tmp_path):
    torch.set_num_threads(2)
    class Toy(nn.Module):
        def __init__(self):
            super().__init__(); self.net=nn.Sequential(nn.Linear(3,4),nn.Dropout(.25),nn.Linear(4,1))
        def forward(self,x):
            y=self.net(x).square().mean()
            return {'loss_itc':y,'loss_itm':y*.2,'loss_ttc':y*.1}
    seed_all(17)
    model=Toy(); optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    x=torch.ones(2,3)
    train_update(model,optimizer,x,1.)
    atomic_save({'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng_state()},tmp_path/'resume.pt')
    expected_loss=train_update(model,optimizer,x,1.)
    expected={k:v.clone() for k,v in model.state_dict().items()}
    new=Toy(); opt=torch.optim.AdamW(new.parameters(),lr=1e-3)
    state=torch.load(tmp_path/'resume.pt',weights_only=True)
    new.load_state_dict(state['model']); opt.load_state_dict(state['optimizer']); restore_rng(state['rng'])
    assert train_update(new,opt,x,1.) == expected_loss
    for k,v in new.state_dict().items():
        torch.testing.assert_close(v,expected[k],rtol=0,atol=0)


def test_fixed_batch_budget_and_cache_integrity(tmp_path):
    cfg={'steps':8,'batch_size':2,'seed':42}
    targets=['a','a','b','b','c','c','d','e']
    batches=plans(targets,cfg)
    assert batches == plans(targets,cfg) and len(batches)==8
    assert sorted(sum(batches[:4],[]))==list(range(8))
    assert all(targets[a]!=targets[b] for a,b in batches)
    path=tmp_path/'chunk.json'
    sealed_write(path,{'query':'a'})
    assert sealed_read(path)=={'query':'a'}
    path.write_text('{}')
    with pytest.raises(ValueError,match='Damaged'):
        sealed_read(path)


def test_pending_report_and_corrupt_ranks_rejected(tmp_path):
    progress=build_report(tmp_path/'experiment',tmp_path/'report')
    assert all(x['status']=='pending' for x in progress)
    assert not json.loads((tmp_path/'report/verification.json').read_text())['all_four_evaluated']
    assert pd.read_csv(tmp_path/'report/recall.csv').empty
    q=pd.DataFrame([{'category':'dress','candidate':'0','target':'1','text':'red'}])
    record={**q.iloc[0].to_dict(),'target_rank':1,'hit@10':1,'hit@50':1,'top50':json.dumps([str(i) for i in range(1,51)])}
    path=tmp_path/'prediction.csv'
    pd.DataFrame([record]).to_csv(path,index=False)
    assert len(verify_predictions(path,q,{'dress':[str(i) for i in range(55)]}))==1
    record['hit@10']=0
    pd.DataFrame([record]).to_csv(path,index=False)
    with pytest.raises(ValueError,match='Invalid ranks'):
        verify_predictions(path,q,{'dress':[str(i) for i in range(55)]})


def test_completed_arm_report_and_summary_tampering(tmp_path):
    # Synthetic perfect ranks ONLY in pytest temporary storage; not real model evidence.
    queries,galleries,fp=protocol(EVAL_DATA)
    cfg=json.loads((ROOT/'configs/unifashion_backbone_ablation.json').read_text())
    cfg['steps']=1
    spec={'config':cfg,'protocol':fp,'parent_sha256':'fixture','gallery_captions_sha256':'fixture'}
    experiment=tmp_path/'experiment'; folder=experiment/'resnet50'; out=folder/'evaluation'
    write_json(experiment/'experiment_spec.json',spec)
    write_json(folder/'run_spec.json',{'experiment_id':identity(spec),'backbone':'resnet50','model_report':{}})
    pd.DataFrame([{'step':1,'loss':.6,'loss_itc':.2,'loss_itm':.2,'loss_ttc':.2,
                   'grad_norm':1.,'update_seconds':.1,'peak_vram_gib':.01}]).to_csv(folder/'training_history.csv',index=False)
    write_json(folder/'status.json',{'experiment_id':identity(spec),'planned_steps':1,'completed_steps':1,
                                    'samples_seen':2,'checkpoint_sha256':'fixture',
                                    'training_history_sha256':digest(folder/'training_history.csv')})
    records=[]
    for row in queries.to_dict('records'):
        top=[row['target']]+[x for x in galleries[row['category']] if x not in {row['candidate'],row['target']}][:49]
        records.append({**row,'target_rank':1,'hit@10':1,'hit@50':1,'top50':json.dumps(top)})
    provenance={'experiment_id':identity(spec),'checkpoint_sha256':'fixture','backbone':'resnet50',
                'adaptation_steps':1,'parent_sha256':'fixture','gallery_captions_sha256':'fixture','model_report':{}}
    for method in ('image_score','image_caption_score'):
        save_result(out,method,records,galleries,fp,provenance)
    ev={'status':'evaluation_completed','queries':6016,'experiment_id':identity(spec),
        'files':{p.name:digest(p) for p in out.iterdir()}}
    write_json(out/'status.json',ev)
    progress=build_report(experiment,tmp_path/'report')
    assert [p['status'] for p in progress]==['pending','evaluated','pending','pending']
    assert not json.loads((tmp_path/'report/verification.json').read_text())['all_four_evaluated']
    result=json.loads((out/'image_score.json').read_text())
    result['summary'][0]['Recall@10']=99.
    write_json(out/'image_score.json',result)
    ev['files']['image_score.json']=digest(out/'image_score.json')
    write_json(out/'status.json',ev)
    with pytest.raises(ValueError,match='Recall summary differs'):
        build_report(experiment,tmp_path/'report')


if __name__ == '__main__':
    tiny_official(Path(sys.argv[1]))
