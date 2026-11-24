"""Visual-backbone adaptation of the protected ORIGINAL UniFashion CIR branch.

No gate injection. Frozen native spatial tokens -> trainable width projection ->
the original 1408-wide normalization/Q-former. No pooled-vector substitution.
"""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import torch
from torch import nn

from src.fashioniq_evaluation import digest
from src.paper_model_adapters import original_runtime

ORIGINAL_RUNTIME_SHA = 'ab27b7634b40bf271957f67311a775bc7d976184311676dcd957eda875ceed66'
LOADER_VERSION = 'v2_separate_decoder_exact_tensor_check'
EMBEDDING_KEY = 'Qformer.bert.embeddings.word_embeddings.weight'
DECODER_KEY = 'Qformer.cls.predictions.decoder.weight'


def separate_decoder(model):
    """Match the original runtime's independent embedding/LM decoder parameters.

    Call BEFORE creating an optimizer. Keep the decoder bias tie unchanged.
    Do not fix this with assign=True: that can change unrelated aliases too.
    """
    embedding = model.Qformer.bert.embeddings.word_embeddings.weight
    decoder = model.Qformer.cls.predictions.decoder
    if embedding.untyped_storage().data_ptr() == decoder.weight.untyped_storage().data_ptr():
        decoder.weight = nn.Parameter(decoder.weight.detach().clone(), requires_grad=decoder.weight.requires_grad)
    model.Qformer.config.tie_word_embeddings = False


def require_separate_decoder(model):
    embedding = model.Qformer.bert.embeddings.word_embeddings.weight
    decoder = model.Qformer.cls.predictions.decoder.weight
    if embedding.untyped_storage().data_ptr() == decoder.untyped_storage().data_ptr():
        raise ValueError('Embedding and decoder must be independent before loading/optimizer creation')


def check_tensor_transfer(model, state):
    """Verify exact values and dtype, not just names/shapes, including shared biases."""
    loaded = model.state_dict()
    mismatched = [key for key, value in state.items()
                  if loaded[key].dtype != value.dtype or not torch.equal(loaded[key].detach().cpu(), value.detach().cpu())]
    if mismatched:
        raise ValueError('Checkpoint tensor values changed during loading: ' + str(mismatched))


def parent_embedding_diagnostics(state):
    a, b = state[EMBEDDING_KEY].detach().cpu(), state[DECODER_KEY].detach().cpu()
    return {'embedding_shape': list(a.shape), 'decoder_shape': list(b.shape),
            'embedding_equals_decoder': torch.equal(a, b),
            'max_abs_difference': float((a-b).abs().max()),
            'loader_version': LOADER_VERSION}


class SpatialVision(nn.Module):
    # The upstream constructor uses this to create its unchanged Q-former.
    num_features = 1408

    def __init__(self, encoder, kind, native_width):
        super().__init__()
        self.encoder, self.kind, self.native_width = encoder, kind, native_width
        self.encoder.requires_grad_(False).eval()
        for name, values in [('clip_mean', [.48145466, .4578275, .40821073]),
                             ('clip_std', [.26862954, .26130258, .27577711]),
                             ('imagenet_mean', [.485, .456, .406]),
                             ('imagenet_std', [.229, .224, .225])]:
            self.register_buffer(name, torch.tensor(values).view(1, 3, 1, 1), persistent=False)

    def train(self, mode=True):
        super().train(False)
        return self

    def forward(self, pixels):
        # Common TargetPad/resize/crop; only native normalization differs.
        with torch.no_grad():
            if self.kind == 'resnet50':
                x = (pixels * self.clip_std + self.clip_mean - self.imagenet_mean) / self.imagenet_std
                tokens = self.encoder(x).flatten(2).transpose(1, 2)
            else:
                tokens = self.encoder(pixel_values=pixels, return_dict=True).last_hidden_state
        if tokens.ndim != 3 or tokens.shape[-1] != self.native_width:
            raise ValueError('Unexpected visual token shape')
        return tokens.float()


class VisionBridge(nn.Module):
    """Keep old ln_vision.weight/bias names; add only a projection submodule."""
    def __init__(self, native_width, output_width=1408):
        super().__init__()
        self.projection = nn.Linear(native_width, output_width)
        self.weight = nn.Parameter(torch.ones(output_width))
        self.bias = nn.Parameter(torch.zeros(output_width))

    def forward(self, tokens):
        projected = self.projection(tokens.float())
        return nn.functional.layer_norm(projected, (len(self.weight),), self.weight, self.bias, 1e-5)


def adaptation_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if not k.startswith('visual_encoder.')}


def load_parent(model, state):
    if any(k.startswith('attention_fusion.') for k in state):
        raise ValueError('Expected original UniFashion, not an attention-fusion checkpoint')
    expected = {k:v for k,v in model.state_dict().items() if not k.startswith('visual_encoder.')}
    new = {k for k in expected if k.startswith('ln_vision.projection.')}
    if set(state) != set(expected) - new:
        raise ValueError('Parent nonvision tensors differ; refusing partial warm start')
    mismatch = [k for k in state if state[k].shape != expected[k].shape]
    if mismatch:
        raise ValueError('Parent tensor shapes differ: ' + str(mismatch))
    separate_decoder(model)
    require_separate_decoder(model)
    model.load_state_dict(state, strict=False)
    check_tensor_transfer(model, state)
    return sorted(new)


def load_adapted(model, state):
    if set(state) != set(adaptation_state(model)):
        raise ValueError('Incomplete adaptation checkpoint, including vision adapter')
    # Never replace parameters here: the resume caller may already own an optimizer.
    require_separate_decoder(model)
    model.load_state_dict(state, strict=False)
    check_tensor_transfer(model, state)


def verify_parent(path, reference):
    ref = json.loads(Path(reference).read_text(encoding='utf-8'))['provenance']
    if digest(path) != ref['checkpoint_sha256']:
        raise ValueError('Use the immutable, verified original step90000 snapshot')
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if (saved['fingerprint'] != ref['training_fingerprint'] or saved['config'] != ref['training_config']
            or len(saved['history']) != 90000 or saved['cursor'] != [10, 0]):
        raise ValueError('Parent must be the completed original run')
    if any(k.startswith('attention_fusion.') for k in saved['model']):
        raise ValueError('Gate parent is outside this ablation')
    return saved, ref


def verify_assets(assets, upstream, ref):
    manifest = Path(assets) / 'download_manifest.json'
    if digest(manifest) != ref['training_fingerprint']['assets_manifest']:
        raise ValueError('Original assets manifest differs')
    for record in json.loads(manifest.read_text())['files']:
        name = record['path'].replace('\\', '/')
        if name.startswith('third_party/UniFashion/src/'):
            path = Path(upstream) / name.removeprefix('third_party/UniFashion/')
        elif name.startswith('checkpoints/unifashion/bert-base-uncased/'):
            path = Path(assets) / 'bert-base-uncased' / Path(name).name
        else:
            continue
        content = path.read_bytes()
        lf = content.replace(b'\r\n', b'\n')
        if record['sha256'] not in {hashlib.sha256(b).hexdigest() for b in (content, lf, lf.replace(b'\n', b'\r\n'))}:
            raise ValueError('Protected upstream/tokenizer content differs: ' + name)


def make_vision(kind, config, revision=None):
    if kind == 'resnet50':
        from torchvision.models import resnet50, ResNet50_Weights
        weights = ResNet50_Weights.IMAGENET1K_V2
        net = resnet50(weights=weights)
        net = nn.Sequential(*list(net.children())[:-2])
        # Detect a changed cached backbone even when the public weight ID is unchanged.
        h = hashlib.sha256()
        for key, tensor in sorted(net.state_dict().items()):
            h.update(key.encode())
            h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        return SpatialVision(net, kind, 2048), {'weights': weights.url, 'native_width': 2048,
                                               'tokens': 49, 'encoder_tensor_sha256': h.hexdigest()}
    from transformers import CLIPVisionModel
    net, loading = CLIPVisionModel.from_pretrained(config[kind]['model'], revision=revision, output_loading_info=True)
    if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise ValueError('Visual backbone is not completely pretrained: ' + str(loading))
    if net.config.hidden_size != 768 or net.config.patch_size != 32 or net.config.image_size != 224:
        raise ValueError('This experiment requires ViT-B/32 at 224px')
    h = hashlib.sha256()
    for key, tensor in sorted(net.state_dict().items()):
        h.update(key.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return SpatialVision(net, kind, 768), {'model': config[kind]['model'], 'revision': revision,
                                          'native_width': 768, 'tokens': 50,
                                          'encoder_tensor_sha256': h.hexdigest()}


def build_adaptation(kind, config, parent, upstream, assets, archive, scratch, device, revision=None):
    helper = original_runtime(archive, Path(scratch))
    if kind == 'eva_g':
        model, report = helper.build_model(upstream, assets, config, device)
        new_keys = load_parent(model, parent)
        report = {'native_width': 1408, 'tokens': 257, 'new_keys': new_keys,
                  'weights_sha256': digest(Path(assets)/'eva_vit_g.pth')}
    else:
        official = helper.import_retrieval_class(upstream)
        from transformers import BertTokenizer
        from lavis.models.blip2_models.Qformer import BertConfig, BertLMHeadModel
        visual, report = make_vision(kind, config, revision)
        # Matching-width CLIP variants receive identical initial adapters.
        torch.manual_seed(config['seed'])

        class Model(official):
            @classmethod
            def init_tokenizer(cls):
                tokenizer = BertTokenizer.from_pretrained(str(Path(assets)/'bert-base-uncased'), local_files_only=True)
                tokenizer.add_special_tokens({'bos_token': '[DEC]'})
                return tokenizer

            def init_vision_encoder(self, *args):
                self.vit_name = 'eva_clip_g'
                return visual, VisionBridge(visual.native_width)

            @classmethod
            def init_Qformer(cls, n, width, freq):
                cfg = BertConfig.from_pretrained(str(Path(assets)/'bert-base-uncased'), local_files_only=True)
                cfg.encoder_width, cfg.add_cross_attention = width, True
                cfg.cross_attention_freq, cfg.query_length = freq, n
                query = nn.Parameter(torch.empty(1, n, cfg.hidden_size))
                nn.init.normal_(query, std=cfg.initializer_range)
                return BertLMHeadModel(cfg), query

        model = Model(img_size=224, freeze_vit=True, max_txt_len=config['max_txt_len'])
        report['new_keys'] = load_parent(model, parent)
        model.to(device)
    # Upstream gallery extraction otherwise silently autocasts to FP16.
    model.maybe_autocast = lambda *a, **kw: nullcontext()
    if hasattr(model, 'attention_fusion'):
        raise ValueError('Unexpected gate injection')
    report.update(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                  adapter_parameters=sum(p.numel() for n,p in model.named_parameters() if n.startswith('ln_vision.projection.')),
                  original_runtime_sha256=ORIGINAL_RUNTIME_SHA)
    base_count = report['trainable_parameters'] - report['adapter_parameters']
    if base_count != 210434366:
        raise ValueError(f'Non-adapter parameter count differs from original UniFashion: {base_count}')
    report.update(loader_version=LOADER_VERSION, non_adapter_trainable_parameters=base_count,
                  parent_tensor_transfer_exact=True,
                  parent_tensor_count_checked=len(parent), embedding_decoder_independent=True,
                  parent_embedding_diagnostics=parent_embedding_diagnostics(parent))
    return model, report
