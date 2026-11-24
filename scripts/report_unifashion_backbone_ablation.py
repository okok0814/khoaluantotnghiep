"""Audit complete backbone-ablation evidence; never fill pending cells with old results."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from src.fashioniq_evaluation import CATEGORIES, digest, protocol, summarize
from src.paper_comparison import identity, paired_bootstrap, write_json

BACKBONES = ('eva_g', 'resnet50', 'clip', 'fashionclip')
METHODS = ('image_score', 'image_caption_score')
EVAL_DATA = ROOT/'logs/week41_fashioniq_evaluation/evaluation_data'


def verify_predictions(path, queries, galleries):
    df = pd.read_csv(path, dtype={'category': str, 'candidate': str, 'target': str, 'text': str}, keep_default_na=False)
    keys = ['category', 'candidate', 'target', 'text']
    expected = queries.sort_values(keys)[keys].reset_index(drop=True)
    if not df.sort_values(keys)[keys].reset_index(drop=True).equals(expected):
        raise ValueError('Evaluation query identities differ: ' + str(path))
    for row in df.to_dict('records'):
        rank = row['target_rank']
        gallery = galleries[row['category']]
        top = json.loads(row['top50'])
        if (rank != int(rank) or not 1 <= rank < len(gallery)
                or row['hit@10'] != int(rank <= 10) or row['hit@50'] != int(rank <= 50)
                or len(top) != 50 or len(set(top)) != 50 or row['candidate'] in top
                or not set(top).issubset(gallery)
                or ((row['target'] in top) != (rank <= 50))
                or (rank <= 50 and top[int(rank)-1] != row['target'])):
            raise ValueError('Invalid ranks/top-50: ' + str(path))
    return df


def build_report(experiment, output, eval_data=EVAL_DATA):
    experiment, output = Path(experiment), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spec_path = experiment/'experiment_spec.json'
    spec = json.loads(spec_path.read_text()) if spec_path.exists() else None
    cfg = spec['config'] if spec else json.loads((ROOT/'configs/unifashion_backbone_ablation.json').read_text())
    queries, galleries, fingerprint = protocol(eval_data)
    if spec and spec['protocol'] != fingerprint:
        raise ValueError('Report protocol differs')
    rows, progress, predictions, curves = [], [], {}, {}
    for backbone in BACKBONES:
        folder = experiment/backbone
        status_path = folder/'status.json'
        completed, status = 0, 'pending'
        if status_path.exists():
            if spec is None:
                raise ValueError('Missing experiment specification')
            state = json.loads(status_path.read_text())
            run_spec = json.loads((folder/'run_spec.json').read_text())
            if (state['experiment_id'] != identity(spec) or run_spec['experiment_id'] != identity(spec)
                    or run_spec['backbone'] != backbone or state['planned_steps'] != cfg['steps']):
                raise ValueError('Training status belongs to another experiment')
            completed = state['completed_steps']
            hist = pd.read_csv(folder/'training_history.csv')
            if (digest(folder/'training_history.csv') != state['training_history_sha256']
                    or hist.step.tolist() != list(range(1, completed+1))
                    or not np.isfinite(hist[['loss','loss_itc','loss_itm','loss_ttc','grad_norm','update_seconds']].to_numpy()).all()
                    or completed > cfg['steps'] or state['samples_seen'] != completed*cfg['batch_size']):
                raise ValueError('Training history integrity/progress mismatch')
            curves[backbone] = hist
            status = 'trained; evaluation pending' if completed == cfg['steps'] else 'training partial'
        evaluation = folder/'evaluation'
        if (evaluation/'status.json').exists():
            ev = json.loads((evaluation/'status.json').read_text())
            if (completed != cfg['steps'] or ev['status'] != 'evaluation_completed'
                    or ev['queries'] != 6016 or ev['experiment_id'] != identity(spec)):
                raise ValueError('Incomplete/mismatched run cannot enter the comparison')
            expected_files = {m+s for m in METHODS for s in ('.json','_per_query.csv')}
            if set(ev['files']) != expected_files:
                raise ValueError('Incomplete evaluation file manifest')
            for name, sha in ev['files'].items():
                if digest(evaluation/name) != sha:
                    raise ValueError('Evaluation evidence file changed: '+name)
            for method in METHODS:
                result = json.loads((evaluation/(method+'.json')).read_text())
                prov = result['provenance']
                if (result['method'] != method or result['protocol'] != fingerprint or prov['experiment_id'] != identity(spec)
                        or prov['checkpoint_sha256'] != state['checkpoint_sha256'] or prov['backbone'] != backbone
                        or prov['adaptation_steps'] != cfg['steps'] or prov['parent_sha256'] != spec['parent_sha256']
                        or prov['gallery_captions_sha256'] != spec['gallery_captions_sha256']
                        or prov['model_report'] != run_spec['model_report']):
                    raise ValueError('Result provenance differs')
                pred = verify_predictions(evaluation/(method+'_per_query.csv'), queries, galleries)
                recalculated = summarize(pred.to_dict('records'), galleries)
                for actual, recorded in zip(recalculated, result['summary']):
                    if (actual['category'] != recorded['category'] or actual['queries'] != recorded['queries']
                            or any(abs(actual[k]-recorded[k]) > 1e-8 for k in ('Recall@10','Recall@50'))):
                        raise ValueError('Recall summary differs from per-query ranks')
                if len(result['summary']) != len(recalculated):
                    raise ValueError('Missing category/macro/micro summary')
                predictions[(backbone, method)] = pred
                rows += [{'backbone': backbone, 'scoring': method, **r} for r in recalculated]
            status = 'evaluated'
        progress.append({'backbone': backbone, 'saved_steps': completed, 'planned_steps': cfg['steps'], 'status': status})
    pd.DataFrame(progress).to_csv(output/'progress.csv', index=False)
    table = pd.DataFrame(rows, columns=['backbone','scoring','category','queries','gallery_size','Recall@10','Recall@50'])
    table.to_csv(output/'recall.csv', index=False)
    paired = []
    for method in METHODS:
        if ('eva_g',method) in predictions:
            for backbone in BACKBONES[1:]:
                if (backbone,method) in predictions:
                    paired += [{'backbone': backbone, 'reference': 'eva_g', 'scoring': method, **r}
                               for r in paired_bootstrap(predictions[(backbone,method)], predictions[('eva_g',method)])]
    pd.DataFrame(paired, columns=['backbone','reference','scoring','metric','estimate','lower95','upper95','replicates','seed','unit']).to_csv(output/'paired_vs_eva.csv', index=False)
    completed_all = all(p['status'] == 'evaluated' for p in progress)
    lines = ['# Báo cáo — Ablation backbone thị giác trong UniFashion', '',
        '**Trạng thái:** ' + ('Đã hoàn tất bốn lượt thích nghi và đánh giá full validation.' if completed_all
                              else 'Chưa hoàn tất toàn bộ thí nghiệm; các mục pending chưa có kết quả đo.'), '',
        '## Mục tiêu và thiết kế', '',
        'Đánh giá ResNet-50, CLIP ViT-B/32 và FashionCLIP ViT-B/32 trong nhánh truy xuất UniFashion gốc; '
        'thêm EVA-G continuation làm đối chứng cùng ngân sách. Không sử dụng attention gate. '
        'Cả bốn nhánh khởi tạo từ cùng checkpoint UniFashion gốc step 90.000. '
        'Encoder thị giác đóng băng; ba encoder thay thế có projection học được vào chiều 1.408 của Q-former. '
        'Q-former, các head truy xuất và normalization tiếp tục được cập nhật. EVA-G giữ giao diện gốc, không thêm projection.', '',
        f'Cấu hình: {cfg["steps"]:,} cập nhật bổ sung/nhánh, batch {cfg["batch_size"]}, '
        f'{cfg["steps"]*cfg["batch_size"]:,} lượt mẫu/nhánh, AdamW mới, LR cố định {cfg["learning_rate"]:g}, '
        f'FP32, seed {cfg["seed"]}. Cùng thứ tự batch, ảnh nguồn, TargetPad/224px, văn bản, caption và các loss ITC/ITM/TTC. '
        'Checkpoint đánh giá được chọn theo ngân sách cố định, không chọn theo điểm val.', '',
        '## Tiến độ từ bằng chứng lưu trên đĩa', '',
        '| Backbone | Cập nhật đã lưu | Mục tiêu | Trạng thái |', '|---|---:|---:|---|']
    lines += [f'| {p["backbone"]} | {p["saved_steps"]:,} | {p["planned_steps"]:,} | {p["status"]} |' for p in progress]
    lines += ['', '## Kết quả Recall', '',
        'Đánh giá trên toàn bộ 6.016 query validation; gallery chính thức theo dress/shirt/toptee, loại ảnh tham chiếu. '
        'Bảng chính dùng image score; bảng phụ cộng score caption gallery cùng trọng số 1. '
        'Macro là trung bình không trọng số của ba category. Đây không phải test leaderboard.', '',
        '| Backbone | Scoring | Macro R@10 (%) | Macro R@50 (%) |', '|---|---|---:|---:|']
    for backbone in BACKBONES:
        for method in METHODS:
            subset = table[(table.backbone == backbone) & (table.scoring == method) & (table.category == 'MACRO')]
            vals = 'pending | pending' if subset.empty else f'{subset.iloc[0]["Recall@10"]:.2f} | {subset.iloc[0]["Recall@50"]:.2f}'
            lines.append(f'| {backbone} | {method} | {vals} |')
    lines += ['', 'Chi tiết từng category: `recall.csv`. Chênh lệch ghép cặp với EVA-G cùng ngân sách: '
        '`paired_vs_eva.csv`; CI bootstrap theo query, không phải độ biến thiên giữa các seed.', '',
        '## Giới hạn diễn giải', '',
        '- Đây là thích nghi cùng số cập nhật từ một checkpoint đã học với EVA-G; không phải huấn luyện lại từ đầu và không bảo đảm hội tụ.',
        '- EVA-G có lợi thế tương thích với biểu diễn đã học; các nhánh khác phải học projection mới. Số token, số tham số adapter và thời gian tính toán khác nhau.',
        '- CLIP OpenAI và FashionCLIP 2.0 không chỉ khác dữ liệu thời trang: FashionCLIP 2.0 dựa trên LAION CLIP. Không quy toàn bộ chênh lệch cho fine-tuning miền thời trang.',
        '- Geometry đầu vào chung khác recipe đánh giá gốc của từng encoder. ResNet dùng normalization ImageNet; CLIP/FashionCLIP dùng normalization CLIP.',
        '- Một seed chỉ hỗ trợ kết luận thăm dò. Cần thêm seed/ngân sách nếu muốn kết luận ổn định trong bài báo.', '',
        'Nguồn backbone: [TorchVision ResNet-50](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html), '
        '[OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32), '
        '[FashionCLIP](https://github.com/patrickjohncyh/fashion-clip).', '',
        '## Công việc tiếp theo', '',
        ('Phân tích chênh lệch theo category, kiểm tra đường loss và cân nhắc lặp seed 43/44 với thư mục riêng.' if completed_all else
         'Tiếp tục các nhánh chưa đủ ngân sách, chạy full validation cho từng nhánh rồi tạo lại báo cáo. Không thay kết quả pending bằng số liệu EVA-G lịch sử.'), '']
    (output/'weekly_report.md').write_text('\n'.join(lines), encoding='utf-8')
    if curves:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8,4.5))
        timing = []
        for backbone, h in curves.items():
            ax.plot(h.step, h.loss.rolling(100,min_periods=1).mean(), label=backbone)
            timing.append({'backbone': backbone, 'saved_steps': len(h),
                           'mean_update_seconds_excluding_checkpoint_io': h.update_seconds.mean(),
                           'peak_vram_gib': h.peak_vram_gib.max()})
        ax.set(xlabel='Additional optimizer updates', ylabel='Training loss (rolling mean, 100 updates)')
        ax.legend(); fig.tight_layout(); fig.savefig(output/'training_curves.png', dpi=180); plt.close(fig)
        pd.DataFrame(timing).to_csv(output/'timing.csv', index=False)
    write_json(output/'verification.json', {'all_four_evaluated': completed_all,
        'experiment_id': identity(spec) if spec else None, 'progress': progress,
        'checks': 'status/source identities, file SHA256, all query identities, ranks/top50, Recall recalculation',
        'limitation': 'No replay of GPU scoring; no training-seed confidence interval'})
    return progress


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--eval-data', type=Path, default=EVAL_DATA)
    a = p.parse_args()
    print(json.dumps(build_report(a.experiment, a.output, a.eval_data), indent=2))


if __name__ == '__main__':
    main()
