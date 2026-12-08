"""CPU-only Recall@5/10/50 analysis of the verified original UniFashion 90k run.

This derives new metrics from saved ranks. It does not change the historical
10/50 protocol fingerprint, run model inference, or use backbone-ablation runs.
"""
import argparse
from datetime import date, datetime, timedelta, timezone
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fashioniq_completion import read_result, require
from src.fashioniq_evaluation import CATEGORIES, digest, protocol

KS = (5, 10, 50)
METHODS = ('unifashion_image_score', 'unifashion_image_caption_score')
DEFAULT_RESULTS = ROOT / 'logs/week43_44_unifashion_completion/evidence_completed_20261102/final_results'
DEFAULT_DATA = ROOT / 'logs/week41_fashioniq_evaluation/evaluation_data'
DEFAULT_RECEIPT = ROOT / 'logs/week43_44_unifashion_completion/evidence_import.json'
DEFAULT_OUTPUT = ROOT / 'logs/fashioniq_recall_at_k'
COUNTS = {'dress': 2017, 'shirt': 2038, 'toptee': 1961}


def summarize_at_k(frame, galleries):
    """One-based inclusive cutoffs; category macro differs from pooled micro."""
    require(set(frame.category) == set(CATEGORIES), 'Missing or unexpected categories')
    require(pd.api.types.is_integer_dtype(frame.target_rank.dtype), 'Ranks must be integers')
    rows = []
    for category in CATEGORIES:
        part = frame[frame.category == category]
        ranks = part.target_rank
        require(((ranks >= 1) & (ranks < len(galleries[category]))).all(), 'Rank outside gallery')
        hits = {f'hits@{k}': int((ranks <= k).sum()) for k in KS}
        rows.append({'category': category, 'queries': len(part), 'gallery_size': len(galleries[category]),
                     **hits, **{f'Recall@{k}': 100 * hits[f'hits@{k}'] / len(part) for k in KS}})
    rows.append({'category': 'MACRO', 'queries': len(frame), 'gallery_size': None,
                 **{f'hits@{k}': None for k in KS},
                 **{f'Recall@{k}': float(np.mean([r[f'Recall@{k}'] for r in rows])) for k in KS}})
    rows.append({'category': 'MICRO', 'queries': len(frame), 'gallery_size': None,
                 **{f'hits@{k}': int((frame.target_rank <= k).sum()) for k in KS},
                 **{f'Recall@{k}': 100 * float((frame.target_rank <= k).mean()) for k in KS}})
    return rows


def verify_import_hashes(results, receipt_path):
    receipt = json.loads(Path(receipt_path).read_text(encoding='utf8'))
    names = ['status.json', 'provenance.json']
    names += [m + suffix for m in METHODS for suffix in ('.json', '_per_query.csv')]
    checked = {}
    for name in names:
        actual = digest(Path(results) / name)
        require(actual == receipt['files']['final_results/' + name], 'Source hash mismatch: ' + name)
        checked[name] = actual
    return checked


def relative_link(path, output):
    return Path(os.path.relpath(path, output)).as_posix()


def table_md(rows):
    lines = ['| Danh mục | Số truy vấn | Recall@5 (%) | Recall@10 (%) | Recall@50 (%) |',
             '|---|---:|---:|---:|---:|']
    for r in rows:
        label = {'MACRO': 'Macro (trung bình đều)', 'MICRO': 'Micro (gộp truy vấn)'}.get(r['category'], r['category'])
        count = f"{r['queries']:,}".replace(',', '.')
        values = ' | '.join(f"{r[f'Recall@{k}']:.2f}".replace('.', ',') for k in KS)
        lines.append(f'| {label} | {count} | {values} |')
    return '\n'.join(lines)


def plot_curves(summary, output):
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/mpl'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.6), sharex=True, sharey=True)
    styles = [('Không cộng caption gallery', '#2166ac', 'o'),
              ('Có cộng caption gallery', '#b35806', 's')]
    for ax, category in zip(axes.flat, (*CATEGORIES, 'MACRO')):
        for method, (label, color, marker) in zip(METHODS, styles):
            row = next(r for r in summary[method] if r['category'] == category)
            ax.plot(KS, [row[f'Recall@{k}'] for k in KS], color=color, marker=marker,
                    label=label, linewidth=1.7, markersize=5)
        count = f'{COUNTS.get(category, 6016):,}'.replace(',', '.')
        ax.set_title('Macro — trung bình đều 3 danh mục' if category == 'MACRO' else f'{category} — {count} truy vấn')
        ax.set_xticks(KS)
        ax.set_xlim(2, 53)
        ax.set_ylim(0, 100)
        ax.grid(alpha=.22)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_ylabel('Recall@K (%)')
        ax.set_xlabel('K')
    fig.suptitle('FashionIQ validation — UniFashion gốc, step 90.000', fontsize=13)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False)
    fig.tight_layout(rect=(0, .06, 1, .95))
    for suffix in ('png', 'svg', 'pdf'):
        fig.savefig(output / f'recall_at_k.{suffix}', dpi=180, bbox_inches='tight')
    plt.close(fig)


def report_text(summary, deltas, results, output, report_date, checkpoint):
    visual = next(r for r in summary[METHODS[0]] if r['category'] == 'MACRO')
    caption = next(r for r in summary[METHODS[1]] if r['category'] == 'MACRO')
    fmt = lambda x: f'{x:.2f}'.replace('.', ',')
    scores = lambda r: '/'.join(fmt(r[f'Recall@{k}']) for k in KS)
    counts = [next(r for r in summary[METHODS[1]] if r['category'] == c) for c in CATEGORIES]
    extra_10 = sum(r['hits@10'] - r['hits@5'] for r in counts)
    extra_50 = sum(r['hits@50'] - r['hits@10'] for r in counts)
    missed = sum(r['queries'] - r['hits@50'] for r in counts)
    lines = [
        '# Báo cáo Recall theo ngưỡng K và danh mục FashionIQ', '',
        '**Nhiệm vụ:** Tính Recall@K tại K = 5, 10, 50, phân tách theo dress, shirt và toptee.', '',
        f'**Ngày tổng hợp:** {date.fromisoformat(report_date).strftime("%d/%m/%Y")}. '
        '**Trạng thái:** hoàn tất phân tích cho checkpoint UniFashion gốc ở step 90.000 trên toàn bộ validation.', '',
        '## 1. Mục tiêu và phạm vi', '',
        'Phân tích bổ sung Recall@5 và đối chiếu lại Recall@10/@50 để quan sát tỷ lệ tìm đúng sản phẩm '
        'khi chỉ hiển thị ít kết quả và khi mở rộng danh sách. Nguồn đầu vào là thứ hạng từng truy vấn '
        'đã xuất từ lượt đánh giá checkpoint hoàn tất 10 epoch, FP32, batch 2, seed 42. '
        'Phân tích chạy trên CPU; không huấn luyện hoặc chạy suy luận mô hình mới.', '',
        'Hai cách tính điểm sử dụng cùng checkpoint và cùng truy vấn: **image score** chỉ so với đặc trưng '
        'ảnh gallery; **image + caption score** cộng thêm độ tương đồng với caption của sản phẩm trong gallery. '
        'Cả hai vẫn dùng ảnh tham chiếu và văn bản chỉnh sửa làm đầu vào truy vấn. Vì vậy, image score '
        'không có nghĩa là truy vấn chỉ dùng ảnh.', '',
        '## 2. Dữ liệu và giao thức', '',
        '| Danh mục | Truy vấn validation | Gallery trước khi loại ảnh tham chiếu |',
        '|---|---:|---:|',
        '| dress | 2.017 | 3.817 |', '| shirt | 2.038 | 6.346 |', '| toptee | 1.961 | 5.373 |',
        '| Tổng | 6.016 | 15.536 mục ảnh theo danh mục |', '',
        'Gallery được giữ nguyên theo danh mục chính thức; ảnh tham chiếu bị loại khỏi thứ hạng của chính '
        'truy vấn đó. Các gallery chứa tổng cộng 15.415 image ID duy nhất. Thứ hạng bắt đầu từ 1; '
        'target ở đúng vị trí K vẫn được tính là hit.', '',
        '`Recall@K (%) = 100 × số truy vấn có target_rank ≤ K / tổng số truy vấn`.', '',
        '**Macro** là trung bình đều Recall của ba danh mục. **Micro** tính trên toàn bộ 6.016 truy vấn. '
        'Macro không phải tổng hit chia tổng query vì số truy vấn các danh mục khác nhau. '
        'Mỗi query chỉ có một target được gán nhãn; các sản phẩm khác có thể hợp ý người dùng nhưng '
        'không được tính là hit trong giao thức này.', '',
        'Đây là **validation**, không phải test chính thức. Kết quả không được đổi tên thành test Recall.', '',
        '## 3. Kiểm chứng đầu vào', '',
        'Đã đối chiếu SHA-256 của hai file dự đoán, hai file kết quả JSON, provenance và status với '
        'receipt nhập bằng chứng ban đầu. Các kiểm tra xác nhận cùng checkpoint step 90.000, '
        'đúng runtime của run gốc, đủ 6.016 query không trùng, đúng text/ID/gallery, '
        'không xếp ảnh tham chiếu, và thứ hạng target khớp vị trí trong danh sách top-50. '
        'Recall@10/@50 tính lại khớp kết quả đã lưu; Recall@5 được tính bổ sung trực tiếp từ rank.', '',
        'Giao thức lịch sử trong các file nguồn vẫn giữ K = 10, 50. File `metrics.json` của phân tích mới '
        'ghi riêng K = 5, 10, 50; không sửa fingerprint hoặc viết lại kết quả cũ. '
        'Kiểm chứng này xác nhận tính nhất quán của các artifact đã lưu, không thay thế một lượt inference độc lập.', '',
        f'Checkpoint SHA-256: `{checkpoint}`.', '',
        '## 4. Kết quả Recall theo danh mục', '',
        'Các số trong bảng là phần trăm, làm tròn hai chữ số; phép tính và chênh lệch sử dụng số chưa làm tròn.', '',
        '### 4.1 Có cộng score caption gallery', '', table_md(summary[METHODS[1]]), '',
        '### 4.2 Không cộng score caption gallery', '', table_md(summary[METHODS[0]]), '',
        '### 4.3 Chênh lệch do cộng caption gallery', '',
        'Đơn vị dưới đây là **điểm phần trăm**, không phải phần trăm cải thiện tương đối.', '',
        '| Danh mục | Δ Recall@5 | Δ Recall@10 | Δ Recall@50 |', '|---|---:|---:|---:|']
    lines += [f"| {r['category']} | " + ' | '.join(f"{r[f'delta_Recall@{k}_pp']:+.2f}".replace('.', ',') for k in KS) + ' |' for r in deltas]
    lines += ['', '![Recall theo K và danh mục](recall_at_k.png)', '',
        '## 5. Phân tích', '',
        f'Với caption gallery, macro Recall@5/@10/@50 lần lượt đạt **{scores(caption)}%**. '
        f'Không cộng score caption, các giá trị tương ứng là **{scores(visual)}%**. '
        'Caption giúp tăng điểm tổng hợp ở cả ba danh mục và cả ba ngưỡng K trong cùng checkpoint. '
        'Đây là so sánh hai cách scoring, không phải hiệu quả của một lần fine-tune mới.', '',
        f'Khi tăng từ K = 5 lên K = 10, cách scoring có caption tìm thêm target cho **{extra_10} query**; '
        f'từ K = 10 lên K = 50 tìm thêm **{extra_50} query**. Vẫn còn **{format(missed, ",").replace(",", ".")} query** có target nằm ngoài top-50. '
        'Việc mở rộng K làm tăng tỷ lệ tìm thấy target nhưng đòi hỏi người dùng xem nhiều kết quả hơn; '
        'Recall tăng theo K là tính chất của thước đo với cùng thứ hạng, không chứng minh mô hình được cải thiện.', '',
        'Với caption, toptee có Recall cao nhất và shirt thấp nhất ở cả ba ngưỡng. '
        'Không cộng caption, toptee cao nhất tại K = 5/50, còn shirt cao nhất tại K = 10. '
        'Thứ tự này mô tả kết quả đo, chưa đủ cơ sở kết luận danh mục nào khó hơn về ngữ nghĩa vì '
        'quy mô gallery và phân bố truy vấn cũng khác nhau.', '',
        '## 6. Giới hạn và liên hệ với ablation backbone', '',
        'Nhiệm vụ Recall theo K đã hoàn tất trong phạm vi checkpoint UniFashion gốc. Các run thay backbone '
        'ResNet/CLIP/FashionCLIP bị nghi vấn loader không được dùng trong báo cáo này. '
        'Chưa chạy lại notebook v2 nên chưa có kết quả GPU để kết luận hiệu quả bản sửa hoặc so sánh backbone '
        'có kiểm soát. Hai hạng mục cần được theo dõi riêng.', '',
        'Checkpoint đã được chọn dựa trên validation trong các lần đánh giá trước; đây không phải phép đo '
        'trên tập test chưa từng sử dụng. Báo cáo không suy ra chất lượng mọi sản phẩm liên quan, '
        'độ hài lòng người dùng, tốc độ hệ thống hoặc ưu thế SOTA từ các số Recall này.', '',
        '## 7. Tệp minh chứng và cách chạy lại', '',
        '- [Bảng số liệu và số hit](recall_at_k.csv); [kết quả JSON](metrics.json).',
        '- [Chênh lệch caption](caption_gain.csv); [hit theo từng query](per_query_hits.csv).',
        '- [Biểu đồ PNG](recall_at_k.png), [SVG](recall_at_k.svg), [PDF](recall_at_k.pdf).',
        '- [Kiểm chứng và nguồn dữ liệu](verification.json); [trạng thái](status.json).',
        '- [Kết quả kiểm thử CPU](tests.xml).',
        f'- [Mã tính và tạo báo cáo]({relative_link(ROOT / "scripts/report_fashioniq_recall_at_k.py", output)}).',
        f'- [Kiểm thử các biên K và macro/micro]({relative_link(ROOT / "tests/test_fashioniq_recall_at_k.py", output)}).',
        f'- [Dự đoán nguồn có caption]({relative_link(results / (METHODS[1] + "_per_query.csv"), output)}).',
        f'- [Dự đoán nguồn không caption]({relative_link(results / (METHODS[0] + "_per_query.csv"), output)}).', '',
        'Chạy từ thư mục gốc repository trong môi trường Python đã có numpy, pandas và matplotlib:', '',
        '```powershell',
        '.venv/Scripts/python.exe -B -m pytest tests/test_fashioniq_recall_at_k.py -q --junitxml=logs/fashioniq_recall_at_k/tests.xml',
        f'.venv/Scripts/python.exe -B scripts/report_fashioniq_recall_at_k.py --report-date {report_date}',
        '```', '', 'Không cần checkpoint weights, Colab hay GPU. Lệnh tạo lại các artifact trong '
        '`logs/fashioniq_recall_at_k/` và giữ nguyên các file đánh giá nguồn.', '',
        '## 8. Đoạn tóm tắt dùng cho báo cáo tuần', '',
        f'Trong hạng mục này, đã tính bổ sung Recall@5 và kiểm chứng lại Recall@10/@50 của checkpoint '
        f'UniFashion gốc sau 90.000 bước cập nhật trên toàn bộ 6.016 truy vấn validation FashionIQ. '
        f'Kết quả được phân tách theo dress, shirt và toptee, đồng thời tổng hợp bằng macro và micro. '
        f'Với score kết hợp ảnh và caption gallery, macro Recall@5/@10/@50 đạt {scores(caption)}%; '
        f'khi không cộng score caption, các giá trị là {scores(visual)}%. '
        'Caption cải thiện kết quả tổng hợp ở mọi danh mục và ngưỡng K trong thí nghiệm này. '
        'Phép tính tái sử dụng thứ hạng và top-50 đã lưu, được kiểm tra hash, độ phủ truy vấn và tính nhất quán '
        'của target rank; không chạy lại huấn luyện hoặc suy luận GPU. Nhiệm vụ đánh giá theo K đã hoàn tất '
        'cho mô hình gốc; việc chạy lại ablation backbone bằng loader đã sửa vẫn là hạng mục riêng chưa hoàn tất.', '']
    return '\n'.join(lines)


def generate(results=DEFAULT_RESULTS, eval_data=DEFAULT_DATA, receipt=DEFAULT_RECEIPT,
             output=DEFAULT_OUTPUT, report_date=None):
    results, eval_data, receipt, output = map(Path, (results, eval_data, receipt, output))
    report_date = report_date or datetime.now(timezone(timedelta(hours=7))).date().isoformat()
    date.fromisoformat(report_date)
    require(output.resolve() not in {results.resolve(), eval_data.resolve(), receipt.parent.resolve()},
            'Output must be separate from source evidence')
    hashes = verify_import_hashes(results, receipt)
    queries, galleries, original_protocol = protocol(eval_data)
    require(queries.groupby('category').size().to_dict() == COUNTS, 'Expected full FashionIQ validation')
    require({c: len(galleries[c]) for c in CATEGORIES} == {'dress': 3817, 'shirt': 6346, 'toptee': 5373}, 'Unexpected galleries')
    require(len(set().union(*map(set, galleries.values()))) == 15415, 'Unexpected unique gallery count')
    summary, frames, provenance = {}, [], {}
    for method in METHODS:
        verified = read_result(results, method, eval_data, variant='original', expected_steps=90000)
        frame = pd.read_csv(results / (method + '_per_query.csv'), keep_default_na=False)
        summary[method] = summarize_at_k(frame, galleries)
        for row, previous in zip(summary[method], verified['summary'], strict=True):
            for k in (10, 50):
                require(np.isclose(row[f'Recall@{k}'], previous[f'Recall@{k}'], atol=1e-10, rtol=0), 'Historical Recall changed')
        derived = frame[['category', 'triplet_id', 'candidate', 'target', 'target_rank']].copy()
        derived.insert(0, 'method', method)
        for k in KS:
            derived[f'hit@{k}'] = (derived.target_rank <= k).astype(int)
        frames.append(derived)
        provenance[method] = verified['provenance']
    a, b = (provenance[m] for m in METHODS)
    require(a['checkpoint_sha256'] == b['checkpoint_sha256'] and a['training_fingerprint'] == b['training_fingerprint'],
            'Scoring variants must use the same checkpoint/run')
    deltas = [{'category': v['category'], 'queries': v['queries'],
               **{f'delta_Recall@{k}_pp': c[f'Recall@{k}'] - v[f'Recall@{k}'] for k in KS}}
              for v, c in zip(summary[METHODS[0]], summary[METHODS[1]], strict=True)]
    # Write only after source, coverage, ranking and historical-summary checks pass.
    output.mkdir(parents=True, exist_ok=True)
    flat = pd.DataFrame([{'method': m, **r} for m in METHODS for r in summary[m]])
    for col in ('queries', 'gallery_size', *(f'hits@{k}' for k in KS)):
        flat[col] = flat[col].astype('Int64')
    flat.to_csv(output / 'recall_at_k.csv', index=False)
    pd.DataFrame(deltas).to_csv(output / 'caption_gain.csv', index=False)
    pd.concat(frames, ignore_index=True).to_csv(output / 'per_query_hits.csv', index=False)
    metrics = {'analysis': 'Recall from previously saved original UniFashion 90k rankings',
               'date': report_date, 'split': 'val', 'ks': list(KS), 'unit': 'percent',
               'rank_origin': 1, 'cutoff_rule': 'target_rank <= K',
               'checkpoint_sha256': a['checkpoint_sha256'], 'optimizer_steps': 90000,
               'summary': summary, 'caption_gain_percentage_points': deltas}
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf8')
    plot_curves(summary, output)
    (output / 'weekly_report.md').write_text(report_text(summary, deltas, results, output, report_date,
                                                      a['checkpoint_sha256']), encoding='utf8')
    verification = {'date': report_date, 'source_results': relative_link(results, output),
                    'source_import_receipt': relative_link(receipt, output), 'source_receipt_sha256': digest(receipt),
                    'source_hashes': hashes, 'original_evaluation_protocol': original_protocol,
                    'derived_cutoffs': list(KS), 'queries_per_method': len(queries),
                    'categories': COUNTS, 'checkpoint_sha256': a['checkpoint_sha256'],
                    'source_provenance': provenance,
                    'checks': ['source hashes match original import receipt', 'original model at step 90000',
                               'full query coverage, text and IDs match', 'valid reference-excluded gallery rankings',
                               'target rank agrees with position in top50', 'Recall10/50 reproduce saved summaries',
                               'same checkpoint and training fingerprint for both scoring variants'],
                    'environment': {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__},
                    'code_sha256': {name: digest(ROOT / name) for name in [
                        'scripts/report_fashioniq_recall_at_k.py', 'src/fashioniq_completion.py', 'src/fashioniq_evaluation.py']},
                    'outputs_sha256': {p.name: digest(p) for p in [output / n for n in [
                        'recall_at_k.csv', 'caption_gain.csv', 'per_query_hits.csv', 'metrics.json',
                        'weekly_report.md', 'recall_at_k.png', 'recall_at_k.svg', 'recall_at_k.pdf']]}}
    (output / 'verification.json').write_text(json.dumps(verification, indent=2), encoding='utf8')
    status = {'status': 'completed', 'task': 'Recall@5/10/50 by FashionIQ category',
              'scope': 'original UniFashion FP32 batch2 seed42 step90000; both scoring variants',
              'split': 'val', 'queries_per_method': 6016, 'methods': list(METHODS),
              'ks': list(KS), 'new_training': False, 'new_gpu_inference': False,
              'backbone_v2_results_used': False, 'fixed_loader_gpu_runs_completed': False}
    (output / 'status.json').write_text(json.dumps(status, indent=2), encoding='utf8')
    print(flat[['method', 'category', 'Recall@5', 'Recall@10', 'Recall@50']].to_string(index=False))
    print('Report:', output / 'weekly_report.md')
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=DEFAULT_RESULTS)
    p.add_argument('--eval-data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--evidence-receipt', type=Path, default=DEFAULT_RECEIPT)
    p.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--report-date', help='ISO report date; default is today in UTC+07')
    a = p.parse_args()
    generate(a.results, a.eval_data, a.evidence_receipt, a.output, a.report_date)


if __name__ == '__main__':
    main()
