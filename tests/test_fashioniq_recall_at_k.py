"""Check inclusive cutoffs, aggregation, and preservation of source evidence."""
import json

import pandas as pd
import pytest

from scripts.report_fashioniq_recall_at_k import METHODS, summarize_at_k, verify_import_hashes
from src.fashioniq_evaluation import digest


def fixture_predictions():
    return pd.DataFrame([
        {'category': category, 'target_rank': rank}
        for category, ranks in [('dress', [1, 5, 6, 10, 11, 50, 51]),
                                ('shirt', [5]), ('toptee', [51, 51])]
        for rank in ranks
    ])


def test_cutoffs_include_exact_k_and_macro_is_not_micro():
    galleries = {c: [f'{c}_{i}' for i in range(60)] for c in ('dress', 'shirt', 'toptee')}
    result = {r['category']: r for r in summarize_at_k(fixture_predictions(), galleries)}
    assert [result['dress'][f'hits@{k}'] for k in (5, 10, 50)] == [2, 4, 6]
    assert result['MACRO']['Recall@5'] == pytest.approx(100 * (2 / 7 + 1 + 0) / 3)
    assert result['MICRO']['Recall@5'] == 30
    assert result['MICRO']['Recall@10'] == 50
    assert result['MICRO']['Recall@50'] == 70
    assert result['MACRO']['hits@5'] is None
    for r in result.values():
        assert 0 <= r['Recall@5'] <= r['Recall@10'] <= r['Recall@50'] <= 100


@pytest.mark.parametrize('bad_rank', [0, 60, 5.5, float('nan')])
def test_invalid_or_reference_inclusive_rank_is_rejected(bad_rank):
    frame = fixture_predictions()
    if not isinstance(bad_rank, int):
        frame['target_rank'] = frame.target_rank.astype(float)
    frame.loc[0, 'target_rank'] = bad_rank
    with pytest.raises(ValueError, match='[Rr]ank'):
        summarize_at_k(frame, {c: list(range(60)) for c in ('dress', 'shirt', 'toptee')})


def test_missing_category_cannot_be_reported_as_full_macro():
    frame = fixture_predictions()
    with pytest.raises(ValueError, match='categories'):
        summarize_at_k(frame[frame.category != 'toptee'],
                       {c: list(range(60)) for c in ('dress', 'shirt', 'toptee')})


def test_changed_source_is_rejected_before_regenerating_report(tmp_path):
    source = tmp_path / 'final_results'
    source.mkdir()
    names = ['status.json', 'provenance.json']
    names += [m + s for m in METHODS for s in ('.json', '_per_query.csv')]
    for name in names:
        (source / name).write_text('original', encoding='utf8')
    receipt = tmp_path / 'evidence_import.json'
    receipt.write_text(json.dumps({'files': {'final_results/' + n: digest(source / n) for n in names}}), encoding='utf8')
    assert len(verify_import_hashes(source, receipt)) == 6
    changed = source / (METHODS[0] + '_per_query.csv')
    changed.write_text('edited prediction', encoding='utf8')
    with pytest.raises(ValueError, match='Source hash mismatch'):
        verify_import_hashes(source, receipt)
