import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def test_region_counts_attribute_each_lost_match_once(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / 'tools'))
    from benchmark_match import region_counts

    targets = [dict(source_path='parts.png', bbox=[x, 0, x+10, 10]) for x in range(0, 100, 20)]
    candidates = [dict(targets[i], rank=rank, score=score)
                  for i, rank, score in [(0, 1, .9), (1, 0, .8), (2, 2, .5), (3, 3, .4)]]
    assert region_counts(candidates, targets, k=1, min_score=.5) == {
        'no_candidate': 1, 'suppressed': 1, 'below_score': 1, 'beyond_k': 1, 'returned': 1
    }


def test_repeat_targets_and_unlabeled_images(tmp_path):
    images = tmp_path / 'images'
    labels = tmp_path / 'annotations'
    images.mkdir()
    labels.mkdir()
    frame = np.zeros((72, 150), np.uint8)
    for x in (5, 85):
        cv2.circle(frame, (x + 23, 32), 11, 222, -1)
    for name in ('part', 'duplicate', 'empty'):
        cv2.imwrite(str(images / f'{name}.png'), frame if name != 'empty' else 255 - frame)
        shapes = [{'label': 'a', 'shape_type': 'rectangle', 'points': [[x, 8], [x + 48, 56]]}
                  for x in (5, 85)] if name != 'empty' else []
        (labels / f'{name}.json').write_text(json.dumps({'imagePath': f'{name}.png', 'shapes': shapes}))

    tool = Path(__file__).resolve().parents[2] / 'tools' / 'benchmark_match.py'
    subprocess.run([sys.executable, str(tool), '--dataset', str(tmp_path), '--methods', 'opencv',
                    '--output', str(tmp_path), '--top-k', '1'], check=True)
    report = json.loads((tmp_path / 'match.json').read_text(encoding='utf8'))
    result = report['methods']['opencv']
    assert result['overall']['positive_pairs'] == 2
    assert result['overall']['effective_recall_at_k'] == 1
    assert result['overall']['micro_precision_at_returned_k'] is None
    assert (tmp_path / 'match.csv').is_file()
    assert (tmp_path / 'match.md').is_file()
