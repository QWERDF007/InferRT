"""Compare explicitly selected same-image locators on LabelMe rectangles."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import time

import cv2
import numpy as np

from evaluate_region_search import evaluate, match_targets


def dataset(root):
    seen = {}
    for path in sorted((root / 'annotations').glob('*.json')):
        doc = json.loads(path.read_text(encoding='utf-8-sig'))
        name = Path(doc['imagePath'].replace('\\', '/')).name
        data = (root / 'images' / name).read_bytes()
        key = hashlib.sha256(data).hexdigest()
        boxes = []
        for shape in doc['shapes']:
            if shape['shape_type'] != 'rectangle':
                raise ValueError(f'{path}: expected a rectangle')
            (x, y), (u, v) = shape['points']
            boxes.append((shape['label'], [min(x, u), min(y, v), max(x, u), max(y, v)]))
        if key in seen:
            if seen[key] != boxes:
                raise ValueError(f'{path}: conflicting annotations for duplicate image')
            continue
        seen[key] = boxes
        if not boxes:
            continue
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f'{name}: cannot decode')
        for index, (label, box) in enumerate(boxes):
            x, y, u, v = box
            if not (0 <= x < u <= image.shape[1] and 0 <= y < v <= image.shape[0]):
                raise ValueError(f'{path}: invalid box {box}')
            left, top = math.floor(x), math.floor(y)
            roi = left, top, math.ceil(u) - left, math.ceil(v) - top
            targets = [dict(source_path=name, bbox=b) for i, (other, b) in enumerate(boxes)
                       if other == label and i != index]
            query = dict(request_id=f'{key}/{index}', source_path=name, roi=roi, tags=[label],
                         exclude_roi=dict(source_path=name, bbox=box), targets=targets)
            yield image, query


def opencv_matches(image, sample, threshold, limit):
    h, w = sample.shape
    if not np.ptp(sample):
        raise ValueError('constant NCC template')
    scores = cv2.matchTemplate(image, sample, cv2.TM_CCOEFF_NORMED)
    y, x = np.where((scores >= threshold) & (scores == cv2.dilate(scores, None)))
    if not len(x):
        return []
    boxes = [[int(i), int(j), w, h] for i, j in zip(x, y)]
    indices = cv2.dnn.NMSBoxes(boxes, scores[y, x].tolist(), max(0., threshold - 1e-7), .5)
    return [([int(x[i]), int(y[i]), int(x[i]) + w, int(y[i]) + h], float(scores[y[i], x[i]]))
            for i in indices[:limit]]


def dino(cases, args):
    """Run the native CLI against a fresh gallery. Use raw ranks, including the sample."""
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        gallery = root / 'images'
        gallery.mkdir()
        names = sorted({q['source_path'] for _, q in cases})
        for name in names:
            shutil.copyfile(args.dataset / 'images' / name, gallery / name)
        weights = root / args.weights.name
        shutil.copyfile(args.weights, weights)
        options = ['--gallery', gallery, '--index', root / 'index', '--weights', weights, '--profile', args.profile]
        start = time.perf_counter()
        subprocess.run([args.dino_cli, 'build', *options], check=True)
        build_ms = (time.perf_counter() - start) * 1000
        requests = []
        for _, q in cases:
            name = q['source_path']
            image_id = names.index(name)
            requests.append(dict(request_id=q['request_id'], query_path=str(gallery / name),
                                 bbox=q['exclude_roi']['bbox'], top_k=args.top_k + 1,
                                 allowed_image_ids=[image_id], query_image_id=image_id, exclude='none'))
        queries = root / 'requests.json'
        queries.write_text(json.dumps(requests), encoding='utf-8')
        output = root / 'results.jsonl'
        subprocess.run([args.dino_cli, 'search-batch', *options, '--requests', queries, '--output', output],
                       check=True, stdout=subprocess.DEVNULL)
        responses = [json.loads(line) for line in output.read_text(encoding='utf-8').splitlines()]
        if [r['request_id'] for r in responses] != [q['request_id'] for q in requests]:
            raise ValueError('DINO response order or count mismatch')
        for row, query in zip(responses, requests):
            for stage in ('results', 'region_candidates', 'local_candidates', 'coarse_candidates',
                          'localized_candidates', 'verification_candidates'):
                for hit in row.get(stage, []):
                    if hit['image_id'] != query['query_image_id']:
                        raise ValueError('DINO returned a different source image')
                    hit['source_path'] = names[hit['image_id']]
        report = summarize(cases, responses, args.top_k)
        report.update(build_ms=build_ms, weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                      profile=json.loads(args.profile.read_text(encoding='utf-8')))
        return report


def region_counts(candidates, targets, k, min_score):
    """Measure losses in maximum one-to-one coverage, not the number of discarded boxes."""
    def count(rows):
        return len(match_targets(rows, targets, .5))

    unique = [p for p in candidates if p['rank']]
    accepted = [p for p in unique if p['score'] >= min_score]
    proposed, kept, qualified = count(candidates), count(unique), count(accepted)
    returned = count(accepted[:k])
    return dict(no_candidate=len(targets) - proposed, suppressed=proposed - kept,
                below_score=kept - qualified, beyond_k=qualified - returned, returned=returned)


def region_matcher(cases, args):
    """Measure the BGR SDK call with source exclusion active during localization."""
    import inferrt

    source = getattr(inferrt.RegionSource, args.region_source.upper()) if args.region_source else None
    limit = max(32, args.top_k)
    threshold = float(np.float32(args.min_score))

    def box(hit):
        a, b, w, h = hit.bbox
        return dict(source_path=current, bbox=[a, b, a + w, b + h], score=hit.score)

    with tempfile.TemporaryDirectory() as folder:
        weights = Path(folder) / args.weights.name
        shutil.copyfile(args.weights, weights)
        config = dict(model=args.model, feature='x_norm_patchtokens', max_batch=2)
        start = time.perf_counter()
        matcher = inferrt.RegionMatcher(inferrt.Encoder.load(weights, **config))
        build_ms = (time.perf_counter() - start) * 1000
        responses = []
        current = None
        for _, q in cases:
            if current != q['source_path']:
                current = q['source_path']
                data = (args.dataset / 'images' / current).read_bytes()
                image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f'{current}: cannot decode BGR image')
            x, y, w, h = q['roi']
            sample = image[y:y+h, x:x+w]
            start = time.perf_counter()
            ranking = matcher.rank(image, sample, exclude=q['roi'], candidate_limit=limit, source=source, copy=False)
            hits = ranking.select(top_k=args.top_k, min_score=threshold)
            elapsed = (time.perf_counter() - start) * 1000
            candidates = [dict(box(c.match), source=c.source.name, proposal_score=c.proposal_score, rank=c.rank)
                          for c in ranking.candidates]
            counts = region_counts(candidates, q['targets'], args.top_k, threshold)
            responses.append(dict(request_id=q['request_id'], status='completed', results=[box(h) for h in hits],
                                  candidates=candidates, region_counts=counts,
                                  timings=dict(wall_ms=elapsed)))
        report = summarize(cases, responses, args.top_k)
        report['region_counts'] = {key: sum(row['region_counts'][key] for row in responses)
                                   for key in responses[0]['region_counts']}
        report.update(build_ms=build_ms, weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                      candidate_limit=limit, region_source=args.region_source,
                      encoder=config, min_score=args.min_score, exclude_at_search=True, channels='BGR')
        return report


def run(method, cases, k, threshold):
    if method != 'opencv':
        import inferrt
        matcher = {'shape': inferrt.ShapeMatcher, 'ncc': inferrt.NccMatcher}[method]
    responses = []
    for image, q in cases:
        row = dict(request_id=q['request_id'], status='completed', results=[])
        x, y, w, h = q['roi']
        start = time.perf_counter_ns()
        try:
            sample = image[y:y+h, x:x+w]
            if method != 'opencv':
                model = matcher.learn(sample, angle_extent=0, copy=False)
            ready = time.perf_counter_ns()
            if method == 'opencv':
                hits = opencv_matches(image, sample, threshold, k + 1)
            else:
                hits = []
                for match in model.find(image, min_score=threshold, top_k=k + 1, copy=False):
                    left = match.center[0] - (w - 1) / 2
                    top = match.center[1] - (h - 1) / 2
                    hits.append(([left, top, left + w, top + h], match.score))
            row['timings'] = dict(wall_ms=(time.perf_counter_ns() - ready) / 1e6,
                                  learn_ms=(ready - start) / 1e6)
            row['results'] = [dict(source_path=q['source_path'], bbox=box, score=score) for box, score in hits]
        except (cv2.error, ValueError, RuntimeError) as error:
            row.update(status='failed', error=str(error))
        responses.append(row)
    return summarize(cases, responses, k)


def summarize(cases, responses, k):
    report = evaluate({'queries': [q for _, q in cases]}, responses, k=k)
    labels = [row['effective_recall_at_k'] for row in report['by_tag'].values()
              if row['effective_recall_at_k'] is not None]
    report['overall']['macro_recall'] = statistics.mean(labels) if labels else None
    report['responses'] = responses
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--methods', required=True)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--model', default='dinov3_vits16', help='Registered patch encoder for region-matcher')
    parser.add_argument('--region-source', choices=['ncc', 'shape', 'patch'],
                        help='Use only this proposal source with region-matcher (default: shape + patch)')
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--dino-cli', type=Path)
    parser.add_argument('--top-k', type=int, default=20)
    parser.add_argument('--min-score', type=float, default=.5)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    methods = args.methods.split(',')
    if set(methods) - {'opencv', 'shape', 'ncc', 'dino-region', 'region-matcher'} or not 0 < args.min_score <= 1 or args.top_k < 1:
        parser.error('choose shape,ncc,opencv,dino-region,region-matcher, positive K and a score in (0,1]')
    if 'region-matcher' in methods and not args.weights:
        parser.error('region-matcher requires --weights')
    if args.region_source and 'region-matcher' not in methods:
        parser.error('--region-source requires region-matcher')
    if 'dino-region' in methods and not (args.dino_cli and args.weights and args.profile):
        parser.error('dino-region requires --dino-cli, --profile and --weights')
    cases = list(dataset(args.dataset))
    if not cases:
        parser.error('no annotated rectangles')
    results = {}
    for method in methods:
        if method == 'dino-region':
            results[method] = dino(cases, args)
        elif method == 'region-matcher':
            results[method] = region_matcher(cases, args)
        else:
            results[method] = run(method, cases, args.top_k, args.min_score)
    report = dict(methods=results, queries=[q for _, q in cases], platform=platform.platform(),
                  cpu=platform.processor(), opencv=cv2.__version__, numpy=np.__version__,
                  template_min_score=args.min_score, k=args.top_k, template_angle_extent=0, template_channels='gray')
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'match.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
                                             encoding='utf-8')
    columns = ['queries', 'positive_pairs', 'recall_at_k', 'effective_recall_at_k', 'effective_hit_at_k',
               'wall_p50_ms', 'wall_p95_ms', 'wall_p99_ms', 'incomplete_or_missing']
    rows = [['method', 'label', *columns]]
    for method, result in results.items():
        for label, metrics in [('ALL', result['overall']), *result['by_tag'].items()]:
            rows.append([method, label, *(metrics[c] for c in columns)])
    with (args.output / 'match.csv').open('w', newline='', encoding='utf-8-sig') as out:
        csv.writer(out).writerows(rows)
    rows.insert(1, ['---'] * len(rows[0]))
    markdown = ['| ' + ' | '.join(str(x) if not isinstance(x, float) else f'{x:.4f}' for x in row) + ' |'
                for row in rows]
    (args.output / 'match.md').write_text('\n'.join(markdown) + '\n', encoding='utf-8')
    return int(any(result['overall']['incomplete_or_missing'] for result in results.values()))


if __name__ == '__main__':
    raise SystemExit(main())
