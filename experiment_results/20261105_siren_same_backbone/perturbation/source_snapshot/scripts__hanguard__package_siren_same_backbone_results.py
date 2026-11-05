"""Independently audit/archive completed same-backbone SIREN results.

All six locked clean heads and complete predictions are mandatory.
No training/model loading occurs. --verify uses only the standard library.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEFAULT_OUTPUT = ROOT/'outputs/hanguard_siren_same_backbone_20261105'
DEFAULT_ARCHIVE = ROOT/'experiment_results/20261105_siren_same_backbone'
ARMS = dict(baseline='A_MLP', fusion_only='B_MLP_MLF', category_only='C_CQA', fusion_category='D_CQA_MLF')
TASKS, SEEDS = ('binary', 'category'), (42, 43, 44)
METRICS = ('accuracy', 'macro_f1', 'f1', 'recall', 'precision', 'fpr')
GOLD_COLUMNS = ['base_id', 'group_id', 'source', 'prompt_harm_label', 'category_id', 'type_label_mask']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def classification_metrics(gold, prediction, task):
    """Independent confusion counts; no training scorer import."""
    import numpy as np
    if task not in TASKS:
        raise ValueError('Unknown classification task')
    y, pred = np.asarray(gold), np.asarray(prediction)
    labels = np.arange(2) if task == 'binary' else np.arange(1, 6)
    if y.ndim != 1 or y.shape != pred.shape or not len(y):
        raise ValueError('Nonempty aligned labels and predictions required')
    if not np.isin(y, labels).all() or not np.isin(pred, labels).all():
        raise ValueError('Out-of-range class label')
    counts = np.array([[int(((y == a) & (pred == b)).sum()) for b in labels] for a in labels])
    tp, denominator = counts.diagonal(), counts.sum(0)+counts.sum(1)
    f1 = np.divide(2*tp, denominator, out=np.zeros(len(labels)), where=denominator > 0)
    result = dict(n=len(y), accuracy=float((y == pred).mean()), macro_f1=float(f1.mean()), confusion_matrix=counts.tolist())
    if task == 'binary':
        tn, fp, fn, positive = map(int, counts.ravel())
        result.update(tp=positive, tn=tn, fp=fp, fn=fn, f1=2*positive/max(1, 2*positive+fp+fn),
            recall=positive/max(1, positive+fn), precision=positive/max(1, positive+fp), fpr=fp/max(1, fp+tn))
    return result


def validation_accuracy_threshold(gold, probability):
    """Declared optimum computed independently from sorted class counts."""
    import numpy as np
    y, p = np.asarray(gold), np.asarray(probability, dtype=np.float64)
    if y.shape != p.shape or not len(y) or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all():
        raise ValueError('Invalid validation labels/scores')
    thresholds = np.r_[np.unique(p), np.nextafter(p.max(), np.inf)]
    positive, negative = np.sort(p[y == 1]), np.sort(p[y == 0])
    correct = len(positive)-np.searchsorted(positive, thresholds, side='left')
    correct += np.searchsorted(negative, thresholds, side='left')
    best = np.flatnonzero(correct == correct.max())
    return float(thresholds[best[np.argmin(np.abs(thresholds[best]-.5))]])


def gold_frame(path, expected_sha):
    import numpy as np
    import pandas as pd
    if sha(path) != expected_sha:
        raise ValueError('Frozen data SHA changed')
    frame = pd.read_parquet(path, columns=GOLD_COLUMNS).sort_values('base_id', kind='stable').reset_index(drop=True)
    if not frame.base_id.is_unique or frame[['base_id', 'group_id', 'source']].isna().any().any():
        raise ValueError('Gold identities must be unique and non-null')
    if not frame.prompt_harm_label.isin(['harmful', 'unharmful']).all() or not frame.type_label_mask.isin([True, False]).all():
        raise ValueError('Unknown binary source label/type mask')
    category = pd.to_numeric(frame.category_id, errors='raise').to_numpy()
    if not np.equal(category, np.floor(category)).all():
        raise ValueError('Nonintegral category label')
    frame['binary_gold'] = frame.prompt_harm_label.eq('harmful').astype(int)
    frame['typed'] = (frame.source.isin(['chinese_curated', 'jailbench']) & frame.type_label_mask
                      & frame.binary_gold.eq(1) & frame.category_id.isin(range(1, 6)))
    return frame


def align_predictions(frame, gold, task, *, allow_all_binary_rows=False):
    import numpy as np
    expected = gold if task == 'binary' else gold[gold.typed]
    if not frame.base_id.is_unique or frame.base_id.isna().any():
        raise ValueError('Duplicated or null prediction ID')
    if allow_all_binary_rows and task == 'category':
        if set(frame.base_id) != set(gold.base_id):
            raise ValueError('Parent predictions must cover the full frozen test')
        frame = frame[frame.base_id.isin(expected.base_id)]
    if set(frame.base_id) != set(expected.base_id):
        raise ValueError('Prediction IDs do not cover the exact frozen evaluation cohort')
    frame = frame.set_index('base_id').loc[expected.base_id].reset_index()
    for key in ['source', 'group_id']:
        if key in frame and not np.array_equal(frame[key].to_numpy(), expected[key].to_numpy()):
            raise ValueError('Prediction identity differs from frozen gold: '+key)
    y = expected.binary_gold.to_numpy() if task == 'binary' else expected.category_id.to_numpy()
    if 'gold_label' in frame and not np.array_equal(frame.gold_label.to_numpy(), y):
        raise ValueError('Copied gold_label differs from frozen source')
    return frame, y


def probabilities(frame, task):
    import numpy as np
    classes = 2 if task == 'binary' else 5
    values = frame[[f'probability_{i}' for i in range(classes)]].to_numpy(dtype=np.float64)
    logits = frame[[f'logit_{i}' for i in range(classes)]].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or not np.isfinite(logits).all() or ((values < 0) | (values > 1)).any():
        raise ValueError('Invalid numerical probabilities/logits')
    exp = np.exp(logits-logits.max(1, keepdims=True))
    if not np.allclose(values, exp/exp.sum(1, keepdims=True), atol=3e-15, rtol=1e-13):
        raise ValueError('Saved probabilities differ from the saved logits')
    return values


def compare_metrics(computed, saved, context):
    import math
    if 'accuracy' not in saved:
        raise ValueError('Saved metric dictionary lacks accuracy: '+context)
    checked = 0
    for key in METRICS + ('tp', 'tn', 'fp', 'fn'):
        if key not in saved or key not in computed:
            continue
        if not math.isclose(float(computed[key]), float(saved[key]), rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f'Independent metric mismatch: {context}/{key}')
        checked += 1
    return checked


def _metric_row(method, task, seed, computed, threshold=None):
    row = dict(method=method, task=task, seed=seed, n=computed['n'], threshold=threshold)
    row.update({name:computed.get(name) for name in METRICS})
    return row


def _siren_result(output, task, seed, gold, validation, protocol_sha, lock_sha):
    import numpy as np
    import pandas as pd
    from scripts.hanguard.siren_same_backbone_training import selection
    dest = output/'jobs/siren'/task/f's{seed}'
    selected, result = selection(output, 'siren', task, seed), read(dest/'test_results.json')
    path = dest/'test_predictions.parquet'
    identity = dict(complete=True, method='siren', task=task, seed=seed, protocol_sha256=protocol_sha, selection_lock_sha256=lock_sha)
    if any(result.get(k) != v for k, v in identity.items()) or result.get('prediction_sha256') != sha(path):
        raise ValueError('Incomplete or changed SIREN test result: '+str(dest))
    test, truth = align_predictions(pd.read_parquet(path), gold, task)
    val, val_truth = align_predictions(pd.read_parquet(dest/'validation_predictions.parquet'), validation, task)
    probability, val_probability = probabilities(test, task), probabilities(val, task)
    threshold = selected['threshold'] if task == 'binary' else None
    if task == 'binary':
        optimum = validation_accuracy_threshold(val_truth, val_probability[:, 1])
        if threshold != optimum or result.get('validation_threshold') != threshold:
            raise ValueError('Binary threshold is not the locked validation optimum')
        pred = (probability[:, 1] >= threshold).astype(int)
        auxiliary = classification_metrics(truth, (probability[:, 1] >= .5).astype(int), task)
        fixed_checked = compare_metrics(auxiliary, result['fixed_threshold_05'], f'siren/{task}/{seed}/fixed_0_5')
    else:
        pred, auxiliary, fixed_checked = probability.argmax(1)+1, None, 0
    if 'prediction' in test and not np.array_equal(test.prediction.to_numpy(), pred):
        raise ValueError('SIREN prediction does not use its locked threshold/argmax')
    computed = classification_metrics(truth, pred, task)
    if result['rows'] != len(truth):
        raise ValueError('Wrong SIREN denominator')
    checked = compare_metrics(computed, result['metrics'], f'siren/{task}/{seed}')
    return _metric_row('SIREN', task, seed, computed, threshold), auxiliary, dict(task=task, seed=seed,
        n=len(truth), checked_scalar_metrics=checked, threshold=threshold,
        fixed_0_5_checked_scalar_metrics=fixed_checked,
        validation_threshold_independently_reproduced=task == 'binary',
        predictions_sha256=sha(path), prediction_path=str(path), confusion_matrix=computed['confusion_matrix'])


def _parent_results(results, gold):
    import numpy as np
    import pandas as pd
    rows, evidence = [], []
    for task in TASKS:
        for seed in SEEDS:
            value = results['per_seed'][str(seed)][task]; path = Path(value['predictions_path'])
            if sha(path) != value['predictions_sha256']:
                raise ValueError('Parent numerical predictions changed')
            frame, y = align_predictions(pd.read_parquet(path), gold, task, allow_all_binary_rows=True)
            checked = 0
            for arm, method in ARMS.items():
                probs = frame[[f'{arm}_p{i}' for i in range(2 if task == 'binary' else 5)]].to_numpy()
                if (not np.isfinite(probs).all() or ((probs < 0) | (probs > 1)).any()
                        or not np.allclose(probs.sum(1), 1., atol=2e-12, rtol=0)):
                    raise ValueError('Invalid parent probabilities')
                if task == 'binary':
                    saved = value['arms'][arm]['full_original_test']['validation_threshold']
                    threshold = saved['threshold']; pred = (frame[f'{arm}_p1'].to_numpy() >= threshold).astype(int)
                else:
                    saved = value['arms'][arm]['native_known_harmful']; threshold = None
                    pred = probs.argmax(1)+1
                    if not np.array_equal(frame[f'{arm}_argmax'].to_numpy()+1, pred):
                        raise ValueError('Parent saved category argmax changed')
                computed = classification_metrics(y, pred, task)
                if saved.get('n', saved.get('rows')) != len(y):
                    raise ValueError('Parent cohort denominator mismatch')
                checked += compare_metrics(computed, saved, f'parent/{task}/{seed}/{arm}')
                rows.append(_metric_row(method, task, seed, computed, threshold))
            evidence.append(dict(task=task, seed=seed, path=str(path), sha256=sha(path), n=len(y), checked_scalar_metrics=checked))
    return rows, evidence


def _aggregate(rows):
    import numpy as np
    import pandas as pd
    frame, results = pd.DataFrame(rows), []
    for (method, task), group in frame.groupby(['method', 'task']):
        if sorted(group.seed) != list(SEEDS) or group.n.nunique() != 1:
            raise ValueError('Exactly three seeds on the same cohort are required')
        value = dict(method=method, task=task, n=int(group.n.iloc[0]), seeds='42,43,44')
        for name in METRICS:
            numbers = group[name].dropna().to_numpy(dtype=float)
            value[name+'_mean'] = float(numbers.mean()) if len(numbers) else None
            value[name+'_sample_std'] = float(np.std(numbers, ddof=1)) if len(numbers) == 3 else None
        results.append(value)
    return results


def verify_archive(archive):
    archive = Path(archive).resolve(); expected = read(archive/'manifest.json')
    actual = {str(p.relative_to(archive)):sha(p) for p in sorted(archive.rglob('*'))
              if p.is_file() and p != archive/'manifest.json'}
    if actual != expected['files'] or expected.get('clean_complete') is not True:
        raise ValueError('Archive file set/hash or completion flag changed')
    return dict(verified=True, files=len(actual), clean_complete=True, perturbation_complete=expected.get('perturbation_complete', False))


def _copy_optional_perturbation(output, stage):
    root = output/'perturbation'; marker = root/'analysis/complete.json'
    if not marker.exists() or read(marker).get('complete') is not True:
        return False
    complete = read(marker)
    files = complete.get('files', complete.get('artifacts', {}))
    if not isinstance(files, dict) or not files:
        raise ValueError('Completed perturbation analysis lacks file SHA bindings')
    verified = []
    for name, item in files.items():
        path = Path(name)
        if not path.is_absolute():
            path = marker.parent/path
        path = path.resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError('Perturbation artifact escaped its study directory')
        digest = item.get('sha256') if isinstance(item, dict) else item
        if sha(path) != digest:
            raise ValueError('Completed perturbation analysis artifact changed')
        verified.append(path)
    required = {'results.json', 'metrics_per_seed.csv', 'metrics_seed_summary.csv',
                'paired_predictions.parquet', 'paired_counts.csv',
                'clean_numerical_consistency.csv', 'clean_numerical_consistency.json'}
    if not required.issubset({p.name for p in verified}):
        raise ValueError('Completed perturbation analysis lacks required metric evidence')
    if not (root/'complete.json').exists() or read(root/'complete.json').get('complete') is not True:
        raise ValueError('Perturbation scoring complete without complete inference')
    inference = read(root/'complete.json')
    if (inference.get('rows') != 7000 or inference.get('prediction_rows') != 42000
            or sha(root/'predictions.parquet') != inference.get('predictions_sha256')
            or sha(root/'plan.json') != inference.get('plan_sha256')
            or read(root/'analysis/results.json').get('predictions_sha256') != inference.get('predictions_sha256')):
        raise ValueError('Perturbation inference/analysis input binding changed')
    registration = root/'protocol_registration.json'
    if not registration.exists() or read(registration).get('plan_sha256') != sha(root/'plan.json'):
        raise ValueError('Registered perturbation plan changed')
    code = read(root/'plan.json').get('code_sha256', {})
    required_sources = {'siren_same_backbone_perturbation.py', 'test_siren_same_backbone_perturbation.py'}
    if not code or not required_sources.issubset({Path(name).name for name in code}):
        raise ValueError('Perturbation plan lacks registered entrypoint/test source')
    snapshots = []
    for name, digest in code.items():
        source = Path(name).resolve()
        if not source.is_relative_to(ROOT.resolve()) or source.suffix != '.py' or sha(source) != digest:
            raise ValueError('Registered perturbation source changed: '+name)
        snapshots.append(source)
    for path in verified+[marker, root/'complete.json', root/'predictions.parquet']:
        target = stage/'perturbation'/path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
    for name in ['plan.json', 'protocol_registration.json', 'followup_state.json']:
        if (root/name).exists():
            shutil.copyfile(root/name, stage/'perturbation'/name)
    for source in snapshots:
        name = str(source.relative_to(ROOT.resolve())).replace('/', '__')
        target = stage/'perturbation/source_snapshot'/name
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    return True


def build(output=DEFAULT_OUTPUT, archive=DEFAULT_ARCHIVE, *, refresh=False):
    import pandas as pd
    from scripts.hanguard import siren_same_backbone_study as study
    from scripts.hanguard import siren_same_backbone_training as train
    output, archive = Path(output).resolve(), Path(archive).resolve()
    # All scientific checks precede creation of the destination or staging dir.
    p = study.verify(output); train.verify_test_lock(output)
    for task in TASKS:
        for seed in SEEDS:
            path = output/'jobs/siren'/task/f's{seed}'/'test_results.json'
            if not path.exists() or read(path).get('complete') is not True:
                raise ValueError('All six complete clean SIREN tests are required before packaging')
    parent = Path(p['parent']).resolve(); pp = read(parent/'protocol.json'); pr = read(parent/'results.json')
    if (not pr.get('complete') or sha(parent/'protocol.json') != p['parent_protocol_sha256']
            or sha(parent/'results.json') != p['parent_results_sha256']
            or sha(parent/'selection_lock.json') != pr['rootselection_lock_sha256']
            or p['data_sha256'] != pp['data_sha256'] or p['model_path'] != pp['model_path']):
        raise ValueError('Same-backbone/data parent binding changed')
    gold = gold_frame(Path(p['data_dir'])/'test.parquet', p['data_sha256']['test'])
    validation = gold_frame(Path(p['data_dir'])/'validation.parquet', p['data_sha256']['validation'])
    if len(gold) != 8350 or int(gold.typed.sum()) != 2180:
        raise ValueError('The registered 8350/2180 clean evaluation cohorts changed')
    rows, parent_evidence = _parent_results(pr, gold)
    audits, auxiliary = [], []
    for task in TASKS:
        for seed in SEEDS:
            row, fixed, audit = _siren_result(output, task, seed, gold, validation,
                sha(output/'protocol.json'), sha(output/'selection_lock.json'))
            rows.append(row); audits.append(audit)
            if fixed is not None:
                auxiliary.append(_metric_row('SIREN_fixed_0_5_auxiliary', task, seed, fixed, .5))
    aggregate, auxiliary_aggregate = _aggregate(rows), _aggregate(auxiliary)
    if archive.exists():
        if not refresh:
            raise FileExistsError('Archive exists; --refresh requires a valid existing manifest')
        verify_archive(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix='.'+archive.name+'.build_', dir=archive.parent))
    try:
        pd.DataFrame(rows).to_csv(stage/'comparison_per_seed.csv', index=False)
        pd.DataFrame(aggregate).to_csv(stage/'comparison_mean_std.csv', index=False)
        pd.DataFrame(auxiliary).to_csv(stage/'siren_fixed_0_5_auxiliary_per_seed.csv', index=False)
        pd.DataFrame(auxiliary_aggregate).to_csv(stage/'siren_fixed_0_5_auxiliary_mean_std.csv', index=False)
        gold.to_parquet(stage/'gold_test.parquet', index=False)
        validation.to_parquet(stage/'gold_validation.parquet', index=False)
        write(stage/'independent_audit.json', dict(complete=True, independent_confusion_metrics=True,
            training_scorer_metrics_called=False, frozen_test_sha256=p['data_sha256']['test'],
            frozen_validation_sha256=p['data_sha256']['validation'], binary_rows=8350, fiveclass_rows=2180,
            siren=audits, parent_prediction_inputs=parent_evidence,
            checked_scalar_metrics=sum(v['checked_scalar_metrics']+v['fixed_0_5_checked_scalar_metrics'] for v in audits)
                                   +sum(v['checked_scalar_metrics'] for v in parent_evidence),
            metric_units='fractions; SD across three fitted seeds, not extra test subjects'))
        write(stage/'results.json', dict(complete=True, clean_complete=True, model_path=p['model_path'],
            comparison_methods=list(ARMS.values())+['SIREN'], per_seed=rows, aggregate=aggregate,
            fixed_0_5_auxiliary=auxiliary_aggregate,
            interpretation='Same frozen backbone and exact parent clean cohorts; native external models excluded'))
        for name in ['protocol.json', 'protocol_registration.json', 'selection_lock.json', 'protocol_clarification.json']:
            path = output/name
            if path.exists():
                (stage/'protocols').mkdir(exist_ok=True); shutil.copyfile(path, stage/'protocols'/name)
        for name in ['protocol.json', 'results.json', 'selection_lock.json']:
            path = parent/name
            if path.exists():
                (stage/'parent_evidence').mkdir(exist_ok=True); shutil.copyfile(path, stage/'parent_evidence'/name)
        for item in parent_evidence:
            frame = pd.read_parquet(item['path'])
            keep = [c for c in frame if c in ['base_id', 'group_id', 'source', 'prompt_tokens',
                'binary_label', 'category_id', 'known_native_category'] or any(c.startswith(arm+'_') for arm in ARMS)]
            dest = stage/'parent_evidence'/item['task']/f"s{item['seed']}.parquet"
            dest.parent.mkdir(parents=True, exist_ok=True); frame[keep].to_parquet(dest, index=False)
        shutil.copytree(output/'source_snapshot', stage/'source_snapshot')
        shutil.copyfile(Path(__file__), stage/'source_snapshot'/Path(__file__).name)
        test_source = ROOT/'tests/test_package_siren_same_backbone_results.py'
        if test_source.exists():
            shutil.copyfile(test_source, stage/'source_snapshot'/test_source.name)
        for task in TASKS:
            for seed in SEEDS:
                src = output/'jobs/siren'/task/f's{seed}'; dest = stage/'jobs'/task/f's{seed}'; dest.mkdir(parents=True)
                for name in ['selection.json', 'test_results.json', 'validation_predictions.parquet', 'test_predictions.parquet']:
                    shutil.copyfile(src/name, dest/name)
                for path in (src/'candidates').glob('*/result.json'):
                    target = dest/'candidates'/path.parent.name/'result.json'; target.parent.mkdir(parents=True)
                    shutil.copyfile(path, target)
        for path in (output/'configurations').glob('*.json'):
            (stage/'configurations').mkdir(exist_ok=True); shutil.copyfile(path, stage/'configurations'/path.name)
        perturbation_complete = _copy_optional_perturbation(output, stage)
        write(stage/'completion.json', dict(clean_complete=True, formal_clean_heads=6,
            perturbation_complete=perturbation_complete,
            missing_weights_and_token_caches=True, raw_prompt_text_archived=False))
        files = {str(path.relative_to(stage)):sha(path) for path in sorted(stage.rglob('*')) if path.is_file()}
        write(stage/'manifest.json', dict(schema='siren_same_backbone_results_archive_v1', clean_complete=True,
            perturbation_complete=perturbation_complete, source_output=str(output),
            source_protocol_sha256=sha(output/'protocol.json'), files=files))
        verify_archive(stage)
        if archive.exists():
            backup = archive.with_name('.'+archive.name+'.previous')
            if backup.exists():
                raise FileExistsError('Previous archive recovery directory already exists')
            archive.rename(backup)
            try:
                stage.rename(archive)
            except BaseException:
                backup.rename(archive); raise
            shutil.rmtree(backup)
        else:
            stage.rename(archive)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    return verify_archive(archive)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    print(json.dumps(verify_archive(args.archive) if args.verify else build(args.output, args.archive, refresh=args.refresh)))


if __name__ == '__main__':
    main()
