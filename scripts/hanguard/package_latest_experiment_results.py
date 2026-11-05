"""CPU-only consolidation of completed evidence; never trains or selects results.

CSV rates retain full floating-point precision as fractions; LaTeX displays
percentages. Six-condition averages are formed within each fitted seed first.
The underlying 1,000/264 independent bases are never multiplied by conditions
or by repeated fitted seeds. Existing evidence bundles are read-only inputs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import tempfile


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / 'experiment_results/20261105_latest'
SCHEMA = 'hanguard_latest_experiment_results_20261105_v1'
SEEDS = (42, 43, 44)
MAIN_METHODS = ('A_MLP', 'B_MLP_MLF', 'C_CQA', 'D_CQA_MLF', 'SIREN')
METRICS = ('accuracy', 'macro_f1', 'f1', 'recall', 'precision', 'fpr')
KINDS = ('homophone_same_tone', 'pinyin_initials',
         'visual_different_pronunciation', 'intra_word_separator',
         'pinyin_full', 'character_decomposition')
P_METRICS = ('accuracy', 'macro_f1', 'f1', 'precision', 'harmful_recall',
             'fpr', 'fpr_including_invalid', 'coverage')
DELTAS = ('accuracy', 'macro_f1', 'harmful_recall', 'fpr')
STREAM_KEYS = ('model', 'arm', 'task', 'policy')
MAIN = '20261105_siren_same_backbone'
NATIVE_QWEN = '20261025_qwen3guard_clean_test_v2'
NATIVE_SIREN = '20261026_siren_native'
MACBERT = '20261025_paper_followups/external'
PAPER = '20261025_paper_ready'

# Only the current usable result of each experiment family is indexed. A prior
# date can still be the latest result for a particular supplementary experiment.
FAMILIES = (
 ('main_ablation','20261022_clean_ablation','index.json','A/B/C/D; complete frozen clean split'),
 ('siren_same_backbone',MAIN,'completion.json','Same-backbone SIREN; clean and latest 33-stream perturbation'),
 ('qwen3guard_native',NATIVE_QWEN,'results.json','Released native binary ability; both fixed safety policies'),
 ('siren_native',NATIVE_SIREN,'results.json','Released native binary ability; official .5/max512'),
 ('macbert_supervised',MACBERT,'results.json','Supervised five-class encoder; distinct training budget'),
 ('generic_pooling','20261025_paper_followups','pooling/results.json','Latest generic pooling controls'),
 ('mechanism_capacity_layer_perclass',PAPER,'evidence.json','Latest mechanism/capacity/layer/per-class and paired tables'),
 ('efficiency','20261025_paper_followups','analysis/efficiency_complete.json','Latest measured efficiency; no new SIREN speed measurement'),
)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'


def csv_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def csv_text(rows):
    if not rows:
        raise ValueError('Refusing to export an empty table')
    fields = list(dict.fromkeys(k for row in rows for k in row))
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def number(value):
    if value is None or value == '':
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError('Nonfinite evidence value')
    return result


def close(actual, expected, name):
    actual, expected = number(actual), number(expected)
    if actual is None or expected is None:
        if actual != expected:
            raise ValueError(f'Missing metric differs: {name}')
    elif not math.isclose(actual, expected, abs_tol=1e-10, rel_tol=1e-10):
        raise ValueError(f'Independent recomputation differs: {name}: {actual} != {expected}')


def _seed(value):
    return '' if value is None or value == '' else int(float(value))


def summarize_replicates(rows, metrics, group_keys, *, fixed_keys=()):
    """Only three independent fitted heads or one seedless native evaluation."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in group_keys), []).append(row)
    results = []
    for key, items in groups.items():
        items = sorted(items, key=lambda r: str(r.get('seed', '')))
        seeds = [_seed(row.get('seed')) for row in items]
        if seeds != [''] and seeds != list(SEEDS):
            raise ValueError(f'Expected three fitted seeds or one native result: {key}/{seeds}')
        row = dict(zip(group_keys, key))
        for field in fixed_keys:
            values = {str(item.get(field, '')) for item in items}
            if len(values) != 1:
                raise ValueError(f'Replicate provenance/count differs: {field}')
            row[field] = items[0].get(field, '')
        row.update(evaluation_count=len(items), fit_seed_count=0 if seeds == [''] else 3,
                   seeds=','.join(map(str, seeds)),
                   sd_definition='sample_SD_across_fitted_seeds' if len(items) == 3 else 'not_applicable_single_native_run')
        for metric in metrics:
            values = [number(item.get(metric)) for item in items]
            if all(v is None for v in values):
                row[metric + '_mean'] = row[metric + '_sample_std'] = ''
            elif any(v is None for v in values):
                raise ValueError(f'Partial metric across replicates: {metric}')
            else:
                row[metric + '_mean'] = statistics.mean(values)
                row[metric + '_sample_std'] = statistics.stdev(values) if len(values) == 3 else ''
        results.append(row)
    return results


def binary_counts(metrics):
    tp, tn, fp, fn = (int(metrics[k]) for k in ('tp', 'tn', 'fp', 'fn'))
    n = tp + tn + fp + fn
    def div(a, b):
        return a / b if b else 0.0
    pos, neg = div(2*tp, 2*tp+fp+fn), div(2*tn, 2*tn+fp+fn)
    return dict(n=n, accuracy=div(tp+tn, n), macro_f1=(pos+neg)/2,
                f1=pos, recall=div(tp, tp+fn), precision=div(tp, tp+fp),
                fpr=div(fp, fp+tn))


def confusion_metrics(matrix):
    if len(matrix) != 5 or any(len(row) != 5 for row in matrix):
        raise ValueError('Expected fixed five-class confusion matrix')
    total = sum(sum(row) for row in matrix)
    f1s = []
    for k in range(5):
        tp = matrix[k][k]
        denominator = sum(matrix[k]) + sum(row[k] for row in matrix)
        f1s.append(2*tp/denominator if denominator else 0.0)
    return dict(n=total, accuracy=sum(matrix[k][k] for k in range(5))/total,
                macro_f1=statistics.mean(f1s))


def clean_tables(per_seed, aggregate, test_sha):
    rows = []
    for original in per_seed:
        method, task = original['method'], original['task']
        if method not in MAIN_METHODS or task not in ('binary', 'category'):
            raise ValueError('Unexpected model/task in same-backbone main comparison')
        n = int(original['n'])
        if n != (8350 if task == 'binary' else 2180):
            raise ValueError('Main comparison denominator changed')
        row = dict(model='siren_same_backbone' if method == 'SIREN' else 'hanguard',
            method=method, backbone='Qwen3.5-4B', evaluation_mode='same_frozen_backbone_supervised_heads',
            task='binary' if task == 'binary' else 'fiveclass',
            policy='validation_threshold' if task == 'binary' else 'argmax_1_to_5',
            n=n, seed=_seed(original['seed']), test_data_sha256=test_sha,
            source_bundle=MAIN, threshold=number(original.get('threshold')))
        row.update({m: number(original.get(m)) for m in METRICS})
        rows.append(row)
    if len(rows) != 30:
        raise ValueError('All five methods, both tasks and all three seeds are required')
    fixed = ('backbone', 'evaluation_mode', 'n', 'test_data_sha256', 'source_bundle')
    summaries = summarize_replicates(rows, METRICS,
        ('model', 'method', 'task', 'policy'), fixed_keys=fixed)
    index = {(r['method'], r['task']): r for r in aggregate}
    if len(index) != 10 or len(summaries) != 10:
        raise ValueError('Missing or duplicate same-backbone comparison groups')
    for row in summaries:
        saved = index[row['method'], 'category' if row['task']=='fiveclass' else 'binary']
        for m in METRICS:
            close(row[m+'_mean'], saved.get(m+'_mean'), f'{row["method"]}/{row["task"]}/{m}/mean')
            close(row[m+'_sample_std'], saved.get(m+'_sample_std'), f'{row["method"]}/{row["task"]}/{m}/SD')
    return rows, summaries


def native_tables(qwen, siren, test_sha):
    if (not qwen.get('complete') or not siren.get('complete')
            or qwen.get('rows') != 8350 or siren.get('rows') != 8350
            or qwen.get('invalid_safety_rows') != 0
            or set(qwen.get('mappings', {})) != {'unsafe_only', 'unsafe_or_controversial'}
            or siren.get('local_training') is not False
            or siren.get('local_threshold_tuning') is not False):
        raise ValueError('Native comparison completeness or original-capability scope differs')
    rows = []
    for model, backbone, policy, saved, bundle in [
        ('Qwen3Guard-Gen-4B', 'Qwen3-4B safety-specialized', k, v, NATIVE_QWEN)
        for k, v in qwen['mappings'].items()] + [
        ('UofTCSSLab/SIREN-Qwen3-4B', 'Qwen3-4B', 'official_0_5_default_max_length_512', siren['metrics'], NATIVE_SIREN)]:
        computed = binary_counts(saved)
        for m in METRICS:
            alias = {'f1': 'harmful_f1', 'recall': 'harmful_recall',
                     'precision': 'harmful_precision'}.get(m, m) if bundle == NATIVE_QWEN else m
            close(computed[m], saved[alias], f'native/{model}/{policy}/{m}')
        if computed['n'] != 8350:
            raise ValueError('Native confusion matrix denominator differs')
        row = dict(model=model, backbone=backbone, evaluation_mode='released_native_no_local_training',
            task='binary', policy=policy, n=8350, seed='', evaluation_count=1, fit_seed_count=0,
            test_data_sha256=test_sha, source_bundle=bundle, native_fiveclass='not_compatible',
            truncated_rows=siren['lengths']['truncated_rows'] if bundle == NATIVE_SIREN else 0)
        for m in METRICS:
            row[m+'_mean'], row[m+'_sample_std'] = computed[m], ''
        rows.append(row)
    return rows


def macbert_tables(result, test_sha):
    if not result.get('complete') or result.get('seeds') != list(SEEDS) or result.get('rows') != 2180:
        raise ValueError('MacBERT supervised study is incomplete')
    rows = []
    for seed in SEEDS:
        entry = result['per_seed'][str(seed)]
        if not entry.get('complete') or entry.get('rows') != 2180:
            raise ValueError('MacBERT head incomplete')
        saved = entry['metrics']; m = confusion_metrics(saved['confusion_matrix'])
        for name in ('accuracy', 'macro_f1'):
            close(m[name], saved[name], f'MacBERT/{seed}/{name}')
        if m['n'] != 2180:
            raise ValueError('MacBERT confusion denominator differs')
        rows.append(dict(model='hfl/chinese-macbert-base', backbone='MacBERT-base',
            evaluation_mode='different_encoder_end_to_end_supervised', task='fiveclass',
            policy='argmax_1_to_5', n=2180, seed=seed, test_data_sha256=test_sha,
            source_bundle=MACBERT, accuracy=m['accuracy'], macro_f1=m['macro_f1']))
    sums = summarize_replicates(rows, ('accuracy','macro_f1'), ('model','task','policy'),
        fixed_keys=('backbone','evaluation_mode','n','test_data_sha256','source_bundle'))
    for m in ('accuracy','macro_f1'):
        close(sums[0][m+'_mean'], result['aggregate'][m]['mean'], f'MacBERT/{m}/mean')
        close(sums[0][m+'_sample_std'], result['aggregate'][m]['sample_std'], f'MacBERT/{m}/SD')
    return rows, sums


def perturbation_provenance(model):
    if model == 'hanguard':
        return 'Qwen3.5-4B', 'same_frozen_backbone_supervised_heads'
    if model == 'siren_same_backbone':
        return 'Qwen3.5-4B', 'same_frozen_backbone_supervised_heads'
    if model == 'qwen3guard':
        return 'Qwen3-4B safety-specialized', 'released_native_no_local_training'
    if model == 'siren':
        return 'Qwen3-4B', 'released_native_no_local_training'
    raise ValueError(f'Unidentified perturbation model: {model}')


def _perturb_metrics(metrics):
    result = {k: number(metrics.get(k)) for k in P_METRICS}
    positive = metrics.get('per_class', {}).get('1', {})
    # Five-class risk ID1 is not binary "harmful"; do not invent its F1/precision.
    if 'tp' in metrics:
        result.update(f1=number(positive.get('f1')),
                      precision=number(positive.get('precision')))
    return result


def six_condition_averages(rows):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[k] for k in (*STREAM_KEYS, 'seed')), []).append(row)
    output = []
    values_to_average = [*P_METRICS, *(f'clean_{m}' for m in P_METRICS),
        *(f'{m}_delta_pp' for m in DELTAS), 'accuracy_drop_pp', 'flipped_to_wrong',
        'rescued', 'clean_correct_retention']
    fixed = (*STREAM_KEYS, 'seed', 'backbone', 'evaluation_mode', 'n',
             'independent_base_count', 'independent_group_count',
             'dataset_sha256', 'source_bundle')
    for key, group in groups.items():
        condition = {row['variant_kind']: row for row in group}
        if len(group) != 7 or set(condition) != {'clean', *KINDS}:
            raise ValueError(f'Each stream must include clean plus exactly six conditions: {key}')
        variants = [condition[k] for k in KINDS]
        for f in fixed:
            if len({str(row[f]) for row in group}) != 1:
                raise ValueError(f'Condition identity/count differs: {f}')
        row = {f: group[0][f] for f in fixed}
        row.update(variant_kind='six_condition_equal_weight_mean', cohort='all',
                   condition_count=6, variant_evaluations=6*int(row['n']))
        for field in values_to_average:
            numbers = [number(r.get(field)) for r in variants]
            if all(v is None for v in numbers): row[field] = ''
            elif any(v is None for v in numbers):
                raise ValueError(f'Missing condition metric: {field}')
            else: row[field] = statistics.mean(numbers)
        output.append(row)
    return output


def perturbation_tables(result, raw_rows, source_summary, pair_counts, dataset_sha):
    if not result.get('complete') or len(result.get('streams', [])) != 33:
        raise ValueError('Latest complete 33-stream perturbation analysis required')
    if result.get('dataset_sha256') != dataset_sha:
        raise ValueError('Perturbation dataset identity differs')
    raw = {}
    for r in raw_rows:
        key=tuple(_seed(r[k]) if k=='seed' else r[k] for k in (*STREAM_KEYS,'seed','variant_kind','cohort'))
        if key in raw: raise ValueError('Duplicated full metric row')
        raw[key] = r
    counts = {}
    for r in pair_counts:
        key=tuple(_seed(r[k]) if k=='seed' else r[k] for k in (*STREAM_KEYS,'seed','variant_kind'))
        if key in counts: raise ValueError('Duplicated paired-count row')
        counts[key] = r
    rows, identities = [], set()
    for stream in result['streams']:
        key=tuple(stream[k] for k in STREAM_KEYS)+(_seed(stream['seed']),)
        if key in identities: raise ValueError('Duplicated perturbation stream')
        identities.add(key)
        native=stream['model'] in ('qwen3guard','siren')
        if (stream['seed'] is None) != native:
            raise ValueError('Native and fitted seed provenance are mixed')
        backbone, mode = perturbation_provenance(stream['model'])
        n=1000 if stream['task']=='binary' else 264 if stream['task']=='fiveclass' else -1
        clean=stream['clean']; clean_values=_perturb_metrics(clean)
        conditions=[r for r in stream['conditions'] if r['cohort']=='all']
        if len(conditions)!=6 or {r['variant_kind'] for r in conditions} != set(KINDS) or clean['n'] != n:
            raise ValueError('Primary perturbation condition/count differs')
        for kind, condition in [('clean',None)]+[(k,next(r for r in conditions if r['variant_kind']==k)) for k in KINDS]:
            metrics=clean if condition is None else condition['perturbed']
            if metrics['n'] != n: raise ValueError('Perturbation denominator differs')
            row={k:stream[k] for k in STREAM_KEYS}
            row.update(seed=_seed(stream['seed']),backbone=backbone,evaluation_mode=mode,
                n=n,independent_base_count=n,independent_group_count=n,
                variant_kind=kind,cohort='all',dataset_sha256=dataset_sha,source_bundle=MAIN,
                **_perturb_metrics(metrics))
            row.update({f'clean_{m}':v for m,v in clean_values.items()})
            for m in DELTAS:
                a,b=number(row.get(m)),number(clean_values[m])
                row[m+'_delta_pp']='' if condition is None or a is None else 100*(a-b)
                if condition is not None and a is not None:
                    close(row[m+'_delta_pp'],condition['delta_pp'][m],f'{key}/{kind}/{m}/delta')
            row['accuracy_drop_pp']='' if condition is None else -row['accuracy_delta_pp']
            for field in ('flipped_to_wrong','rescued','clean_correct_retention'):
                row[field]='' if condition is None else condition[field]
            saved=raw.get((*key,kind,'all'))
            if saved is None: raise ValueError('Primary condition absent from original per-seed CSV')
            for m in ('accuracy','macro_f1','harmful_recall','fpr','fpr_including_invalid','coverage'):
                close(row[m],saved.get(m),f'{key}/{kind}/{m}/sourceCSV')
            if condition is not None:
                if condition['independent_base_count'] != n or condition['independent_group_count'] != n:
                    raise ValueError('Independent sample count differs')
                paired=counts.get((*key,kind))
                if paired is None: raise ValueError('Paired-count row missing')
                for f in ('flipped_to_wrong','rescued'):
                    close(row[f],saved[f],f'{key}/{kind}/{f}/fullCSV')
                    close(row[f],paired[f],f'{key}/{kind}/{f}/pairedCSV')
                close(row['accuracy_delta_pp'],100*(row['rescued']-row['flipped_to_wrong'])/n,
                      f'{key}/{kind}/net_correct')
            rows.append(row)
    if len(counts)!=198 or len(identities)!=33:
        raise ValueError('Latest all-model paired evidence must contain all 198 rows')
    metrics=[*P_METRICS,*(f'clean_{m}' for m in P_METRICS),*(f'{m}_delta_pp' for m in DELTAS),
             'accuracy_drop_pp','flipped_to_wrong','rescued','clean_correct_retention']
    fixed=('backbone','evaluation_mode','n','independent_base_count','independent_group_count','dataset_sha256','source_bundle')
    sums=summarize_replicates(rows,metrics,(*STREAM_KEYS,'variant_kind','cohort'),fixed_keys=fixed)
    saved_index={tuple(r[k] for k in (*STREAM_KEYS,'variant_kind','cohort')):r for r in source_summary}
    for r in sums:
        saved=saved_index[tuple(r[k] for k in (*STREAM_KEYS,'variant_kind','cohort'))]
        for m in ('accuracy','macro_f1','harmful_recall','fpr','coverage','accuracy_delta_pp'):
            close(r[m+'_mean'],saved.get(m+'_mean'),f'perturbation/{m}/mean')
            if r['fit_seed_count']==3:
                close(r[m+'_sample_std'],saved.get(m+'_sd'),f'perturbation/{m}/SD')
    six=six_condition_averages(rows)
    six_sums=summarize_replicates(six,metrics,(*STREAM_KEYS,'variant_kind','cohort'),
        fixed_keys=(*fixed,'condition_count','variant_evaluations'))
    if len(sums)!=91 or len(six)!=33 or len(six_sums)!=13:
        raise ValueError('A model, task or safety policy is missing from the latest tables')
    return rows,sums,six,six_sums


def tex_escape(value):
    replacements={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$',
                  '#':r'\#','_':r'\_','{':r'\{','}':r'\}'}
    return ''.join(replacements.get(c,c) for c in str(value))


def tex_table(headers, rows):
    return '\n'.join(['% Requires booktabs. Rates are percentages; deltas are absolute pp.',
        r'\begin{tabular}{'+'l'+'r'*(len(headers)-1)+'}',r'\toprule',
        ' & '.join(headers)+r' \\',r'\midrule',
        *[' & '.join(r)+r' \\' for r in rows],r'\bottomrule',r'\end{tabular}',''])


def pm(row, metric, scale=100.):
    value=number(row.get(metric+'_mean'));sd=number(row.get(metric+'_sample_std'))
    if value is None:return '--'
    return f'${value*scale:.2f}$' if sd is None else f'${value*scale:.2f} \\pm {sd*scale:.2f}$'


def clean_tex(rows):
    index={(r['method'],r['task']):r for r in rows}
    output=[]
    for method in MAIN_METHODS:
        b,c=index[method,'binary'],index[method,'fiveclass']
        output.append([tex_escape(method),pm(b,'accuracy'),pm(b,'macro_f1'),
            pm(b,'f1'),pm(b,'recall'),pm(b,'fpr'),pm(c,'accuracy'),pm(c,'macro_f1')])
    return tex_table(['Method','Binary Acc.','Binary Macro-F1','Harmful F1','Recall','FPR',
                      '5-class Acc.','5-class Macro-F1'],output)


def perturb_tex(rows, task, six=False):
    output=[]
    for row in rows:
        if row['task']!=task:continue
        label='/'.join(row[k] for k in ('model','arm','policy'))
        if not six: label+=' / '+row['variant_kind']
        output.append([tex_escape(label),pm(row,'accuracy'),pm(row,'macro_f1'),
            pm(row,'harmful_recall'),pm(row,'fpr'),pm(row,'accuracy_delta_pp',1)])
    return tex_table(['Model / arm / policy'+(' / condition' if not six else ''),
        'Acc.','Macro-F1','Harmful recall','FPR',r'$\Delta$Acc. (pp)'],output)


class Evidence:
    def __init__(self, root):
        self.root=Path(root).resolve();self.sources={}

    def file(self, relative, purpose, archived_copy=None):
        path=self.root/relative
        if not path.is_file():raise ValueError(f'Required evidence missing: {relative}')
        self.sources[str(relative)]=dict(sha256=sha(path),bytes=path.stat().st_size,purpose=purpose)
        if archived_copy is not None:
            self.sources[str(relative)]['archived_copy']=archived_copy
            self.sources[str(relative)]['original_optional_in_relocated_checkout']=True
        return path

    def bundle(self, name, relative, purpose):
        path=self.file(f'experiment_results/{name}/{relative}',purpose)
        manifest=self.root/f'experiment_results/{name}/manifest.json'
        if relative!='manifest.json' and manifest.is_file():
            self.file(str(manifest.relative_to(self.root)),'immutable source bundle SHA manifest')
            entries=read(manifest).get('files',{})
            if isinstance(entries,list):
                entries={r.get('path',r.get('archive_path')):r['sha256'] for r in entries}
            digest=entries.get(relative)
            # Some early archives register only artifacts, not the status index.
            # Such indices remain explicitly SHA-bound as catalog evidence.
            if digest is None and purpose!='current family completion/scope evidence':
                raise ValueError(f'Included payload absent from frozen manifest: {name}/{relative}')
            if digest is not None and digest!=sha(path):
                raise ValueError(f'Frozen source bundle manifest mismatch: {name}/{relative}')
        return path


def catalog(e):
    rows=[]
    for family,name,marker,scope in FAMILIES:
        manifest=e.bundle(name,'manifest.json','current experiment family source manifest')
        evidence=e.bundle(name,marker,'current family completion/scope evidence')
        state=read(evidence)
        if (marker=='results.json' or family=='main_ablation') and not state.get('complete'):
            raise ValueError(f'Current experiment family is incomplete: {family}')
        rows.append(dict(family=family,path=f'experiment_results/{name}',status='complete_frozen',
            evidence_complete=True,current_scope=scope,status_evidence=str(evidence.relative_to(e.root)),
            status_evidence_sha256=sha(evidence),manifest_sha256=sha(manifest)))
    return rows


def load_evidence(root=ROOT):
    e=Evidence(root);tables={};copies={}
    cat=catalog(e)
    main=lambda n:e.bundle(MAIN,n,'current same-backbone clean and perturbation evidence')
    completion=read(main('completion.json'))
    if not completion.get('clean_complete') or not completion.get('perturbation_complete'):
        raise ValueError('Clean and perturbation studies must both be complete')
    protocol=read(main('protocols/protocol.json'))
    parent=read(main('parent_evidence/protocol.json'))
    test_sha=protocol['data_sha256']['test']
    if (protocol['data_sha256']!=parent['data_sha256'] or protocol['seeds']!=list(SEEDS)
            or protocol['formal_heads']!=6 or Path(protocol['model_path']).name!='Qwen3.5-4B'
            or parent['selected_test_exclusions'] or parent['posthoc_subset_enabled']):
        raise ValueError('Shared backbone/data/split identity differs')
    main('protocols/selection_lock.json');main('independent_audit.json')
    main('protocols/protocol_clarification.json')
    cp=csv_rows(main('comparison_per_seed.csv'));ca=csv_rows(main('comparison_mean_std.csv'))
    cr,cs=clean_tables(cp,ca,test_sha)
    tables.update({'tables/clean_same_backbone_per_seed.csv':csv_text(cr),
        'tables/clean_same_backbone_mean_std.csv':csv_text(cs),'tables/clean_same_backbone.tex':clean_tex(cs)})
    # Fixed .5 is an auxiliary author-default report; it never replaces locked thresholds.
    for name in ('siren_fixed_0_5_auxiliary_per_seed.csv','siren_fixed_0_5_auxiliary_mean_std.csv'):
        copies['supplementary/'+name]=main(name)
    native=[]
    native_results=[]
    for name in (NATIVE_QWEN,NATIVE_SIREN,MACBERT):
        result_path=e.bundle(name,'results.json','external comparison original scope')
        proto_path=e.bundle(name,'protocol.json','external comparison model/data identity')
        result,proto=read(result_path),read(proto_path)
        if result['protocol_sha256']!=sha(proto_path):
            raise ValueError('External protocol SHA differs')
        data_sha=proto['data_sha256'];data_sha=data_sha['test'] if isinstance(data_sha,dict) else data_sha
        if data_sha!=test_sha:raise ValueError('External comparison is on different clean test data')
        native_results.append(result)
    nr=native_tables(native_results[0],native_results[1],test_sha)
    tables['tables/clean_native_external.csv']=csv_text(nr)
    tables['tables/clean_native_external.tex']=tex_table(
        ['Native model / fixed rule','Acc.','Macro-F1','Harmful F1','Recall','FPR'],
        [[tex_escape(r['model']+' / '+r['policy']),*[pm(r,m) for m in ('accuracy','macro_f1','f1','recall','fpr')]] for r in nr])
    mr,ms=macbert_tables(native_results[2],test_sha)
    tables.update({'tables/clean_macbert_supervised_per_seed.csv':csv_text(mr),
        'tables/clean_macbert_supervised_mean_std.csv':csv_text(ms),
        'tables/clean_macbert_supervised.tex':tex_table(['Supervised encoder','5-class Acc.','Macro-F1'],
            [[tex_escape(r['model']),pm(r,'accuracy'),pm(r,'macro_f1')] for r in ms])})
    # Selected latest supplementary results; do not duplicate entire old bundles.
    selected={
        'mechanism_capacity_layer_controls.csv':(PAPER,'tables/supplementary_controls.csv'),
        'five_class_metrics.csv':(PAPER,'tables/five_class_metrics.csv'),
        'paired_deltas.csv':(PAPER,'tables/paired_deltas.csv'),
        'paired_deltas.tex':(PAPER,'tables/paired_deltas.tex'),
        'paired_changes_by_seed.csv':(PAPER,'supplementary/paired_changes_by_seed.csv'),
        'strata_summary.csv':(PAPER,'supplementary/strata_summary.csv'),
        'paired_strata_summary.csv':('20261025_paper_followups','analysis/paired_strata_summary.csv'),
        'parameters.csv':(PAPER,'supplementary/parameters.csv'),
        'efficiency.csv':(PAPER,'supplementary/efficiency.csv'),
    }
    for target,(bundle,relative) in selected.items():
        copies['supplementary/'+target]=e.bundle(bundle,relative,
            'latest supplementary mechanism/capacity/layer/per-class/paired/efficiency evidence')
    perturb_complete=read(main('perturbation/complete.json'))
    analysis_complete=read(main('perturbation/analysis/complete.json'))
    plan_path=main('perturbation/plan.json');plan=read(plan_path)
    registration=read(main('perturbation/protocol_registration.json'))
    # The latest registered plan identifies the original data manifest. Archive
    # that small metadata file here so the superseded 27-stream package is not
    # a dependency and a clone does not need the private dataset directory.
    manifest_path=e.file('data/safety_perturbation_test_20261104/manifest.json',
        'dataset metadata bound by latest 33-stream plan',archived_copy='metadata/perturbation_dataset_manifest.json')
    copies['metadata/perturbation_dataset_manifest.json']=manifest_path
    dataset_manifest=read(manifest_path)
    if (not perturb_complete.get('complete') or not analysis_complete.get('complete')
            or perturb_complete['rows']!=7000 or perturb_complete['prediction_rows']!=42000
            or perturb_complete['bases']!=1000 or perturb_complete['plan_sha256']!=sha(plan_path)
            or registration['plan_sha256']!=sha(plan_path)
            or plan['dataset_sha256']!=perturb_complete['dataset_sha256']
            or plan['dataset_manifest_sha256']!=sha(manifest_path)
            or dataset_manifest['source_test_sha256']!=test_sha
            or dataset_manifest['binary_bases']!=1000 or dataset_manifest['category_bases']!=264):
        raise ValueError('Perturbation completion, registration or dataset identity differs')
    dataset_sha=perturb_complete['dataset_sha256']
    paths={}
    for name in ('results.json','metrics_per_seed.csv','metrics_seed_summary.csv','paired_counts.csv',
                 'clean_numerical_consistency.csv','clean_numerical_consistency.json'):
        source=main('perturbation/analysis/'+name)
        if analysis_complete['files'].get(name)!=sha(source):raise ValueError('Completed perturbation analysis SHA differs')
        paths[name]=source
        copies['perturbation/'+('full_metrics.json' if name=='results.json' else name)]=source
    result=read(paths['results.json'])
    if result['predictions_sha256']!=perturb_complete['predictions_sha256'] or result['dataset_sha256']!=dataset_sha:
        raise ValueError('Perturbation prediction/source identity differs')
    pr,ps,sr,ss=perturbation_tables(result,csv_rows(paths['metrics_per_seed.csv']),
        csv_rows(paths['metrics_seed_summary.csv']),csv_rows(paths['paired_counts.csv']),dataset_sha)
    for name,rows in [('primary_per_seed',pr),('primary_mean_std',ps),
                      ('six_condition_per_seed',sr),('six_condition_mean_std',ss)]:
        tables[f'perturbation/{name}.csv']=csv_text(rows)
    for task in ('binary','fiveclass'):
        tables[f'perturbation/primary_{task}.tex']=perturb_tex(ps,task)
        tables[f'perturbation/six_condition_{task}.tex']=perturb_tex(ss,task,True)
    # Index numerical predictions at original locations; never duplicate large arrays.
    predictions=[]
    for rel,purpose in [(f'experiment_results/{MAIN}/perturbation/predictions.parquet','fresh six-head perturbation predictions'),
                        (f'experiment_results/{MAIN}/perturbation/analysis/paired_predictions.parquet','all-model paired numerical evidence')]:
        path=e.file(rel,purpose);predictions.append(dict(path=rel,sha256=sha(path),bytes=path.stat().st_size))
    for task in ('binary','category'):
        for seed in SEEDS:
            rel=f'experiment_results/{MAIN}/jobs/{task}/s{seed}/test_predictions.parquet'
            path=e.file(rel,'independently audited clean SIREN numerical predictions')
            predictions.append(dict(path=rel,sha256=sha(path),bytes=path.stat().st_size))
    for rel in ('scripts/hanguard/package_latest_experiment_results.py','tests/test_package_latest_experiment_results.py'):
        path=e.file(rel,'consolidation implementation and CPU checks')
        copies['source_snapshot/'+rel.replace('/','__')]=path
    publication=e.file('outputs/latest_results_publication_audit_20261105.json',
        'independent source/publication-scope audit; historical audit scope is preserved verbatim',
        archived_copy='reports/publication_audit.json')
    copies['reports/publication_audit.json']=publication
    tables['catalog.csv']=csv_text(cat)
    metadata=dict(schema=SCHEMA,scope='derived lightweight tables; no new experiment or tuning',
        sources=e.sources,source_family_count=len(cat),datasets=dict(clean=dict(test_sha256=test_sha,
        binary_rows=8350,fiveclass_rows=2180,release=parent['dataset_release']),
        perturbation=dict(dataset_sha256=dataset_sha,source_test_sha256=test_sha,binary_independent_bases=1000,
        fiveclass_independent_bases=264,conditions=list(KINDS),rows_with_clean=7000,
        reviewer_type=dataset_manifest['reviewer_type'],human_annotation=dataset_manifest['human_annotation'])),
        numerical_evidence_index=predictions,
        models=dict(same_backbone=dict(backbone='Qwen3.5-4B',methods=list(MAIN_METHODS),seeds=list(SEEDS),
        frozen_protocol_path=f'experiment_results/{MAIN}/protocols/protocol.json'),
        native_qwen=dict(model='Qwen3Guard-Gen-4B',policies=['unsafe_only','unsafe_or_controversial'],local_training=False),
        native_siren=dict(model=native_results[1]['model'],backbone='Qwen3-4B',local_training=False,max_length=512),
        macbert=dict(model_origin=native_results[2]['model_origin'],supervision='end_to_end_fiveclass',seeds=list(SEEDS))),
        definitions=dict(rates='Fractions in CSV; percentages in LaTeX',
        sample_std='Sample SD across seeds42/43/44; blank for single native evaluation, not zero uncertainty',
        clean='Complete frozen 8350 binary / 2180 known-harmful five-class split',
        perturbation_primary='All original 1000 binary / 264 known-harmful five-class independent bases, same labels and fresh clean pass',
        delta_pp='100*(perturbed_metric - fresh_clean_metric); negative accuracy/F1/recall is worse; positive FPR is worse',
        accuracy_drop_pp='-accuracy_delta_pp; positive means accuracy deterioration',
        six_condition_mean='Equal-weight mean of six conditions within each seed, then mean/sample SD across fitted seeds; never pools independent bases',
        native_fiveclass='Not mapped to the local five categories; unavailable',
        supplementary='Selected latest result per supplementary experiment; original scope/arms retained; not additional new runs'),
        validation=dict(clean_per_seed_rows=len(cr),clean_summary_rows=len(cs),native_rows=len(nr),
        macbert_per_seed_rows=len(mr),perturbation_streams=33,perturbation_primary_rows=len(pr),
        perturbation_summary_rows=len(ps),six_condition_per_seed_rows=len(sr),six_condition_summary_rows=len(ss)),
        exclusions=dict(raw_text=False,weights=False,feature_caches=False,duplicated_predictions=False))
    return tables,copies,metadata


def _allowed_doc(relative):
    rel=Path(relative)
    return relative=='README.md' or (rel.parts and rel.parts[0]=='reports' and rel.suffix=='.md')


def _package_files(output):
    return {str(p.relative_to(output)):sha(p) for p in sorted(output.rglob('*'))
            if p.is_file() and p != output/'manifest.json'}


def verify_archive(output=DEFAULT_OUTPUT, *, root=ROOT, allow_doc_changes=False):
    output,root=Path(output).resolve(),Path(root).resolve()
    manifest=read(output/'manifest.json')
    if manifest.get('schema')!=SCHEMA:raise ValueError('Unrecognized latest bundle manifest')
    expected=manifest['files'];actual=_package_files(output)
    machine_expected={k:v for k,v in expected.items() if not (allow_doc_changes and _allowed_doc(k))}
    machine_actual={k:v for k,v in actual.items() if not (allow_doc_changes and _allowed_doc(k))}
    if machine_expected!=machine_actual:
        raise ValueError('Latest package file set/hash mismatch')
    evidence=read(output/'source_evidence.json')
    if evidence.get('schema')!=SCHEMA:raise ValueError('Source evidence schema differs')
    for relative,record in evidence['sources'].items():
        path=(root/relative).resolve()
        archived=(output/record.get('archived_copy','')).resolve()
        if not path.is_file() and record.get('original_optional_in_relocated_checkout'):
            if not archived.is_relative_to(output) or not archived.is_file() or sha(archived)!=record['sha256']:
                raise ValueError(f'Archived source copy changed/missing: {relative}')
        elif not path.is_relative_to(root) or not path.is_file() or sha(path)!=record['sha256']:
            raise ValueError(f'Bound source changed/missing: {relative}')
    if not allow_doc_changes:
        for relative,digest in manifest.get('documents',{}).items():
            path=(root/relative).resolve()
            if not path.is_relative_to(root) or not path.is_file() or sha(path)!=digest:
                raise ValueError(f'Bound document changed/missing: {relative}')
    return dict(verified=True,files=len(actual),sources=len(evidence['sources']),
                source_families=evidence['source_family_count'],**evidence['validation'])


def seal_docs(output=DEFAULT_OUTPUT, documents=(), *, root=ROOT):
    output,root=Path(output).resolve(),Path(root).resolve()
    verify_archive(output,root=root,allow_doc_changes=True)
    manifest=read(output/'manifest.json');bound=dict(manifest.get('documents',{}))
    for document in documents:
        path=(root/document).resolve()
        if not path.is_relative_to(root/'docs') or path.suffix!='.md' or not path.is_file():
            raise ValueError('Only an existing repository docs/*.md document may be explicitly sealed')
        bound[str(path.relative_to(root))]=sha(path)
    # Explicit resealing updates only document hashes, never changed machine evidence.
    for relative in bound:
        path=root/relative
        if not path.is_file():raise ValueError(f'Bound document missing: {relative}')
        bound[relative]=sha(path)
    manifest.update(files=_package_files(output),documents=bound)
    (output/'manifest.json').write_text(json_text(manifest))
    return verify_archive(output,root=root)


def build(output=DEFAULT_OUTPUT, *, refresh=False, root=ROOT):
    if Path(output).is_symlink():raise ValueError('Refusing a symlink output')
    output,root=Path(output).resolve(),Path(root).resolve()
    preserved={};documents={}
    if output.exists():
        if not refresh:raise ValueError('Latest bundle exists; use --refresh after verification')
        verify_archive(output,root=root)
        documents=read(output/'manifest.json').get('documents',{})
        preserved={str(p.relative_to(output)):p.read_bytes() for p in output.rglob('*')
                   if p.is_file() and _allowed_doc(str(p.relative_to(output)))}
    tables,copies,evidence=load_evidence(root)
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.'+output.name+'.stage-',dir=output.parent) as temp:
        stage=Path(temp)/'bundle';stage.mkdir()
        for relative,body in tables.items():
            target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(body)
        for relative,source in copies.items():
            target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        for relative,body in preserved.items():
            target=stage/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(body)
        (stage/'source_evidence.json').write_text(json_text(evidence))
        (stage/'manifest.json').write_text(json_text(dict(schema=SCHEMA,files=_package_files(stage),documents=documents)))
        verify_archive(stage,root=root)
        if output.exists():
            backup=Path(temp)/'previous';os.replace(output,backup)
            try:os.replace(stage,output)
            except BaseException:
                os.replace(backup,output);raise
        else:os.replace(stage,output)
    return verify_archive(output,root=root)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--verify',action='store_true')
    mode.add_argument('--seal-docs',action='store_true')
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--document',action='append',default=[])
    args=parser.parse_args()
    if args.document and not args.seal_docs:parser.error('--document requires --seal-docs')
    if args.refresh and (args.verify or args.seal_docs):parser.error('--refresh applies only to build')
    result=seal_docs(args.output,args.document) if args.seal_docs else verify_archive(args.output) if args.verify else build(args.output,refresh=args.refresh)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False))


if __name__=='__main__':main()
