"""Evidence identity, repeated-fit uncertainty, and safe refresh/sealing."""
import json
from pathlib import Path
import statistics

import pytest

from scripts.hanguard import package_latest_experiment_results as p


def test_confusion_metrics_are_recomputed_with_fixed_five_classes():
    binary=p.binary_counts(dict(tp=2,tn=1,fp=1,fn=1))
    assert binary['accuracy']==.6
    assert binary['f1']==pytest.approx(2/3)
    assert binary['macro_f1']==pytest.approx((2/3+.5)/2)
    assert binary['recall']==pytest.approx(2/3)
    assert binary['fpr']==.5
    five=p.confusion_metrics([[1,0,0,0,0],[0,1,0,0,0],[0,1,0,0,0],
                              [0,0,0,0,0],[0,0,0,0,0]])
    assert five['accuracy']==pytest.approx(2/3)
    assert five['macro_f1']==pytest.approx((1+2/3)/5)


def test_single_native_has_no_fitted_seed_sd_and_partial_fits_rejected():
    native=p.summarize_replicates([dict(model='native',seed='',accuracy=.9)],
                                  ['accuracy'],['model'])[0]
    assert native['accuracy_sample_std']==''
    assert native['fit_seed_count']==0 and native['evaluation_count']==1
    fitted=[dict(model='local',seed=s,accuracy=a) for s,a in zip(p.SEEDS,[.8,.9,1.])]
    summary=p.summarize_replicates(fitted,['accuracy'],['model'])[0]
    assert summary['accuracy_sample_std']==pytest.approx(.1)
    assert summary['fit_seed_count']==3
    for bad in [fitted[:2],fitted+[fitted[0]],[dict(model='native',seed='',accuracy=.8)]*3]:
        with pytest.raises(ValueError,match='three fitted seeds'):
            p.summarize_replicates(bad,['accuracy'],['model'])


def main_rows():
    raw=[];aggregate=[]
    for method in p.MAIN_METHODS:
        for task in ('binary','category'):
            group=[]
            for seed,value in zip(p.SEEDS,[.7,.8,.9]):
                r=dict(method=method,task=task,n=8350 if task=='binary' else 2180,
                       seed=seed,threshold=.5 if task=='binary' else '')
                r.update({m:value if task=='binary' or m in ('accuracy','macro_f1') else '' for m in p.METRICS})
                raw.append(r);group.append(r)
            ag=dict(method=method,task=task)
            for m in p.METRICS:
                values=[r[m] for r in group]
                ag[m+'_mean']=statistics.mean(values) if values[0]!='' else ''
                ag[m+'_sample_std']=statistics.stdev(values) if values[0]!='' else ''
            aggregate.append(ag)
    return raw,aggregate


def test_main_comparison_checks_denominators_seed_coverage_and_saved_aggregates():
    raw,aggregate=main_rows();rows,summary=p.clean_tables(raw,aggregate,'test-sha')
    assert len(rows)==30 and len(summary)==10
    assert {r['backbone'] for r in rows}=={'Qwen3.5-4B'}
    assert {r['task'] for r in rows}=={'binary','fiveclass'}
    assert all(r['test_data_sha256']=='test-sha' for r in rows)
    aggregate[0]['accuracy_mean']=1.
    with pytest.raises(ValueError,match='Independent recomputation'):
        p.clean_tables(raw,aggregate,'test-sha')
    raw[0]['n']=8228
    with pytest.raises(ValueError,match='denominator'):
        p.clean_tables(raw,aggregate,'test-sha')


def six_rows(seed, values):
    rows=[]
    for kind,value in [('clean',.9),*zip(p.KINDS,values)]:
        row=dict(model='hanguard',arm='fusion_category',task='binary',
            policy='validation_threshold',seed=seed,backbone='Qwen3.5-4B',
            evaluation_mode='same_frozen_backbone_supervised_heads',n=1000,
            independent_base_count=1000,independent_group_count=1000,
            dataset_sha256='test-sha',source_bundle=p.MAIN,variant_kind=kind,cohort='all',
            accuracy=value,accuracy_delta_pp=100*(value-.9),accuracy_drop_pp=100*(.9-value),
            clean_accuracy=.9,macro_f1=value,clean_macro_f1=.9,
            macro_f1_delta_pp=100*(value-.9),harmful_recall=.8,clean_harmful_recall=.8,
            harmful_recall_delta_pp=0.,fpr=.2,clean_fpr=.2,fpr_delta_pp=0.,
            flipped_to_wrong=100*(.9-value),rescued=0.,clean_correct_retention=value/.9)
        rows.append(row)
    return rows


def test_six_condition_average_precedes_seed_sd_and_preserves_independent_n():
    rows=six_rows(42,[.8,.7,.8,.7,.8,.7])+six_rows(43,[.9,.8,.9,.8,.9,.8])+six_rows(44,[1.,.9,1.,.9,1.,.9])
    six=p.six_condition_averages(rows)
    assert [r['accuracy'] for r in six]==pytest.approx([.75,.85,.95])
    assert all(r['n']==r['independent_base_count']==1000 for r in six)
    assert all(r['variant_evaluations']==6000 for r in six)
    summary=p.summarize_replicates(six,['accuracy','accuracy_delta_pp'],p.STREAM_KEYS)[0]
    assert summary['accuracy_mean']==pytest.approx(.85)
    assert summary['accuracy_sample_std']==pytest.approx(.1)
    assert summary['accuracy_delta_pp_mean']==pytest.approx(-5)
    assert summary['accuracy_delta_pp_sample_std']==pytest.approx(10)
    with pytest.raises(ValueError,match='exactly six'):
        p.six_condition_averages(rows[:-1])


def test_model_origin_and_no_risk_class_one_as_binary_harmful():
    assert p.perturbation_provenance('siren')!=p.perturbation_provenance('siren_same_backbone')
    assert p._perturb_metrics(dict(accuracy=.8,per_class={'1':{'f1':.9,'precision':.9}}))['f1'] is None
    assert p._perturb_metrics(dict(accuracy=.8,tp=1,per_class={'1':{'f1':.9,'precision':.9}}))['f1']==.9
    with pytest.raises(ValueError,match='Unidentified'):
        p.perturbation_provenance('unknown')
    with pytest.raises(ValueError,match='33-stream'):
        p.perturbation_tables(dict(complete=True,streams=[{}]*27),[],[],[],'test-sha')


@pytest.fixture
def mock_evidence(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir();source=root/'source.csv';source.write_text('n,acc\n1000,.9\n')
    def evidence(_):
        metadata=dict(schema=p.SCHEMA,sources={'source.csv':dict(sha256=p.sha(source))},
                      source_family_count=8,validation={'checked_rows':1})
        return {'tables/result.csv':source.read_text()}, {},metadata
    monkeypatch.setattr(p,'load_evidence',evidence)
    return root,source


def test_refresh_requires_verified_previous_package_and_preserves_sealed_readme(mock_evidence):
    root,_=mock_evidence;output=root/'latest'
    assert p.build(output,root=root)['verified']
    with pytest.raises(ValueError,match='--refresh'):
        p.build(output,root=root)
    readme=output/'README.md';readme.write_text('Handwritten explanation.\n')
    with pytest.raises(ValueError,match='file set/hash'):
        p.build(output,refresh=True,root=root)
    p.seal_docs(output,root=root)
    p.build(output,refresh=True,root=root)
    assert readme.read_text()=='Handwritten explanation.\n'
    (output/'tables/result.csv').write_text('changed machine table')
    with pytest.raises(ValueError,match='file set/hash'):
        p.seal_docs(output,root=root)
    with pytest.raises(ValueError,match='file set/hash'):
        p.build(output,refresh=True,root=root)


def test_verification_binds_sources_and_explicit_document_without_binding_navigation(mock_evidence):
    root,source=mock_evidence;output=root/'latest';p.build(output,root=root)
    docs=root/'docs';docs.mkdir();report=docs/'latest.md';report.write_text('final report\n')
    p.seal_docs(output,['docs/latest.md'],root=root)
    assert p.verify_archive(output,root=root)['verified']
    report.write_text('revised report\n')
    with pytest.raises(ValueError,match='document changed'):
        p.verify_archive(output,root=root)
    p.seal_docs(output,['docs/latest.md'],root=root)
    (root/'README.md').write_text('Unbound navigation can be edited independently.\n')
    assert p.verify_archive(output,root=root)['verified']
    source.write_text('different original evidence')
    with pytest.raises(ValueError,match='Bound source changed'):
        p.verify_archive(output,root=root)


def test_extra_non_document_payload_and_invalid_sealing_are_rejected(mock_evidence):
    root,_=mock_evidence;output=root/'latest';p.build(output,root=root)
    extra=output/'unregistered.parquet';extra.write_bytes(b'large prediction')
    with pytest.raises(ValueError,match='file set/hash'):
        p.seal_docs(output,root=root)
    extra.unlink();outside=root/'README.md';outside.write_text('not an explicit report')
    with pytest.raises(ValueError,match=r'docs/\*'):
        p.seal_docs(output,['README.md'],root=root)


def test_bound_frozen_manifest_is_checked_before_importing_a_table(tmp_path):
    bundle=tmp_path/'experiment_results/frozen';bundle.mkdir(parents=True)
    table=bundle/'metrics.csv';table.write_text('acc\n.9\n')
    (bundle/'manifest.json').write_text(json.dumps({'files':{'metrics.csv':p.sha(table)}}))
    evidence=p.Evidence(tmp_path)
    assert evidence.bundle('frozen','metrics.csv','metric input')==table
    table.write_text('acc\n1.0\n')
    with pytest.raises(ValueError,match='Frozen source bundle manifest mismatch'):
        evidence.bundle('frozen','metrics.csv','metric input')


def test_relocated_checkout_verifies_archived_metadata_without_private_original(tmp_path,monkeypatch):
    root=tmp_path/'repo';root.mkdir();source=root/'private_metadata.json';source.write_text('{"raw_text":false}\n')
    def evidence(_):
        metadata=dict(schema=p.SCHEMA,sources={'private_metadata.json':dict(sha256=p.sha(source),
            archived_copy='metadata/original.json',original_optional_in_relocated_checkout=True)},
            source_family_count=8,validation={})
        return {'tables/result.csv':'accuracy\n.9\n'}, {'metadata/original.json':source}, metadata
    monkeypatch.setattr(p,'load_evidence',evidence)
    output=root/'latest';p.build(output,root=root)
    source.unlink()
    assert p.verify_archive(output,root=root)['verified']
    source.write_text('changed local original')
    with pytest.raises(ValueError,match='Bound source changed'):
        p.verify_archive(output,root=root)


def test_catalog_contains_only_current_families_without_superseded_packages():
    assert len(p.FAMILIES)==8
    assert len({r[0] for r in p.FAMILIES})==8
    dependencies={r[1] for r in p.FAMILIES}
    assert '20261105_safety_perturbation' not in dependencies
    assert '20261026_siren_length_analysis' not in dependencies
    assert not any('20261019' in name or name=='20261015' for name in dependencies)
