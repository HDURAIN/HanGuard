"""CPU scientific and process-boundary checks for the released SIREN baseline."""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

from scripts.hanguard import siren_native_eval as native


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    output = tmp_path / 'native'
    output.mkdir()
    (output / 'chunks').mkdir()
    (output / 'workers').mkdir()
    original_verify = native.verify
    raw = pd.DataFrame(dict(
        base_id=['e', 'a', 'd', 'c', 'b'], group_id=['g4','g0','g3','g2','g1'],
        source=['alpha','alpha','beta','beta','beta'],
        prompt=['CHAT:short', 'a'*513, 'b'*512, 'CHAT:'+'c'*600, ''],
        prompt_harm_label=['unharmful','harmful','unharmful','harmful','unharmful']))
    data_path = tmp_path / 'test.parquet'
    raw.to_parquet(data_path, index=False)
    head_path = tmp_path / 'head';head_path.mkdir()
    native.write(head_path/'siren_config.json',dict(
        base_model=dict(model_id='Qwen/Qwen3-4B',revision=native.BASE_REVISION,
                        num_layers=36,hidden_size=2560),
        siren_module=dict(pooling_type='mlp_mean',selected_layers=list(range(36))),
        mlp=dict(input_dim=9051),inference=dict(max_length=512,default_threshold=.5)))
    p = dict(schema=native.SCHEMA, output=str(output), data_path=str(data_path),
        data_sha256=native.sha(data_path), rows=len(raw), sources={}, head_files={},
        head_repo='UofTCSSLab/SIREN-Qwen3-4B', head_revision=native.HEAD_REVISION,
        head_path=str(head_path),
        backbone_repo='Qwen/Qwen3-4B', backbone_revision=native.BASE_REVISION,
        backbone_path=str(tmp_path/'backbone'), cache_dir=str(tmp_path/'cache'),
        backbone_weights={}, batch_size=2, batches_per_chunk=2,
        max_length=512, threshold=.5, local_training=False,
        local_threshold_tuning=False, local_feature_selection=False,
        dtype='bfloat16 backbone; original float32 MLP',
        native_api='SirenGuard.from_pretrained(local_head).score_batch(raw_prompts)',
        category_result='N/A: native model only predicts binary harmfulness')
    native.write(output/'protocol.json',p)
    native.write(output/'protocol_registration.json',dict(protocol_sha256=native.sha(output/'protocol.json')))
    monkeypatch.setattr(native,'verify',lambda path:p)
    calls=[]

    def clean(text):
        calls.append(text)
        return text.removeprefix('CHAT:').strip()

    class Tokenizer:
        padding_side='right'
        truncation_side='right'
        def __call__(self,texts,**kwargs):
            assert kwargs == dict(truncation=False,padding=False)
            return dict(input_ids=[list(range(len(t))) for t in texts])
    import transformers
    monkeypatch.setattr(transformers.AutoTokenizer,'from_pretrained',lambda *a,**k:Tokenizer())
    monkeypatch.setitem(sys.modules,'siren_guard.siren_guard',SimpleNamespace(_to_raw_text=clean))
    return SimpleNamespace(output=output,p=p,raw=raw,calls=calls,original_verify=original_verify)


def prepared(fixture):
    native.prepare_inputs(fixture.output)
    return native.read(fixture.output/'plan.json')


def predictions(fixture,claim):
    source=pd.read_parquet(fixture.output/'inputs.parquet').set_index('row_index')
    values=[.499,.5,1.,0.,.8]
    return pd.DataFrame([dict(row_index=i,base_id=source.loc[i,'base_id'],
        score=values[i%5],is_harmful=values[i%5]>=.5,threshold=.5) for i in claim['rows']])


def test_prepare_uses_native_cleaning_for_512_boundary_and_fixed_exhaustive_batches(fixture):
    first=native.prepare_inputs(fixture.output)
    frame=pd.read_parquet(fixture.output/'inputs.parquet')
    assert frame.base_id.tolist()==sorted(fixture.raw.base_id)
    assert fixture.calls==fixture.raw.sort_values('base_id').prompt.loc[lambda x:x.ne('')].tolist()
    byid=frame.set_index('base_id')
    assert byid.loc['a','native_tokens']==513 and bool(byid.loc['a','was_truncated'])
    assert byid.loc['d','native_tokens']==512 and not bool(byid.loc['d','was_truncated'])
    assert byid.loc['c','raw_tokens']==605 and byid.loc['c','native_tokens']==600
    assert byid.loc['b','native_tokens']==1
    assert first['truncated_rows']==2 and first['truncation_rate']==.4
    plan=native.read(fixture.output/'plan.json')
    rows=[i for chunk in plan['chunks'] for group in chunk['batches'] for i in group]
    assert sorted(rows)==list(range(5)) and len(set(rows))==5
    expected=frame.assign(length=frame.native_tokens.clip(upper=512)).sort_values(['length','base_id']).row_index.tolist()
    assert rows==expected
    assert all(0<len(g)<=2 for chunk in plan['chunks'] for g in chunk['batches'])
    before=(fixture.output/'plan.json').read_bytes()
    assert native.prepare_inputs(fixture.output)==first
    assert (fixture.output/'plan.json').read_bytes()==before


def test_prepared_plan_rewrite_is_rejected(fixture):
    prepared(fixture)
    plan=native.read(fixture.output/'plan.json');plan['chunks'][0]['batches'].reverse()
    native.write(fixture.output/'plan.json',plan)
    with pytest.raises(ValueError):native.prepare_inputs(fixture.output)


@pytest.mark.parametrize('key,value',[
    ('rows',8349),('local_training',True),('local_threshold_tuning',True),
    ('local_feature_selection',True),('threshold',.6),('max_length',4096),
    ('head_revision','another_head'),('backbone_revision','another_base'),
    ('head_repo','other/guard'),('backbone_repo','Qwen/Qwen3.5-4B')])
def test_registered_scope_cannot_silently_become_a_different_baseline(fixture,key,value):
    p=copy.deepcopy(fixture.p);p['rows']=8350
    native.write(fixture.output/'protocol.json',p)
    native.write(fixture.output/'protocol_registration.json',dict(protocol_sha256=native.sha(fixture.output/'protocol.json')))
    assert fixture.original_verify(fixture.output)==p
    p[key]=value
    native.write(fixture.output/'protocol.json',p)
    native.write(fixture.output/'protocol_registration.json',dict(protocol_sha256=native.sha(fixture.output/'protocol.json')))
    with pytest.raises(ValueError):fixture.original_verify(fixture.output)


def test_chunk_claim_commit_is_exhaustive_and_keeps_default_boundary(fixture):
    plan=prepared(fixture);count=0
    for _ in plan['chunks']:
        claim=native.claim_chunk(fixture.output,'worker_a')
        frame=predictions(fixture,claim)
        receipt=native.commit_chunk(fixture.output,claim,frame,'worker_a')
        assert receipt['complete'] is True
        count+=len(frame)
    assert count==5 and native.claim_chunk(fixture.output,'worker_a') is None
    state=native.progress(fixture.output)
    assert state['complete'] and state['completed_rows']==5


@pytest.mark.parametrize('mutation',[
    'nan','infinity','negative','above_one','threshold','inverted_decision','duplicate','wrong_base_id'])
def test_invalid_scores_labels_and_row_coverage_cannot_be_committed(fixture,mutation):
    prepared(fixture);claim=native.claim_chunk(fixture.output,'worker_a')
    frame=predictions(fixture,claim)
    if mutation in ('nan','infinity','negative','above_one'):
        frame.loc[0,'score']={'nan':np.nan,'infinity':np.inf,'negative':-.1,'above_one':1.1}[mutation]
    elif mutation=='threshold':frame.loc[0,'threshold']=.7
    elif mutation=='inverted_decision':frame.loc[0,'is_harmful']=not frame.loc[0,'is_harmful']
    elif mutation=='duplicate':frame.loc[1,'row_index']=frame.loc[0,'row_index']
    else:frame.loc[0,'base_id']='some_other_sample'
    with pytest.raises(ValueError):native.commit_chunk(fixture.output,claim,frame,'worker_a')
    assert not (fixture.output/'chunks'/'0000'/'receipt.json').exists()


def test_empty_claim_and_empty_prediction_are_not_vacuously_valid(fixture):
    prepared(fixture);claim=native.claim_chunk(fixture.output,'worker_a')
    claim.update(rows=[],batches=[])
    native.write(fixture.output/'chunks'/'0000'/'claim.json',claim)
    empty=pd.DataFrame(columns=['row_index','base_id','score','is_harmful','threshold'])
    with pytest.raises(ValueError):native.commit_chunk(fixture.output,claim,empty,'worker_a')


def test_foreign_claim_is_never_overwritten_or_signalled(fixture,monkeypatch):
    plan=prepared(fixture);dest=fixture.output/'chunks'/'0000';dest.mkdir()
    foreign=dict(plan['chunks'][0],attempt=1,worker_id='outside',
        protocol_sha256='different-protocol',directory=str(fixture.output.parent/'outside'),identity=dict(pid=123))
    native.write(dest/'claim.json',foreign)
    before=(dest/'claim.json').read_bytes()
    monkeypatch.setattr(native,'identity_alive',lambda value:False)
    monkeypatch.setattr(os,'kill',lambda *a,**k:pytest.fail('Native claims must never signal a process'))
    with pytest.raises(ValueError):native.claim_chunk(fixture.output,'worker_a')
    assert (dest/'claim.json').read_bytes()==before
    assert not (dest/'attempt_002').exists()


def test_reused_pid_of_our_dead_claim_can_resume_as_new_attempt_without_signals(fixture,monkeypatch):
    prepared(fixture);old=native.claim_chunk(fixture.output,'worker_old')
    monkeypatch.setattr(native,'identity_alive',lambda value:False)
    monkeypatch.setattr(os,'kill',lambda *a,**k:pytest.fail('PID reuse is not authority to signal'))
    new=native.claim_chunk(fixture.output,'worker_new')
    assert new['chunk_id']==old['chunk_id'] and new['attempt']==old['attempt']+1
    assert Path(old['directory']).exists() and new['directory']!=old['directory']


def test_commit_refuses_a_directory_outside_its_own_attempt(fixture):
    prepared(fixture);claim=native.claim_chunk(fixture.output,'worker_a')
    claim['directory']=str(fixture.output.parent/'external')
    native.write(fixture.output/'chunks'/'0000'/'claim.json',claim)
    with pytest.raises(ValueError):native.commit_chunk(fixture.output,claim,predictions(fixture,claim),'worker_a')
    assert not (fixture.output.parent/'external'/'predictions.parquet').exists()


def test_noncomplete_or_escaped_receipt_is_not_counted_as_finished(fixture):
    plan=prepared(fixture);claim=native.claim_chunk(fixture.output,'worker_a')
    receipt=native.commit_chunk(fixture.output,claim,predictions(fixture,claim),'worker_a')
    path=fixture.output/'chunks'/'0000'/'receipt.json'
    receipt['complete']=False;native.write(path,receipt)
    with pytest.raises(ValueError):native.chunk_receipt(fixture.output,plan['chunks'][0])
    receipt['complete']=True
    escaped=fixture.output.parent/'escaped.parquet'
    escaped.write_bytes(Path(receipt['prediction_path']).read_bytes())
    receipt['prediction_path']=str(escaped);native.write(path,receipt)
    with pytest.raises(ValueError):native.chunk_receipt(fixture.output,plan['chunks'][0])


def test_prediction_byte_rewrite_invalidates_receipt(fixture):
    plan=prepared(fixture);claim=native.claim_chunk(fixture.output,'worker_a')
    receipt=native.commit_chunk(fixture.output,claim,predictions(fixture,claim),'worker_a')
    Path(receipt['prediction_path']).write_bytes(b'replaced')
    with pytest.raises(ValueError):native.chunk_receipt(fixture.output,plan['chunks'][0])


def test_pinned_cache_tokenizer_metadata_cannot_change_after_validation(fixture):
    base=Path(fixture.p['backbone_path']);base.mkdir()
    for name in ('config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json'):
        (base/name).write_text('{}')
    (base/'weights.safetensors').write_bytes(b'synthetic-bound-weight-contents')
    fixture.p['backbone_weights']={'weights.safetensors':dict(
        sha256=native.sha(base/'weights.safetensors'),size=(base/'weights.safetensors').stat().st_size)}
    assert native.prepare_cache(fixture.output)
    (base/'tokenizer_config.json').write_text('{"padding_side":"left"}')
    with pytest.raises(ValueError):native.prepare_cache(fixture.output)


def test_fork_exec_identity_waits_for_nonempty_exact_worker_argv(fixture,monkeypatch):
    command=['python','siren_native_eval.py','worker','--output',str(fixture.output)]
    good=dict(pid=123,uid=os.getuid(),argv=command)
    replies=iter([ValueError('temporarily empty cmdline'),dict(good,argv=['python','coordinator']),good])
    def identity(pid):
        reply=next(replies)
        if isinstance(reply,Exception):raise reply
        return reply
    sleeps=[]
    monkeypatch.setattr(native.inventory,'process_identity',identity)
    monkeypatch.setattr(native.time,'sleep',lambda value:sleeps.append(value))
    process=SimpleNamespace(pid=123,poll=lambda:None)
    assert native.wait_child_identity(process,command)==good
    assert len(sleeps)==2


def test_early_child_exit_does_not_get_a_worker_ledger(fixture,monkeypatch):
    monkeypatch.setattr(native.inventory,'process_identity',lambda pid:pytest.fail('Exited child cannot be registered'))
    with pytest.raises(RuntimeError):native.wait_child_identity(SimpleNamespace(pid=123,poll=lambda:1),['python'])


def test_unknown_or_reused_pid_identity_is_not_treated_as_our_live_worker(fixture,monkeypatch):
    expected=native.inventory.process_identity(os.getpid())
    monkeypatch.setattr(native.inventory,'process_identity',lambda pid:dict(expected,start_time_ticks=expected['start_time_ticks']+1))
    assert not native.identity_alive(expected)

