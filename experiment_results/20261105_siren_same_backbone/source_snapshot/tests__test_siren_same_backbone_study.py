import json
import os
from pathlib import Path
import pytest
from scripts.hanguard import siren_same_backbone_study as study


def test_six_formal_heads(tmp_path):
    state=study.status(tmp_path)
    assert state['formal_heads_total']==6
    assert state['selected_heads']==state['completed_heads']==0
    assert len(study.READOUT)*len(study.TASKS)*len(study.SEEDS)==6


def test_memory_admission_and_resource_retry():
    job=dict(phase='mean_extract',split='train',slot=0)
    assert study.allocate(dict(free_gib=19.99),job) is None
    assert study.allocate(dict(free_gib=20),job)['cap_gib']==12
    assert study.allocate(dict(free_gib=27.99),job,12) is None
    assert study.allocate(dict(free_gib=28),job,12)['cap_gib']==20
    assert study.allocate(dict(free_gib=48),job,20) is None
    assert study.allocate(dict(free_gib=12),dict(phase='fit'),4)['cap_gib']==8


def test_uncertain_live_identity_does_not_duplicate(monkeypatch):
    monkeypatch.setattr(study.process_inventory,'process_identity',lambda pid:None)
    assert study.same_process(dict(pid=os.getpid()))


def test_protocol_rejects_changed_source(tmp_path):
    source=tmp_path/'source.py';source.write_text('original')
    p=dict(schema=study.SCHEMA,output=str(tmp_path),methods=list(study.READOUT),
        formal_heads=6,tasks=list(study.TASKS),seeds=list(study.SEEDS),
        extra_fusion_variants=False,sources={str(source):study.sha(source)},inputs={})
    study.write(tmp_path/'protocol.json',p)
    study.write(tmp_path/'protocol_registration.json',dict(protocol_sha256=study.sha(tmp_path/'protocol.json')))
    assert study.verify(tmp_path)==p
    source.write_text('changed')
    with pytest.raises(ValueError,match='source changed'):study.verify(tmp_path)


def test_test_jobs_absent_until_real_selection_lock(tmp_path,monkeypatch):
    from scripts.hanguard import siren_same_backbone_features as features
    monkeypatch.setattr(features,'is_complete',lambda output,split:False)
    jobs=study.pending(tmp_path,{})
    assert jobs and {j['phase'] for j in jobs}=={'mean_extract'}
    assert {j['split'] for j in jobs}=={'train','validation'}


def test_uuid_isolation_and_command_parser(tmp_path,monkeypatch):
    (tmp_path/'workers').mkdir();(tmp_path/'protocol.json').write_text('{}')
    captured={}
    class Process:
        pid=12345
        def poll(self):return None
    def popen(command,**kwargs):
        captured.update(command=command,**kwargs);return Process()
    monkeypatch.setattr(study.subprocess,'Popen',popen)
    monkeypatch.setattr(study.process_inventory,'process_identity',lambda pid:dict(pid=pid))
    entry=study.launch(tmp_path,dict(index=4,uuid='GPU-test'),dict(phase='mean_extract',split='train',slot=0,cap_gib=12.))
    entry['log'].close()
    assert captured['env']['CUDA_VISIBLE_DEVICES']=='GPU-test'
    parsed=study.parser().parse_args(captured['command'][2:])
    assert parsed.cap_gib==12. and parsed.split=='train'
    ledger=json.loads(next((tmp_path/'workers').glob('*.json')).read_text())
    assert ledger['gpu_uuid']=='GPU-test' and ledger['job']['cap_gib']==12.
