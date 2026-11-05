"""CPU checks for official MLP means, strict same-backbone replay and six-head barriers."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.hanguard import siren_same_backbone_features as features


class Padded(dict):
    def to(self, device):
        return Padded({k: v.to(device) for k, v in self.items()})


class Tokenizer:
    padding_side = 'right'
    pad_token_id = 0

    def pad(self, rows, **kwargs):
        multiple = kwargs['pad_to_multiple_of']
        width = ((max(len(v['input_ids']) for v in rows) + multiple - 1) // multiple) * multiple
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        for n, row in enumerate(rows):
            ids[n, :len(row['input_ids'])] = torch.tensor(row['input_ids'])
            mask[n, :len(row['input_ids'])] = 1
        return Padded(input_ids=ids, attention_mask=mask)


class MLP(torch.nn.Module):
    def forward(self, hidden):
        return 2 * hidden + 1


class Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = MLP()

    def forward(self, hidden):
        return hidden + self.mlp(hidden)


class Backbone(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Layer(), Layer()])

    def forward(self, input_ids, **kwargs):
        value = torch.stack((input_ids, input_ids * 2), dim=-1).float()
        for layer in self.layers:
            value = layer(value)
        return value


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    torch.set_num_threads(2)
    output, parent = tmp_path / 'new', tmp_path / 'parent'
    output.mkdir(); parent.mkdir()
    extraction = dict(token_budget=8, max_micro=2, pad_multiple=1, max_tokens=20)
    pp = dict(model_path=str(tmp_path / 'model'), model_type='synthetic',
        num_layers=2, hidden_size=2, data_sha256={'train': 'raw-train'},
        features_dir=str(parent / 'features'), extraction=extraction)
    features.dump(parent / 'protocol.json', pp)
    p = dict(parent=str(parent), model_path=pp['model_path'], data_sha256=pp['data_sha256'],
        num_layers=2, hidden_size=2, feature_batch_token_budget=8, max_micro=2, pad_multiple=1)
    features.dump(output / 'protocol.json', p)
    lengths = np.asarray([3, 1, 2], np.int32)
    groups = [[1, 2], [0]]
    chunks = [dict(chunk_id=i, group_start=i, group_stop=i+1,
                   rows=len(g), tokens=int(lengths[g].sum())) for i, g in enumerate(groups)]
    plan = dict(rows=3, num_layers=2, hidden_size=2, groups=groups, chunks=chunks,
        protocol_sha256=features.sha(parent / 'protocol.json'), extraction=extraction,
        ordered_base_id_sha256=features.clean.base.ordered_base_id_sha256(['a','b','c']))
    data = dict(lengths=lengths, encoded=features.clean.EncodedRows(
        np.asarray([1,2,3,4,5,6],np.int32), np.asarray([0,3,4,6],np.int64)),
        meta=pd.DataFrame(dict(base_id=['a','b','c'], prompt_tokens=lengths)))
    source = parent / 'features/train'
    source.mkdir(parents=True)
    features.dump(source / 'plan.json', plan)
    records = []
    capture = features.MeanCapture(Backbone())
    for chunk in chunks:
        rows = features._rows(plan, chunk)
        target = source / 'chunks' / f'{chunk["chunk_id"]:06d}' / 'attempt_001'
        target.mkdir(parents=True)
        tokens, last = [], []
        for row in rows:
            ids = torch.tensor([data['encoded'][row]],dtype=torch.long)
            _, current, _ = capture(dict(input_ids=ids, attention_mask=torch.ones_like(ids)))
            last.append(current[0])
            base = np.asarray(data['encoded'][row])
            tokens.append(9*np.stack((base,2*base),axis=1)+4)
        values = {'rows.npy':rows,'lengths.npy':lengths[rows],
            'offsets.npy':np.r_[0,np.cumsum(lengths[rows])].astype(np.int64),
            'last.npy':np.asarray(last,np.float16), 'tokens.npy':np.concatenate(tokens).astype(np.float16)}
        for name,value in values.items():features.clean._save_array(target/name,value)
        features.dump(target/'row_identity.json',dict(base_ids=data['meta'].base_id.iloc[rows].tolist()))
        artifacts={n:dict(path=str(target/n),sha256=features.sha(target/n)) for n in features.clean.PAYLOAD_FILES}
        receipt=dict(schema=features.clean.SCHEMA,complete=True,split='train',chunk=chunk,
            protocol_sha256=plan['protocol_sha256'],plan_sha256=features.sha(source/'plan.json'),
            attempt=1,artifacts=artifacts)
        receipt_path=target.parent/'receipt.json';features.dump(receipt_path,receipt)
        records.append(dict(chunk_id=chunk['chunk_id'],receipt_sha256=features.sha(receipt_path),artifacts=artifacts))
    capture.close()
    features.dump(source/'manifest.json',dict(chunks=records))
    monkeypatch.setattr(features,'_protocol',lambda path:p)
    monkeypatch.setattr(features.clean,'_protocol',lambda path:pp)
    monkeypatch.setattr(features.clean,'_prepared',lambda path,split:(plan,data))
    return output,parent,p,pp,plan,data


def test_masked_mean_excludes_nan_padding_and_matches_native_bfloat16_mean():
    hidden=torch.tensor([[[65504.],[65504.],[float('nan')]]],dtype=torch.bfloat16)
    result=features.masked_mean(hidden,torch.tensor([[True,True,False]]))
    assert result.dtype==torch.bfloat16
    assert result.item()==float(hidden[0,:2].mean())
    with pytest.raises(ValueError,match='Nonfinite'):
        features.masked_mean(hidden,torch.ones((1,3),dtype=torch.bool))


def test_capture_gets_mlp_means_and_keeps_residual_reference_distinct():
    capture=features.MeanCapture(Backbone())
    try:
        mean,last,tokens=capture(dict(input_ids=torch.tensor([[2,4,0],[8,0,0]]),
            attention_mask=torch.tensor([[1,1,0],[1,0,0]])))
        np.testing.assert_array_equal(mean,np.asarray([[[7,13],[21,39]],[[17,33],[51,99]]],np.float16))
        np.testing.assert_array_equal(last,np.asarray([[[13,25],[40,76]],[[25,49],[76,148]]],np.float16))
        with pytest.raises(ValueError,match='right-padding'):
            capture(dict(input_ids=torch.tensor([[2,0,4]]),attention_mask=torch.tensor([[1,0,1]])))
    finally: capture.close()


def test_test_barrier_precedes_parent_reads(fixture,monkeypatch):
    output,*_=fixture
    monkeypatch.setattr(features,'_parent_data',lambda *a:pytest.fail('Read test parent before lock'))
    with pytest.raises(ValueError,match='selection lock'):features.prepare(output,'test')
    features.dump(output/'selection_lock.json',dict(complete=True,protocol_sha256='other'))
    with pytest.raises(ValueError,match='another protocol'):features.load_mean(output,'test')


def test_matching_complete_stub_cannot_bypass_real_six_head_validator(fixture,monkeypatch):
    output,*_=fixture
    features.dump(output/'selection_lock.json',dict(complete=True,formal_heads=6,
        protocol_sha256=features.sha(output/'protocol.json'),artifacts={}))
    called=[]
    def invalid(path):
        called.append(path)
        raise ValueError('Missing six real selections')
    monkeypatch.setattr(features,'_verify_test_lock',invalid)
    monkeypatch.setattr(features,'_parent_data',lambda *a:pytest.fail('Read test before real selection verification'))
    with pytest.raises(ValueError,match='six real selections'):features.prepare(output,'test')
    assert called==[output]


def test_verified_test_lock_is_rechecked_if_any_selected_artifact_changes(fixture,monkeypatch):
    output,*_=fixture
    checkpoint=output/'selected.pt';checkpoint.write_bytes(b'checkpoint')
    features.dump(output/'selection_lock.json',dict(complete=True,formal_heads=6,
        protocol_sha256=features.sha(output/'protocol.json'),
        artifacts={str(checkpoint):features.sha(checkpoint)}))
    calls=[]
    monkeypatch.setattr(features,'_verify_test_lock',lambda path:calls.append(path))
    features._barrier(output,'test');features._barrier(output,'test')
    assert calls==[output]
    checkpoint.write_bytes(b'changed selected checkpoint')
    features._barrier(output,'test')
    assert calls==[output,output]


def test_parent_microbatch_shape_cannot_be_silently_changed(fixture):
    output,parent,p,*_=fixture
    p['max_micro']=1
    with pytest.raises(ValueError,match='microbatch shapes'):features.prepare(output,'train')


def test_prepare_binds_parent_manifest_bytes(fixture):
    output,parent,*_=fixture
    first=features.prepare(output,'train')
    assert features.prepare(output,'train')==first
    features.dump(parent/'features/train/manifest.json',dict(chunks=[]))
    with pytest.raises(ValueError,match='preparation changed'):features.prepare(output,'train')


def complete(fixture,worker='cpu'):
    output,parent,p,pp,parent_plan,data=fixture
    plan=features.prepare(output,'train')
    capture=features.MeanCapture(Backbone())
    try:
        while True:
            claim=features._claim(output,'train',plan,worker)
            if claim is None:break
            features._extract_chunk(output,'train',worker,claim,plan,data,parent,parent_plan,capture,Tokenizer(),'cpu')
    finally:capture.close()
    assert features._finalize(output,'train',plan)
    return features.load_mean(output,'train')


def test_full_cache_is_readonly_in_parent_row_order_and_resumable(fixture):
    output,*_=fixture
    value=complete(fixture)
    assert isinstance(value,np.memmap)
    assert not value.flags.writeable
    np.testing.assert_array_equal(value,np.asarray([[[5,9],[15,27]],[[9,17],[27,51]],[[12,23],[36,69]]],np.float16))
    assert features.is_complete(output,'train')
    plan=features.prepare(output,'train')
    assert features._claim(output,'train',plan,'restart') is None
    assert features._finalize(output,'train',plan)


def test_last_and_full_token_mismatch_stop_without_committing_receipt(fixture):
    output,parent,p,pp,parent_plan,data=fixture
    plan=features.prepare(output,'train');claim=features._claim(output,'train',plan,'bad')
    capture=features.MeanCapture(Backbone())
    def changed(batch):
        mean,last,tokens=capture(batch)
        tokens=tokens.copy();tokens[0,0]+=1
        return mean,last,tokens
    try:
        with pytest.raises(RuntimeError,match='differ from the parent'):
            features._extract_chunk(output,'train','bad',claim,plan,data,parent,parent_plan,changed,Tokenizer(),'cpu')
    finally:capture.close()
    assert not (Path(claim['directory']).parent/'receipt.json').exists()
    mismatch=features.read(Path(claim['directory'])/'reference_mismatch.json')
    assert mismatch['checks'][0]['last']['exact'] is True
    assert mismatch['checks'][0]['final_tokens']['max_abs']==1.


def test_foreign_claim_is_never_replaced(fixture):
    output,*_=fixture
    plan=features.prepare(output,'train');claim=features._claim(output,'train',plan,'one')
    path=Path(claim['directory']).parent/'claim.json'
    foreign=dict(claim,study='/some/other/study');features.dump(path,foreign)
    with pytest.raises(ValueError,match='another study'):features._claim(output,'train',plan,'two')
    assert features.read(path)==foreign


def test_dead_owned_claim_gets_new_attempt_without_reusing_partial(fixture,monkeypatch):
    output,*_=fixture
    plan=features.prepare(output,'train');old=features._claim(output,'train',plan,'old')
    (Path(old['directory'])/'partial.txt').write_text('do not reuse')
    monkeypatch.setattr(features.clean,'_same_live_process',lambda identity:False)
    new=features._claim(output,'train',plan,'new')
    assert new['attempt']==2 and new['chunk']==old['chunk']
    assert (Path(old['directory'])/'partial.txt').read_text()=='do not reuse'
    assert (Path(old['directory']).parent/'abandoned_attempt_001.json').exists()


def test_corrupt_committed_chunk_is_rejected(fixture):
    output,*_=fixture
    complete(fixture)
    path=next((output/'mean_features/train/chunks').glob('*/attempt_001/mean.npy'))
    value=np.load(path,mmap_mode='r+');value[0,0,0]+=1;value.flush();del value
    with pytest.raises(ValueError,match='bytes changed'):features.load_mean(output,'train')


def test_corrupt_canonical_mean_is_rejected(fixture):
    output,*_=fixture
    complete(fixture)
    value=np.load(output/'mean_features/train/mean.npy',mmap_mode='r+');value[0,0,0]+=1;value.flush();del value
    with pytest.raises(ValueError,match='manifest or array bytes'):features.load_mean(output,'train')


def test_parent_cached_feature_bytes_are_verified(fixture):
    output,parent,p,pp,plan,data=fixture
    path=parent/'features/train/chunks/000000/attempt_001/tokens.npy'
    value=np.load(path,mmap_mode='r+');value[0,0]+=1;value.flush();del value
    with pytest.raises(ValueError,match='Parent cached feature bytes changed'):
        features._parent_chunk(parent,'train',plan,data,plan['chunks'][0])


def test_idle_worker_keeps_one_model_loaded_until_other_claims_complete(fixture,monkeypatch):
    output,*_=fixture
    admissions=[];loads=[];finished=[];sleeps=[]
    backbone=Backbone()
    monkeypatch.setattr(features,'_admit',lambda *a:admissions.append(a))
    def setup(parent):
        loads.append(parent)
        return backbone,backbone,Tokenizer()
    monkeypatch.setattr(features.clean,'_setup_model',setup)
    class Kernel:
        def snapshot(self):return dict(checked=True)
    monkeypatch.setattr(features.runtime,'DeterministicKernelPath',lambda **kw:Kernel())
    monkeypatch.setattr(features,'_claim',lambda *a:None)
    def finalize(*args):
        finished.append(args)
        return len(finished)>1
    monkeypatch.setattr(features,'_finalize',finalize)
    monkeypatch.setattr(features.time,'sleep',lambda seconds:sleeps.append(seconds))
    features.extract_worker(output,'train','idle','cpu')
    assert len(loads)==1 and len(admissions)==1
    assert len(finished)==2 and len(sleeps)==1 and 0<sleeps[0]<=1


def test_bfloat16_pooling_equals_official_per_row_valid_slice():
    hidden=torch.tensor([[[.173,.999],[1.875,8.25],[float('nan'),float('nan')]],
                         [[4.125,-.4375],[1.,1.],[2.,2.]]],dtype=torch.bfloat16)
    mask=torch.tensor([[1,1,0],[1,0,0]],dtype=torch.bool)
    expected=torch.stack([hidden[0,:2].mean(0),hidden[1,:1].mean(0)])
    actual=features.masked_mean(hidden,mask)
    assert actual.dtype==torch.bfloat16
    assert torch.equal(actual,expected)
    assert torch.equal(actual.to(torch.float16).float(),actual.float())


def test_missing_mlp_module_is_rejected():
    backbone=Backbone();backbone.layers[1]=torch.nn.Identity()
    with pytest.raises(ValueError,match='complete mlp module'):
        features.MeanCapture(backbone)


def test_calibration_checks_original_memory_extremes_and_exact_references(fixture):
    output,parent,p,pp,parent_plan,data=fixture
    plan=features.prepare(output,'train');capture=features.MeanCapture(Backbone())
    try:
        result=features._calibration(output,'train','calibrate',plan,data,parent,parent_plan,
                                     capture,Tokenizer(),'cpu')
    finally:capture.close()
    assert result['passed'] and result['original_microbatches_preserved']
    assert {c['group'] for c in result['checks']}=={0,1}
    assert all(c['last']['exact'] and c['final_tokens']['exact']
               and c['repeated_mlp_mean_exact'] for c in result['checks'])


def test_uuid_admission_rejects_other_worker_birth_before_cuda(fixture,monkeypatch):
    output,*_=fixture
    identity=dict(pid=1,uid=1,start_time_ticks=10,command_sha256='same',argv=['worker'],cwd='here')
    features.dump(output/'workers/me.admitted.json',dict(identity=identity,
        protocol_sha256=features.sha(output/'protocol.json'),gpu_uuid='GPU-owned'))
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','GPU-owned')
    monkeypatch.setattr(features.clean.inventory,'process_identity',lambda pid:dict(identity,pid=2))
    monkeypatch.setattr(features.torch.cuda,'init',lambda:pytest.fail('Reached CUDA on foreign birth'))
    with pytest.raises(ValueError,match='worker birth and UUID'):
        features._admit(output,'me','cuda')

