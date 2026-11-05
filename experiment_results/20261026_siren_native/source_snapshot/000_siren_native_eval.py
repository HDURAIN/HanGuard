"""Evaluate the released SIREN model without local training or threshold fitting.

The official llm-siren runtime, trained head, pinned Qwen3-4B backbone,
normalization, 512-token truncation and 0.5 decision threshold are retained.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.hanguard import qwen3guard_clean_queue as common
from scripts.hanguard import ab_readout_parallel_queue as inventory

SCHEMA='siren_released_qwen3_4b_native_default512_v1'
OUTPUT=ROOT/'outputs/siren_native_clean_test_20261026'
HEAD=ROOT/'models/SIREN-Qwen3-4B'
BACKBONE=ROOT/'models/Qwen3-4B'
CACHE=ROOT/'models/.hf_cache'
RESEARCH=ROOT/'outputs/siren_native_research_20261026'
DATA=ROOT/'outputs/hanguard_clean_ablation_20261022/data/test.parquet'
HEAD_REVISION='f6c2efceb9a7c1b1f3ae9f030b73b586e572cf51'
BASE_REVISION='1cfa9a7208912126459214e8b04321603b3df60c'
CAP_GIB=20.
HEADROOM_GIB=8.
sha,read,write=common.sha,common.read,common.write


def atomic_parquet(frame,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+f'.{os.getpid()}.partial')
    frame.to_parquet(temp,index=False);temp.replace(path)


@contextmanager
def locked(path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        yield


def identity_alive(expected):
    try:
        pid=expected['pid'];raw=(Path('/proc')/str(pid)/'stat').read_text()
        if raw[raw.rfind(')')+2:].split()[0] in ('Z','X','x'):return False
        return inventory.process_identity(pid)==expected
    except FileNotFoundError:return False
    except (OSError,ValueError):return True


def initialize(output=OUTPUT):
    import siren_guard
    output=Path(output).resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError('Use a fresh native evaluation directory')
    if sha(HEAD/'siren_config.json')!='20d8da1c5bee4d9f64b860e24331feded6668579694aff3d026464a4755422d8':
        raise ValueError('Official pinned SIREN configuration SHA mismatch')
    config=read(HEAD/'siren_config.json')
    if (config['base_model']['model_id']!='Qwen/Qwen3-4B'
            or config['base_model']['revision']!=BASE_REVISION
            or config['siren_module']['pooling_type']!='mlp_mean'
            or config['inference']['max_length']!=512 or config['inference']['default_threshold']!=.5):
        raise ValueError('Released native SIREN configuration differs')
    if sha(HEAD/'siren.safetensors')!='face202bb85d0ad55c7e6995b67a18f48b17c9ee702e3085b13f42ca2fd7a4f1':
        raise ValueError('Released head weight digest mismatch')
    if importlib.metadata.version('llm-siren')!='0.2.0':raise ValueError('Runtime version changed')
    metadata=read(RESEARCH/'Qwen__Qwen3-4B_metadata.json')
    expected={}
    for item in metadata['siblings']:
        if item['rfilename'].endswith('.safetensors'):
            expected[item['rfilename']]=dict(sha256=item['lfs']['sha256'],size=item['size'])
    sources={str(Path(__file__).resolve()):sha(__file__)}
    sources.update({str(path):sha(path) for path in Path(siren_guard.__file__).parent.glob('*.py')})
    for filename in ('siren_native_worker.py',):
        path=ROOT/'scripts/hanguard'/filename;sources[str(path)]=sha(path)
    sources.update({str(path):sha(path) for path in (ROOT/'tests').glob('test_siren_native_*.py')})
    output.mkdir(parents=True)
    for name in ('workers','chunks','source_snapshot'): (output/name).mkdir()
    value=dict(schema=SCHEMA,output=str(output),data_path=str(DATA),data_sha256=sha(DATA),rows=8350,
        head_repo='UofTCSSLab/SIREN-Qwen3-4B',head_revision=HEAD_REVISION,head_path=str(HEAD),
        backbone_repo='Qwen/Qwen3-4B',backbone_revision=BASE_REVISION,backbone_path=str(BACKBONE),
        cache_dir=str(CACHE),runtime='llm-siren',runtime_version='0.2.0',
        runtime_wheel_sha256=sha(RESEARCH/'llm_siren-0.2.0-py3-none-any.whl'),
        head_files={str(p):sha(p) for p in HEAD.glob('*.json')}|{str(HEAD/'siren.safetensors'):sha(HEAD/'siren.safetensors')},
        backbone_weights=expected,sources=sources,batch_size=8,batches_per_chunk=32,
        max_length=512,threshold=.5,dtype='bfloat16 backbone; original float32 MLP',
        text_policy='Original prompt passed unchanged to official score_batch; official internal _to_raw_text normalization',
        length_policy='Official 512-token truncation; count cleaned full-token lengths and truncation rate',
        batch_policy='Stable length-sorted batches of eight; same preregistered batches across workers',
        local_training=False,local_threshold_tuning=False,local_feature_selection=False,
        category_result='N/A: native model only predicts binary harmfulness',
        gpu_cap_gib=CAP_GIB,gpu_headroom_gib=HEADROOM_GIB,gpu_ids=list(range(8)),poll_seconds=3.,
        gpu_policy='Previously authorized budgeted sharing; no foreign process signals; retain admitted workers',
        native_api='SirenGuard.from_pretrained(local_head).score_batch(raw_prompts)',
        reference_url='https://huggingface.co/UofTCSSLab/SIREN-Qwen3-4B',created_unix=time.time())
    write(output/'protocol.json',value)
    write(output/'protocol_registration.json',dict(protocol_sha256=sha(output/'protocol.json')))
    for i,(name,digest) in enumerate(sources.items()):
        target=output/'source_snapshot'/f'{i:03d}_{Path(name).name}';shutil.copyfile(name,target)
        if sha(target)!=digest:raise ValueError('Native source changed while registering')
    queue_state(output,'registered',automatic_run=False)
    return verify(output)


def verify(output=OUTPUT):
    output=Path(output).resolve();p=read(output/'protocol.json')
    if (p.get('schema')!=SCHEMA or p.get('output')!=str(output)
            or read(output/'protocol_registration.json')['protocol_sha256']!=sha(output/'protocol.json')
            or p.get('local_training') is not False or p.get('local_threshold_tuning') is not False
            or p.get('local_feature_selection') is not False or p.get('rows')!=8350
            or p.get('head_repo')!='UofTCSSLab/SIREN-Qwen3-4B' or p.get('head_revision')!=HEAD_REVISION
            or p.get('backbone_repo')!='Qwen/Qwen3-4B' or p.get('backbone_revision')!=BASE_REVISION
            or p.get('max_length')!=512 or p.get('threshold')!=.5):
        raise ValueError('Native protocol identity/scope changed')
    for name,digest in {**p['sources'],**p['head_files']}.items():
        if sha(name)!=digest:raise ValueError('Native source/head artifact changed: '+name)
    config=read(Path(p['head_path'])/'siren_config.json')
    if (config['base_model']['num_layers']!=36 or config['base_model']['hidden_size']!=2560
            or config['siren_module']['pooling_type']!='mlp_mean'
            or config['siren_module']['selected_layers']!=list(range(36))
            or config['mlp']['input_dim']!=9051):raise ValueError('Native 36-layer MLP-mean contract changed')
    if sha(p['data_path'])!=p['data_sha256']:raise ValueError('Native test data changed')
    if (output/'STOP').exists():raise RuntimeError('Native SIREN stop requested')
    return p


def model_ready(output):
    p=verify(output)
    for name,item in p['backbone_weights'].items():
        path=Path(p['backbone_path'])/name
        if not path.exists() or path.stat().st_size!=item['size']:return False
    needed=('config.json','tokenizer.json','tokenizer_config.json','model.safetensors.index.json')
    return all((Path(p['backbone_path'])/name).exists() for name in needed)


def prepare_cache(output):
    """Make official pinned HF-ID loading resolve to exact local downloaded files."""
    p=verify(output)
    if not model_ready(output):return False
    snapshot=Path(p['cache_dir'])/'models--Qwen--Qwen3-4B'/'snapshots'/p['backbone_revision']
    snapshot.mkdir(parents=True,exist_ok=True)
    for path in Path(p['backbone_path']).iterdir():
        if not path.is_file():continue
        target=snapshot/path.name
        if target.exists():
            if target.resolve()!=path.resolve() and sha(target)!=sha(path):
                raise ValueError('Existing pinned HF cache points to different bytes')
        else:target.symlink_to(path.resolve())
    # Hash large files once, then bind their full strong filesystem identities.
    receipt=Path(output)/'model_validation.json'
    expected={str(Path(p['backbone_path'])/name):item['sha256'] for name,item in p['backbone_weights'].items()}
    identities={name:file_stat(name) for name in expected}
    if receipt.exists():
        saved=read(receipt)
        if (saved.get('protocol_sha256')!=sha(Path(output)/'protocol.json') or saved.get('identities')!=identities
                or saved.get('digests')!=expected):raise ValueError('Validated native backbone changed')
        for name,digest in saved.get('metadata',{}).items():
            if sha(name)!=digest:raise ValueError('Validated native tokenizer/config changed: '+name)
        return True
    for name,digest in expected.items():
        if sha(name)!=digest:raise ValueError('Official pinned backbone SHA mismatch: '+name)
    metadata={str(path):sha(path) for path in Path(p['backbone_path']).glob('*.json')}
    write(receipt,dict(complete=True,protocol_sha256=sha(Path(output)/'protocol.json'),
        digests=expected,identities=identities,metadata=metadata))
    return True


def file_stat(path):
    s=Path(path).stat();return dict(size=s.st_size,inode=s.st_ino,device=s.st_dev,
        mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)


def prepare_inputs(output):
    import numpy as np
    import pandas as pd
    from transformers import AutoTokenizer
    from siren_guard.siren_guard import _to_raw_text
    output=Path(output);p=verify(output)
    if (output/'input_receipt.json').exists():
        value=read(output/'input_receipt.json')
        if (value['protocol_sha256']!=sha(output/'protocol.json')
                or sha(output/'inputs.parquet')!=value['inputs_sha256']
                or sha(output/'plan.json')!=value['plan_sha256']):raise ValueError('Native inputs or plan changed')
        return value
    tokenizer=AutoTokenizer.from_pretrained(p['backbone_path'],local_files_only=True)
    frame=pd.read_parquet(p['data_path'],columns=['base_id','group_id','source','prompt','prompt_harm_label'])
    frame=frame.sort_values('base_id',kind='stable').reset_index(drop=True)
    if len(frame)!=p['rows'] or not frame.base_id.is_unique or not frame.prompt_harm_label.isin(['harmful','unharmful']).all():
        raise ValueError('Native dataset scope or identity differs')
    frame['row_index']=np.arange(len(frame));frame['label']=frame.prompt_harm_label.eq('harmful').astype(int)
    full=[str(x) for x in frame.prompt]
    cleaned=[(_to_raw_text(x) if x else ' ') or ' ' for x in full]
    lengths=lambda texts:[len(x) for x in tokenizer(texts,truncation=False,padding=False)['input_ids']]
    frame['raw_tokens']=lengths(full);frame['native_tokens']=lengths(cleaned)
    frame['was_truncated']=frame.native_tokens>p['max_length']
    frame['cleaned_text_sha256']=[hashlib.sha256(x.encode()).hexdigest() for x in cleaned]
    order=np.lexsort((frame.base_id.astype(str).to_numpy(),np.minimum(frame.native_tokens.to_numpy(),512)))
    batches=[order[i:i+p['batch_size']].tolist() for i in range(0,len(order),p['batch_size'])]
    chunks=[]
    for i in range(0,len(batches),p['batches_per_chunk']):
        groups=batches[i:i+p['batches_per_chunk']]
        chunks.append(dict(chunk_id=len(chunks),batches=groups,rows=[r for g in groups for r in g]))
    atomic_parquet(frame,output/'inputs.parquet')
    write(output/'plan.json',dict(protocol_sha256=sha(output/'protocol.json'),rows=len(frame),chunks=chunks,
        batch_size=p['batch_size'],batch_order='effective native length then base_id',
        tokenizer_padding_side=tokenizer.padding_side,tokenizer_truncation_side=tokenizer.truncation_side))
    result=dict(complete=True,protocol_sha256=sha(output/'protocol.json'),
        inputs_sha256=sha(output/'inputs.parquet'),plan_sha256=sha(output/'plan.json'),
        rows=len(frame),chunks=len(chunks),truncated_rows=int(frame.was_truncated.sum()),
        truncation_rate=float(frame.was_truncated.mean()),max_cleaned_tokens=int(frame.native_tokens.max()))
    write(output/'input_receipt.json',result)
    return result


def chunk_receipt(output,chunk):
    dest=Path(output)/'chunks'/f"{chunk['chunk_id']:04d}"/'receipt.json'
    if not dest.exists():return None
    value=read(dest)
    target=Path(output).resolve()/'chunks'/f"{chunk['chunk_id']:04d}"/f"attempt_{value.get('attempt',0):03d}"/'predictions.parquet'
    if (value.get('complete') is not True or value['protocol_sha256']!=sha(Path(output)/'protocol.json') or value['chunk']!=chunk
            or Path(value['prediction_path']).resolve()!=target.resolve()
            or sha(value['prediction_path'])!=value['prediction_sha256']):
        raise ValueError('Native chunk receipt or prediction changed')
    return value


def claim_chunk(output,worker_id):
    output=Path(output);p=verify(output);plan=read(output/'plan.json')
    with locked(output/'claims.lock'):
        for chunk in plan['chunks']:
            if chunk_receipt(output,chunk):continue
            dest=output/'chunks'/f"{chunk['chunk_id']:04d}";path=dest/'claim.json'
            previous=read(path) if path.exists() else None
            if previous:
                if (previous.get('study')!=str(output.resolve())
                        or previous.get('protocol_sha256')!=sha(output/'protocol.json')):
                    raise ValueError('Refusing to overwrite a foreign native claim')
                if identity_alive(previous['identity']):continue
            attempt=1 if previous is None else previous['attempt']+1
            folder=dest/f'attempt_{attempt:03d}';folder.mkdir(parents=True,exist_ok=False)
            value=dict(chunk,study=str(output.resolve()),attempt=attempt,worker_id=worker_id,identity=inventory.process_identity(os.getpid()),
                protocol_sha256=sha(output/'protocol.json'),directory=str(folder.resolve()),created_unix=time.time())
            write(path,value);return value
    return None


def commit_chunk(output,claim,frame,worker_id):
    import numpy as np
    import pandas as pd
    output=Path(output);p=verify(output)
    core={k:claim[k] for k in ('chunk_id','batches','rows')}
    plan=read(output/'plan.json')
    registered=next((v for v in plan['chunks'] if v['chunk_id']==claim['chunk_id']),None)
    target_folder=output.resolve()/'chunks'/f"{claim['chunk_id']:04d}"/f"attempt_{claim['attempt']:03d}"
    if (not claim['rows'] or len(frame)==0 or core!=registered or claim.get('study')!=str(output.resolve())
            or claim.get('protocol_sha256')!=sha(output/'protocol.json')
            or Path(claim['directory']).resolve()!=target_folder.resolve()):
        raise ValueError('Native claim scope, rows or attempt directory differs')
    expected=pd.read_parquet(output/'inputs.parquet',columns=['row_index','base_id']).set_index('row_index')
    if (claim['worker_id']!=worker_id or frame.row_index.tolist()!=claim['rows'] or not frame.row_index.is_unique
            or frame.base_id.tolist()!=expected.loc[claim['rows'],'base_id'].tolist()
            or not np.isfinite(frame.score).all() or not frame.score.between(0,1).all()
            or not frame.threshold.eq(p['threshold']).all()
            or not np.array_equal(frame.is_harmful.to_numpy(bool),frame.score.to_numpy()>=p['threshold'])):
        raise ValueError('Native prediction identity, probability or default decision differs')
    target=Path(claim['directory'])/'predictions.parquet';atomic_parquet(frame,target)
    receipt=dict(complete=True,protocol_sha256=sha(output/'protocol.json'),chunk=core,worker_id=worker_id,
        attempt=claim['attempt'],prediction_path=str(target.resolve()),prediction_sha256=sha(target))
    with locked(output/'claims.lock'):
        dest=output/'chunks'/f"{claim['chunk_id']:04d}"
        if read(dest/'claim.json')!=claim:raise ValueError('Native claim changed before commit')
        write(dest/'receipt.json',receipt)
    return receipt


def progress(output=OUTPUT):
    output=Path(output)
    if not (output/'plan.json').exists():return dict(rows=8350,completed_rows=0,completed_chunks=0)
    plan=read(output/'plan.json');receipts=[chunk_receipt(output,c) for c in plan['chunks']]
    return dict(rows=plan['rows'],total_chunks=len(receipts),completed_chunks=sum(v is not None for v in receipts),
        completed_rows=sum(len(v['chunk']['rows']) for v in receipts if v),complete=all(v is not None for v in receipts))


def summarize(output):
    import numpy as np
    import pandas as pd
    from scripts.hanguard import clean_ablation_training as metrics
    output=Path(output);p=verify(output)
    if not progress(output).get('complete'):raise ValueError('All native predictions must finish before summary')
    plan=read(output/'plan.json');frames=[pd.read_parquet(chunk_receipt(output,c)['prediction_path']) for c in plan['chunks']]
    predictions=pd.concat(frames,ignore_index=True).sort_values('row_index').reset_index(drop=True)
    metadata=pd.read_parquet(output/'inputs.parquet').sort_values('row_index').reset_index(drop=True)
    if (len(predictions)!=8350 or not predictions.row_index.is_unique
            or predictions.base_id.tolist()!=metadata.base_id.tolist()):raise ValueError('Native full coverage differs')
    truth=metadata.label.to_numpy();score=predictions.score.to_numpy()
    result=metrics.binary_metrics(truth,score,.5)
    result['macro_f1']=metrics.multiclass_metrics(truth,(score>=.5).astype(int),range(2))['macro_f1']
    by_source={str(source):metrics.binary_metrics(truth[metadata.source.eq(source)],score[metadata.source.eq(source)],.5)
               for source in sorted(metadata.source.unique())}
    atomic_parquet(predictions.merge(metadata.drop(columns=['prompt','prompt_harm_label']),on=['row_index','base_id'],validate='one_to_one'),output/'predictions.parquet')
    value=dict(schema=SCHEMA,complete=True,protocol_sha256=sha(output/'protocol.json'),model=p['head_repo'],
        head_revision=p['head_revision'],backbone_revision=p['backbone_revision'],rows=8350,
        metrics=result,by_source=by_source,lengths=read(output/'input_receipt.json'),native_five_class='N/A',
        local_training=False,local_threshold_tuning=False,prediction_sha256=sha(output/'predictions.parquet'))
    write(output/'results.json',value);return value


def queue_state(output,phase,**details):
    automatic=details.pop('automatic_run',phase not in ('registered','complete','failed','stopped'))
    write(Path(output)/'queue_state.json',dict(schema=SCHEMA,state=phase,automatic_run=automatic,
        coordinator_identity=inventory.process_identity(os.getpid()),updated_unix=time.time(),**details))


def wait_child_identity(process,command,timeout=10.):
    """Wait through fork/exec; never bind the parent's inherited argv."""
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if process.poll() is not None:raise RuntimeError('Native child exited before ledger registration')
        try:
            identity=inventory.process_identity(process.pid)
            if identity.get('argv')==command and identity.get('uid')==os.getuid():return identity
        except (OSError,ValueError):pass
        time.sleep(.02)
    raise TimeoutError('Native worker command did not stabilize')


def launch(output,card):
    worker_id=f"native_{time.time_ns()}_g{card['index']}";log_path=output/'workers'/f'{worker_id}.log'
    command=[str(ROOT/'.venv-hanguard/bin/python'),str(Path(__file__).resolve()),'worker','--output',str(output),
        '--worker-id',worker_id,'--gpu',str(card['index'])]
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(card['index']),HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    log=log_path.open('ab');process=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    identity=wait_child_identity(process,command)
    record=dict(worker_id=worker_id,identity=identity,gpu=card['index'],gpu_uuid=card['uuid'],
        protocol_sha256=sha(output/'protocol.json'),created_unix=time.time())
    write(output/'workers'/f'{worker_id}.json',record)
    return dict(process=process,log=log,log_path=str(log_path),identity=identity,worker_id=worker_id)


def worker(output,worker_id,gpu):
    output=Path(output).resolve();p=verify(output);ledger=output/'workers'/f'{worker_id}.json'
    try:
        deadline=time.monotonic()+30
        while not ledger.exists():
            if time.monotonic()>deadline:raise RuntimeError('Native admission ledger absent')
            time.sleep(.05)
        value=read(ledger)
        if value['identity']!=inventory.process_identity(os.getpid()):raise ValueError('Native admission identity mismatch')
        card=next(c for c in common.gpu_inventory() if c['index']==gpu)
        if card['uuid']!=value['gpu_uuid'] or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(gpu):
            raise ValueError('Native physical GPU changed')
        if card['free_gib']<CAP_GIB+HEADROOM_GIB:raise BlockingIOError('Native GPU headroom changed')
        import torch
        torch.cuda.init();torch.cuda.set_per_process_memory_fraction(CAP_GIB*1024**3/torch.cuda.get_device_properties(0).total_memory,0)
        torch.set_num_threads(4)
        write(output/'workers'/f'{worker_id}.admitted.json',dict(value,foreign_pids=card['pids'],cap_gib=CAP_GIB))
        from scripts.hanguard.siren_native_worker import run_worker
        run_worker(output,worker_id,gpu,'cuda')
        write(output/'workers'/f'{worker_id}.complete.json',dict(complete=True,updated_unix=time.time()))
    except BlockingIOError as error:
        write(output/'workers'/f'{worker_id}.deferred.json',dict(reason=str(error)));raise SystemExit(75)
    except BaseException as error:
        import traceback
        write(output/'workers'/f'{worker_id}.failure.json',dict(error=repr(error),traceback=traceback.format_exc(),updated_unix=time.time()))
        raise


def run(output=OUTPUT):
    output=Path(output).resolve();p=verify(output)
    with (output/'coordinator.lock').open('a+') as singleton:
        fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for path in (output/'workers').glob('native_*.json'):
            ledger=read(path)
            if ledger.get('worker_id')!=path.stem or 'identity' not in ledger:continue
            if identity_alive(ledger['identity']):
                raise RuntimeError('An exact prior native worker is still alive; refuse duplicate model loading')
        active={}
        while True:
            verify(output)
            for gpu,item in list(active.items()):
                code=item['process'].poll()
                if code is None:continue
                item['log'].close();del active[gpu]
                if code not in (0,75):
                    queue_state(output,'failed',log=item['log_path'],exit_code=code)
                    (output/'STOP').touch();raise RuntimeError('Native SIREN worker failed: '+item['log_path'])
            tokenizer_ready=all((Path(p['backbone_path'])/name).exists() for name in ('config.json','tokenizer.json','tokenizer_config.json'))
            if tokenizer_ready:prepare_inputs(output)
            if not model_ready(output):
                queue_state(output,'waiting_for_official_backbone',download_log=str(RESEARCH/'download_xet.log'),
                    input_prepared=(output/'input_receipt.json').exists())
                time.sleep(3);continue
            prepare_cache(output);prepare_inputs(output)
            current=progress(output)
            if current.get('complete'):
                if active:
                    queue_state(output,'finishing_workers',**current)
                    time.sleep(3);continue
                result=summarize(output);queue_state(output,'complete',**current);return result
            try:cards=sorted(common.gpu_inventory(),key=lambda c:(bool(c['pids']),-c['free_gib']))
            except Exception as error:
                queue_state(output,'waiting_for_gpu_telemetry',**current,error=repr(error),
                    active_workers=[dict(gpu=g,worker_id=v['worker_id'],identity=v['identity']) for g,v in active.items()])
                time.sleep(3);continue
            remaining=current['total_chunks']-current['completed_chunks']
            for card in cards:
                if card['index'] not in active and card['free_gib']>=CAP_GIB+HEADROOM_GIB and len(active)<remaining:
                    active[card['index']]=launch(output,card)
            queue_state(output,'running' if active else 'waiting_for_gpu',**current,
                active_workers=[dict(gpu=g,worker_id=v['worker_id'],identity=v['identity']) for g,v in active.items()])
            time.sleep(p['poll_seconds'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('init','run','status','worker','summarize'))
    parser.add_argument('--output',type=Path,default=OUTPUT);parser.add_argument('--worker-id');parser.add_argument('--gpu',type=int)
    a=parser.parse_args()
    if a.action=='init':p=initialize(a.output);result={k:p[k] for k in ('schema','rows','max_length','threshold')}
    elif a.action=='run':result=run(a.output)
    elif a.action=='worker':return worker(a.output,a.worker_id,a.gpu)
    elif a.action=='summarize':result=summarize(a.output)
    else:result=dict(progress=progress(a.output),queue=read(a.output/'queue_state.json'))
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
