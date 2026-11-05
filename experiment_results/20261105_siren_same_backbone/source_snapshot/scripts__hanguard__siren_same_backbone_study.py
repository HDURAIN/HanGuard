"""Persistent, budgeted execution of six same-backbone SIREN method comparisons.

No extra-fusion variants are part of this protocol. Original experiments,
frozen feature payloads and other users' processes are never modified.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.hanguard import qwen3guard_clean_queue as common
from scripts.hanguard import ab_readout_parallel_queue as process_inventory

SCHEMA = 'hanguard_siren_same_backbone_20261105_v1'
DEFAULT_OUTPUT = ROOT / 'outputs/hanguard_siren_same_backbone_20261105'
DEFAULT_PARENT = ROOT / 'outputs/hanguard_clean_ablation_20261022'
READOUT = ('siren',)
TASKS = ('binary', 'category')
SEEDS = (42,43,44)
read, write, sha = common.read, common.write, common.sha
BUDGETS = dict(mean_extract=dict(cap_gib=20.,headroom_gib=8.),
               fit=dict(cap_gib=4.,headroom_gib=4.),evaluate=dict(cap_gib=4.,headroom_gib=4.))
HEAD_CANDIDATES = [dict(hidden_layers=[512,512],dropouts=[.2,.2],lr=.001),
    dict(hidden_layers=[1024,256],dropouts=[.3,.3],lr=.001),
    dict(hidden_layers=[1536,64,64],dropouts=[.201003,.428764,.348297],lr=.001)]


def stat_identity(path):
    s=Path(path).stat()
    return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns,
                inode=s.st_ino,device=s.st_dev)


def same_process(expected):
    try:
        actual=process_inventory.process_identity(expected['pid'])
        if actual is None:return Path('/proc',str(expected['pid'])).exists()
        return actual == expected
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True


def initialize(output=DEFAULT_OUTPUT,parent=DEFAULT_PARENT):
    from scripts.hanguard import clean_ablation_training as original
    from scripts.hanguard import paper_pooling_controls as pooling
    output,parent=Path(output).resolve(),Path(parent).resolve()
    if output.exists() and any(output.iterdir()):raise FileExistsError('Use a fresh comparison output')
    p=original.read_protocol(parent)
    result=read(parent/'results.json')
    if not result.get('complete'):raise ValueError('Completed clean parent required')
    original.verify_selection_lock(parent)
    # The already registered pooling follow-up fully hashed these same immutable
    # payloads. Verify its strong stat identities and small-file SHA again;
    # reuse its verified digest receipts without rereading hundreds of GB.
    attestation=ROOT/'outputs/hanguard_paper_followups_20261025/pooling'
    attested=pooling.verify(attestation)
    if Path(attested['parent']).resolve()!=parent:raise ValueError('Parent attestation mismatch')
    inputs=dict(attested['inputs'])
    for filename in ('protocol.json','protocol_registration.json'):
        path=attestation/filename
        inputs[str(path)]=dict(sha256=sha(path),stat=stat_identity(path),large_payload=False)
    for name,digest in p['inputs'].items():
        path=Path(name)
        if path.is_relative_to(Path(p['model_path'])):
            inputs[name]=dict(sha256=digest,stat=stat_identity(path),large_payload=path.suffix=='.safetensors')
    sources=dict(p['code_sha256'])
    local_names=['siren_same_backbone_study.py','siren_same_backbone_training.py',
        'siren_same_backbone_features.py','paper_pooling_controls.py',
        'basic_comparison_siren.py','basic_comparison_training.py','basic_comparison_heads.py',
        'qwen3guard_clean_queue.py']
    paths=[ROOT/'scripts/hanguard'/name for name in local_names]
    paths += list((ROOT/'tests').glob('test_siren_same_backbone_*.py'))
    sources.update({str(path):sha(path) for path in paths})
    output.mkdir(parents=True)
    protocol=dict(schema=SCHEMA,output=str(output),parent=str(parent),
        parent_protocol_sha256=sha(parent/'protocol.json'),parent_results_sha256=sha(parent/'results.json'),
        model_path=p['model_path'],data_dir=p['data_dir'],data_sha256=p['data_sha256'],
        num_layers=p['num_layers'],hidden_size=p['hidden_size'],methods=list(READOUT),tasks=list(TASKS),
        seeds=list(SEEDS),formal_heads=6,extra_fusion_variants=False,
        settings=dict(effective_batch=8192,mean_batch=128,weight_decay=.0001,grad_clip=None,
            epochs=12,max_epochs=256,patience=10),
        siren=dict(C_candidates=[200,500,1000],eta_candidates=[.6,.9],
            probe_lr=.01,probe_min_epochs=12,probe_max_epochs=500,probe_patience=50,probe_batch=256,
            head_candidates=HEAD_CANDIDATES,
            l1_bias=True,probe_selection='independent per-layer C and checkpoint by validation source-mean Macro-F1',
            binary_probe='single logit BCEWithLogitsLoss plus L1/C, Adam',
            multiclass_importance='L2 of class-centered coefficients',
            weighting='validation source-mean Macro-F1 minmax with .1 floor; equal scores -> .1',
            feature='32 full MLP outputs, valid-token slice BF16 mean, lossless FP16 storage, no norm',
            adaptation='same frozen Qwen3.5-4B, fixed splits/full input, finite head search, five-class softmax probes'),
        selection_policy='Six eta/head candidates per task on seed42; seeds43/44 reuse configuration, independently refit probes',
        final_checkpoint_selection='validation source-mean Macro-F1; candidate ties by CE; Adam, 256 epochs max, patience10',
        binary_threshold='validation maximum Accuracy, plus fixed .5 secondary report',
        test_policy='All 6 final selections locked before any new test feature extraction or prediction',
        feature_batch_token_budget=p['extraction']['token_budget'],
        feature_max_micro=p['extraction']['max_micro'],max_micro=p['extraction']['max_micro'],
        feature_pad_multiple=p['extraction']['pad_multiple'],
        pad_multiple=p['extraction']['pad_multiple'],mean_reference_atol=0.,mean_reference_rtol=0.,
        inputs=inputs,sources=sources,parent_attestation=str(attestation/'protocol.json'),
        cache_verification='Prior full SHA receipts, revalidated strong inode/device/size/mtime/ctime identity',
        budgets=BUDGETS,memory_cap_tiers_gib=dict(mean_extract=[12.,20.],fit=[4.,8.],evaluate=[4.,8.]),
        gpu_ids=list(range(8)),poll_seconds=5.,
        gpu_policy='Previously authorized memory-budget sharing; one worker per GPU, cap plus entry headroom; never signal foreign processes',
        post_admission='Retain our admitted workers on later arrivals; record process identities',
        provenance='Follow-up after existing test inspection; no claim of never-inspected blind evaluation',
        reference_urls=dict(siren='https://github.com/CSSLab/SIREN/tree/88d71cbb4dd63cc61b4b6eeefefac38b6149addd',
            paper='https://arxiv.org/html/2604.18519v1'),created_unix=time.time())
    write(output/'protocol.json',protocol)
    write(output/'protocol_registration.json',dict(protocol_sha256=sha(output/'protocol.json')))
    snapshots=output/'source_snapshot';snapshots.mkdir()
    for name,digest in sources.items():
        target=snapshots/str(Path(name).relative_to(ROOT)).replace('/','__')
        shutil.copyfile(name,target)
        if sha(target)!=digest:raise RuntimeError('Source changed during registration')
    for name in ('workers','configurations','jobs'): (output/name).mkdir(exist_ok=True)
    state(output,'registered',automatic_run=False)
    return verify(output)


def verify(output):
    output=Path(output).resolve();p=read(output/'protocol.json')
    if ((output/'STOP').exists() or p.get('schema')!=SCHEMA or p.get('output')!=str(output)
            or read(output/'protocol_registration.json').get('protocol_sha256')!=sha(output/'protocol.json')
            or p.get('methods')!=list(READOUT) or p.get('formal_heads')!=6
            or p.get('tasks')!=list(TASKS) or p.get('seeds')!=list(SEEDS)
            or p.get('extra_fusion_variants') is not False):
        raise ValueError('Comparison stopped or registered scope changed')
    for name,digest in p['sources'].items():
        if sha(name)!=digest:raise ValueError('Registered comparison source changed: '+name)
    for name,item in p['inputs'].items():
        if stat_identity(name)!=item['stat']:raise ValueError('Registered parent input identity changed: '+name)
        if not item.get('large_payload') and sha(name)!=item['sha256']:
            raise ValueError('Registered parent input content changed: '+name)
    return p


def state(output,phase,**details):
    automatic=details.pop('automatic_run',phase not in ('complete','failed','stopped','registered'))
    write(Path(output)/'queue_state.json',dict(schema=SCHEMA,state=phase,automatic_run=automatic,
        coordinator_identity=process_inventory.process_identity(os.getpid()),updated_unix=time.time(),**details))


def status(output=DEFAULT_OUTPUT):
    from scripts.hanguard import siren_same_backbone_training as train
    output=Path(output);selected=[];done=[];progress=[]
    for method in READOUT:
        for task in TASKS:
            for seed in SEEDS:
                dest=train.folder(output,method,task,seed);key=f'{method}/{task}/{seed}'
                if (dest/'selection.json').exists():selected.append(key)
                if (dest/'test_results.json').exists():done.append(key)
                if (dest/'progress.json').exists():progress.append(read(dest/'progress.json'))
    means={}
    for split in ('train','validation','test'):
        dest=output/'mean_features'/split
        means[split]=dict(prepared=(dest/'plan.json').exists(),complete=(dest/'manifest.json').exists(),
            receipts=len(list(dest.glob('chunks/*/receipt.json'))))
    return dict(formal_heads_total=6,selected_heads=len(selected),completed_heads=len(done),
        selected=selected,completed=done,mean_features=means,progress=progress,
        queue=read(output/'queue_state.json') if (output/'queue_state.json').exists() else None)


def job_key(job):
    return ':'.join(str(job.get(k,'')) for k in ('phase','method','task','seed','split','slot'))


def pending(output,active):
    from scripts.hanguard import siren_same_backbone_features as means
    from scripts.hanguard import siren_same_backbone_training as train
    output=Path(output);jobs=[]
    locked=(output/'selection_lock.json').exists()
    if locked:train.verify_test_lock(output)
    phases=('validation','train','test') if locked else ('validation','train')
    for split in phases:
        if not means.is_complete(output,split):
            jobs.append(dict(phase='mean_extract',split=split,slot=0))
            if split=='train':jobs.append(dict(phase='mean_extract',split=split,slot=1))
    for method in READOUT:
        if method=='siren' and any(not means.is_complete(output,s) for s in ('train','validation')):continue
        for task in ('category','binary'):
            pilot=train.folder(output,method,task,42)
            configuration=output/'configurations'/f'{method}_{task}.json'
            pilot_ready=(pilot/'selection.json').exists() and configuration.exists()
            if pilot_ready:train.config_lock(output,method,task)
            seeds=SEEDS if pilot_ready else (42,)
            for seed in seeds:
                dest=train.folder(output,method,task,seed)
                if not (dest/'selection.json').exists() or (seed==42 and not pilot_ready):
                    jobs.append(dict(phase='fit',method=method,task=task,seed=seed))
                elif locked and not (dest/'test_results.json').exists():
                    if method!='siren' or means.is_complete(output,'test'):
                        jobs.append(dict(phase='evaluate',method=method,task=task,seed=seed))
    active_keys={job_key(v['job']) for v in active.values()}
    return [j for j in jobs if job_key(j) not in active_keys]


def eligible(card,job):
    budget=BUDGETS[job['phase']]
    cap=job.get('cap_gib',12. if job['phase']=='mean_extract' else budget['cap_gib'])
    return card['free_gib']>=cap+budget['headroom_gib']


def allocate(card,job,failed_cap=0.):
    tiers=(20.,12.) if job['phase']=='mean_extract' else (4.,8.)
    for cap in tiers:
        proposed=dict(job,cap_gib=cap)
        if cap>failed_cap and eligible(card,proposed):return proposed
    return None


def _admit(args,p):
    tiers=(12.,20.) if args.phase=='mean_extract' else (4.,8.)
    if args.cap_gib not in tiers:raise ValueError('Unregistered worker memory cap')
    deadline=time.monotonic()+30
    path=args.output/'workers'/f'{args.worker_id}.json'
    while not path.exists():
        if time.monotonic()>deadline:raise RuntimeError('Worker identity ledger was not created')
        time.sleep(.05)
    ledger=read(path);actual=process_inventory.process_identity(os.getpid())
    if ledger['identity']!=actual or ledger['protocol_sha256']!=sha(args.output/'protocol.json'):
        raise ValueError('Worker admission identity mismatch')
    card=next(c for c in common.gpu_inventory() if c['index']==args.gpu)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=ledger['gpu_uuid'] or card['uuid']!=ledger['gpu_uuid']:
        raise ValueError('Worker physical GPU changed')
    if not eligible(card,vars(args)):
        raise BlockingIOError('GPU headroom changed before admission')
    record=dict(ledger,physical_gpu=args.gpu,allocator_cap_gib=args.cap_gib,
        foreign_pids_at_admission=[pid for pid in card['pids'] if pid!=os.getpid()])
    write(args.output/'workers'/f'{args.worker_id}.admitted.json',record)
    import torch
    torch.cuda.init();total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(args.cap_gib*1024**3/total,0)
    torch.set_num_threads(8)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True);torch.use_deterministic_algorithms(True)


def worker(args):
    args.output=args.output.resolve();p=verify(args.output)
    try:
        _admit(args,p)
        if args.phase=='mean_extract':
            if args.split=='test':
                from scripts.hanguard.siren_same_backbone_training import verify_test_lock
                verify_test_lock(args.output)
            from scripts.hanguard.siren_same_backbone_features import extract_worker
            extract_worker(args.output,args.split,args.worker_id,'cuda')
        else:
            from scripts.hanguard import siren_same_backbone_training as train
            (train.fit if args.phase=='fit' else train.evaluate)(args.output,args.method,args.task,args.seed,'cuda')
        write(args.output/'workers'/f'{args.worker_id}.complete.json',dict(complete=True,updated_unix=time.time()))
    except BlockingIOError as error:
        write(args.output/'workers'/f'{args.worker_id}.deferred.json',dict(reason=str(error),updated_unix=time.time()))
        raise SystemExit(75)
    except BaseException as error:
        import torch
        if isinstance(error,torch.cuda.OutOfMemoryError):
            write(args.output/'workers'/f'{args.worker_id}.resource_insufficient.json',
                dict(reason=str(error),cap_gib=args.cap_gib,phase=args.phase,split=args.split,
                     original_microbatches_preserved=True,updated_unix=time.time()))
            raise SystemExit(76)
        write(args.output/'workers'/f'{args.worker_id}.failure.json',dict(error=repr(error),traceback=traceback.format_exc(),
            phase=args.phase,method=args.method,task=args.task,seed=args.seed,split=args.split,updated_unix=time.time()))
        raise


def launch(output,card,job):
    worker_id=f"w{time.time_ns()}_g{card['index']}"
    log_path=output/'workers'/f'{worker_id}.log';log=log_path.open('ab')
    command=[str(ROOT/'.venv-hanguard/bin/python'),str(Path(__file__).resolve()),'worker',
        '--output',str(output),'--worker-id',worker_id,'--gpu',str(card['index']),'--phase',job['phase']]
    for key in ('method','task','seed','split','cap_gib'):
        if key in job:command += ['--'+key.replace('_','-'),str(job[key])]
    environment=os.environ.copy();environment.update(CUDA_VISIBLE_DEVICES=card['uuid'],
        CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='8',MKL_NUM_THREADS='8',
        OPENBLAS_NUM_THREADS='8',PYTHONUNBUFFERED='1')
    process=subprocess.Popen(command,cwd=ROOT,env=environment,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    identity=None
    deadline=time.monotonic()+2
    while identity is None and process.poll() is None and time.monotonic()<deadline:
        identity=process_inventory.process_identity(process.pid)
        if identity is None:time.sleep(.02)
    if identity is None:raise RuntimeError('New comparison worker exited before identity registration')
    record=dict(identity=identity,protocol_sha256=sha(output/'protocol.json'),worker_id=worker_id,
        gpu=card['index'],gpu_uuid=card['uuid'],job=job,created_unix=time.time())
    write(output/'workers'/f'{worker_id}.json',record)
    return dict(process=process,log=log,log_path=str(log_path),worker_id=worker_id,job=job,identity=identity)


def run(output=DEFAULT_OUTPUT):
    from scripts.hanguard import siren_same_backbone_training as train
    from scripts.hanguard import siren_same_backbone_features as means
    output=Path(output).resolve();p=verify(output)
    lock=(output/'coordinator.lock').open('a+');fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={};deferred={};failed_caps={}
    try:
        # Never adopt or duplicate a still-live worker of an earlier coordinator.
        for path in (output/'workers').glob('*.json'):
            ledger=read(path)
            if not ledger.get('job') or not ledger.get('identity'):continue
            if ledger.get('identity') and same_process(ledger['identity']):
                raise RuntimeError('An existing exact worker is still alive; do not duplicate it')
            if path.with_name(path.stem+'.resource_insufficient.json').exists():
                key=job_key(ledger['job'])
                failed_caps[key]=max(failed_caps.get(key,0.),ledger['job'].get('cap_gib',0.))
        for split in ('train','validation'):means.prepare(output,split)
        while True:
            verify(output)
            for gpu,entry in list(active.items()):
                code=entry['process'].poll()
                if code is None:continue
                entry['log'].close();del active[gpu]
                if code not in (0,75,76):
                    state(output,'failed',failed_job=entry['job'],exit_code=code,log=entry['log_path'])
                    (output/'STOP').touch()
                    raise RuntimeError('Comparison worker failed: '+entry['log_path'])
                if code==75:deferred[job_key(entry['job'])]=time.time()+10
                if code==76:
                    key=job_key(entry['job'])
                    failed_caps[key]=max(failed_caps.get(key,0.),entry['job']['cap_gib'])
            train.lock_selections(output)
            report=status(output)
            if report['completed_heads']==6:
                result=train.summarize(output);state(output,'complete',formal_heads_completed=6,automatic_run=False)
                return result
            jobs=pending(output,active)
            cards=sorted(common.gpu_inventory(),key=lambda c:(bool(c['pids']),-c['free_gib'],c['utilization']))
            for card in cards:
                if card['index'] in active:continue
                chosen=None
                for job in jobs:
                    if deferred.get(job_key(job),0)>time.time():continue
                    proposed=allocate(card,job,failed_caps.get(job_key(job),0.))
                    if proposed is not None:chosen=proposed;break
                if chosen is None:continue
                active[card['index']]=launch(output,card,chosen)
                jobs=[j for j in jobs if job_key(j)!=job_key(chosen)]
            serial=[dict(gpu=g,worker_id=e['worker_id'],job=e['job'],identity=e['identity']) for g,e in active.items()]
            state(output,'running' if active else 'waiting_for_gpu',active_workers=serial,
                formal_heads_selected=report['selected_heads'],formal_heads_completed=report['completed_heads'],
                pending_jobs=jobs,gpu_inventory=cards,resource_failed_caps=failed_caps)
            time.sleep(p['poll_seconds'])
    finally:
        lock.close()


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('init','status','run','worker','summarize','verify'))
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT);p.add_argument('--parent',type=Path,default=DEFAULT_PARENT)
    p.add_argument('--worker-id');p.add_argument('--gpu',type=int)
    p.add_argument('--cap-gib',type=float)
    p.add_argument('--phase',choices=tuple(BUDGETS));p.add_argument('--method',choices=READOUT)
    p.add_argument('--task',choices=TASKS);p.add_argument('--seed',type=int,choices=SEEDS)
    p.add_argument('--split',choices=('train','validation','test'))
    return p


def main():
    a=parser().parse_args()
    if a.action=='init':result=initialize(a.output,a.parent);result={k:result[k] for k in ('schema','output','formal_heads')}
    elif a.action=='status':result=status(a.output)
    elif a.action=='run':result=run(a.output)
    elif a.action=='worker':return worker(a)
    elif a.action=='verify':verify(a.output);result=dict(verified=True)
    else:
        from scripts.hanguard.siren_same_backbone_training import summarize
        result=summarize(a.output)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
