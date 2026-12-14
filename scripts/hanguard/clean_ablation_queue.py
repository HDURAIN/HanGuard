"""Process identities, GPU admission checks and atomic metadata for HanGuard."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f'{path.name}.{os.getpid()}.{time.time_ns()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def process_identity(pid):
    directory = Path('/proc') / str(int(pid))
    stat = (directory / 'stat').read_text()
    fields = stat[stat.rfind(')') + 2:].split()
    raw = (directory / 'cmdline').read_bytes()
    argv = [value.decode('utf-8', errors='replace') for value in raw.split(b'\0') if value]
    if not argv:
        raise ValueError('Process command is unavailable')
    return dict(pid=int(pid), uid=directory.stat().st_uid, start_time_ticks=int(fields[19]),
        command_sha256=hashlib.sha256(raw).hexdigest(), argv=argv, cwd=str((directory / 'cwd').resolve()))


def gpu_inventory():
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                          '--format=csv,noheader,nounits'], check=True, text=True,
                         capture_output=True, timeout=10)
    apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                           '--format=csv,noheader,nounits'], check=True, text=True,
                          capture_output=True, timeout=10)
    result = []
    for line in gpu.stdout.splitlines():
        index, uuid, free = [value.strip() for value in line.split(',')]
        result.append(dict(index=int(index), uuid=uuid, free_gib=float(free) / 1024, pids=[]))
    by_uuid = {gpu['uuid']: gpu for gpu in result}
    for line in apps.stdout.splitlines():
        uuid, pid = [value.strip() for value in line.split(',')]
        if uuid not in by_uuid:
            raise ValueError('Compute process belongs to an unrecognized GPU UUID')
        by_uuid[uuid]['pids'].append(int(pid))
    return result


def same_process(expected, actual):
    return all(expected.get(k) == actual.get(k) for k in
               ('pid', 'uid', 'start_time_ticks', 'command_sha256', 'argv', 'cwd'))


def empty_cards(cards, allowed, minimum_free_gib):
    """Compute process presence blocks admission even at zero utilization."""
    return [row['index'] for row in cards if row['index'] in allowed and
            not row['pids'] and row['free_gib'] >= minimum_free_gib]
