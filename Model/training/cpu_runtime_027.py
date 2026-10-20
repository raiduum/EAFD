"""Explicit PyTorch CPU threading for a future whole-ROI loader configuration.

This helper does not launch training or choose a GPU. Call configure_main_runtime
before constructing a loader; pass dataloader_kwargs to that loader. The default
8 workers x 4 worker intra-op threads is a per-rank configuration, not a promise
of 32 occupied physical cores. Intra-op limits do not parallelize Python/Pillow
serial loops. Existing native libraries may have initialized their own pools
before environment changes; only torch.get_num_threads is verified here.
"""
from dataclasses import asdict, dataclass
from functools import partial
import json
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import get_worker_info

SCHEMA = 'explicit_cpu_runtime_031_spawn_bounded_prefetch_v1'
# An allowlist only: never collect arbitrary environment variables or credentials.
CPU_ENV_KEYS = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_DYNAMIC', 'MKL_DYNAMIC')
_THREAD_LIMIT_KEYS = CPU_ENV_KEYS[:5]
_APPLIED_REQUEST = None


@dataclass(frozen=True)
class CPURuntimeConfig027:
    workers_per_rank: int = 8
    worker_intraop_threads: int = 4
    main_intraop_threads: int = 4  # Explicitly choose 4,16 or64; worker threads are explicit4 or16.
    batch_size_per_rank: int = 4
    accumulation_steps: int = 1
    prefetch_factor: int = 1

    def __post_init__(self):
        for name in ('workers_per_rank', 'worker_intraop_threads', 'main_intraop_threads'):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(name + ' must be a positive integer')
        if self.worker_intraop_threads not in (4, 8, 16, 64) or self.main_intraop_threads not in (4, 8, 16, 64):
            raise ValueError('Explicit bounded main/worker intra-op4,8,16 or64 required')
        if self.workers_per_rank not in (4, 8, 16):
            raise ValueError('Bounded031 allows4,8 or16 workers per rank')
        if (type(self.batch_size_per_rank) is not int or self.batch_size_per_rank not in (4, 8)
                or type(self.accumulation_steps) is not int or self.accumulation_steps != 1
                or type(self.prefetch_factor) is not int or self.prefetch_factor not in (1, 2)):
            raise ValueError('This helper preserves real batch4 or8, accumulation1, bounded prefetch1 or2')


def cpu_runtime_snapshot(*, role, worker_id=None):
    """Record effective PyTorch limits and allowlisted CPU env, not utilization."""
    if role not in ('main', 'worker'):
        raise ValueError('explicit main or worker role required')
    return dict(schema=SCHEMA, role=role, pid=os.getpid(), parent_pid=os.getppid(),
        worker_id=worker_id, torch_version=str(torch.__version__),
        multiprocessing_start_method=multiprocessing.get_start_method(allow_none=True),
        torch_intraop_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        cpu_environment={key: os.environ.get(key) for key in CPU_ENV_KEYS},
        own_cgroup=Path('/proc/self/cgroup').read_text() if sys.platform.startswith('linux') else None,
        CPU_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None,
        applied_request=_APPLIED_REQUEST,
        affinity_modified_by_helper=False, physical_core_allocation_promised=False,
        active_thread_utilization_measured=False, native_library_thread_pools_verified=False,
        python_or_pillow_serial_operations_parallelized_by_helper=False)


def _apply_intraop_limit(threads):
    # These are desired native-library limits. Runtime changes may not affect
    # libraries that initialized earlier. Do not claim they verify native pools.
    for key in _THREAD_LIMIT_KEYS:
        os.environ[key] = str(threads)
    os.environ['OMP_DYNAMIC'] = 'FALSE'
    os.environ['MKL_DYNAMIC'] = 'FALSE'
    torch.set_num_threads(threads)
    if torch.get_num_threads() != threads:
        raise RuntimeError('Effective PyTorch intra-op thread limit differs')


def configure_main_runtime(config: CPURuntimeConfig027):
    """Apply to this main process before worker creation; never changes affinity."""
    global _APPLIED_REQUEST
    if not isinstance(config, CPURuntimeConfig027):
        raise TypeError('CPURuntimeConfig027 required')
    if get_worker_info() is not None:
        raise RuntimeError('configure_main_runtime must run in the loader parent')
    _apply_intraop_limit(config.main_intraop_threads)
    _APPLIED_REQUEST = asdict(config)
    return cpu_runtime_snapshot(role='main')


def _write_worker_report(directory, report):
    path = Path(directory) / ('worker_%03d_pid_%d.json' % (report['worker_id'], report['pid']))
    with path.open('x') as f:
        json.dump(report, f, indent=2); f.write('\n'); f.flush(); os.fsync(f.fileno())


def initialize_loader_worker(worker_id, *, config: CPURuntimeConfig027, report_directory=None):
    """Top-level callable, wrapped by functools.partial; spawn-picklable.

    PyTorch creates a worker with its initial thread limit before calling this
    function. We explicitly set and verify the requested worker intra-op limit.
    """
    global _APPLIED_REQUEST
    if not isinstance(config, CPURuntimeConfig027):
        raise TypeError('CPURuntimeConfig027 required')
    info = get_worker_info()
    if info is None or info.id != worker_id or info.num_workers != config.workers_per_rank:
        raise RuntimeError('Expected DataLoader worker identity/count required')
    if multiprocessing.get_start_method(allow_none=True) != 'spawn':
        raise RuntimeError('Threadsafe027 workers require explicit spawn')
    _apply_intraop_limit(config.worker_intraop_threads)
    _APPLIED_REQUEST = asdict(config)
    report = cpu_runtime_snapshot(role='worker', worker_id=worker_id)
    report['loader_worker_count'] = info.num_workers
    if report_directory is not None:
        _write_worker_report(report_directory, report)


def make_worker_init_fn(config: CPURuntimeConfig027, *, report_directory=None):
    if not isinstance(config, CPURuntimeConfig027):
        raise TypeError('CPURuntimeConfig027 required')
    if report_directory is not None:
        directory = Path(report_directory).resolve()
        if not directory.is_dir():
            raise ValueError('Caller must create its own worker report directory first')
        report_directory = str(directory)
    return partial(initialize_loader_worker, config=config, report_directory=report_directory)


def dataloader_kwargs(config: CPURuntimeConfig027, *, report_directory=None,
                      multiprocessing_context: Optional[str] = 'spawn'):
    """Reusable kwargs; caller owns dataset, sampler, collation, timeout and seed.

    This release only accepts explicit spawn; fork is rejected because actual
    multiworker/thread4 QA stalled under the earlier fork release. GPU pinning/prefetch-stream tuning is out
    of scope, and accumulation remains a trainer setting to verify separately.
    """
    if not isinstance(config, CPURuntimeConfig027):
        raise TypeError('CPURuntimeConfig027 required')
    result = dict(batch_size=config.batch_size_per_rank, num_workers=config.workers_per_rank,
        prefetch_factor=config.prefetch_factor,
        worker_init_fn=make_worker_init_fn(config, report_directory=report_directory))
    if multiprocessing_context != 'spawn':
        raise ValueError('Threadsafe027 requires explicit spawn context')
    result['multiprocessing_context'] = multiprocessing_context
    return result


def bootstrap_spawn_import_paths(current_package, frozen_package):
    """Make frozen store classes importable BEFORE dataset unpickle in spawned workers.

    Call in the parent before constructing DataLoader. worker_init_fn runs after
    dataset unpickling, so it is deliberately not used for this bootstrap.
    Existing unrelated search paths are preserved but are not printed.
    """
    paths = [str(Path(current_package).resolve()), str(Path(frozen_package).resolve())]
    if any(not Path(path).is_dir() for path in paths):
        raise ValueError('Existing current and frozen package directories required')
    sys.path[:] = paths + [path for path in sys.path if path not in paths]
    prior = os.environ.get('PYTHONPATH', '').split(os.pathsep)
    os.environ['PYTHONPATH'] = os.pathsep.join(paths + [path for path in prior if path and path not in paths])
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    sys.dont_write_bytecode = True
    return dict(schema='spawn_store_import_bootstrap_027_v1', current_package=paths[0],
        frozen_package=paths[1], dataset_unpickle_paths_installed_in_parent=True,
        sys_path_and_pythonpath_updated=True, no_module_import_or_dataset_copy_performed=True)
