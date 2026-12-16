"""Single-GPU TriDO training for cloth sequences and prepared NeDO datasets."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def source_key():
    files = [f for f in (*ROOT.glob('*.py'), *ROOT.glob('*.yaml'), *(ROOT / 'nedo').rglob('*.py'))
             if not f.name.startswith('.')]
    return digest({str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files})


def inputs(data):
    if data.sequence_root:
        files = sorted(Path(data.sequence_root).glob('*.npz'))
        if not files:
            raise FileNotFoundError(f'No sequences under {data.sequence_root}')
        def fingerprint(path):
            with path.open('rb') as handle:
                return hashlib.file_digest(handle, 'sha256').hexdigest()
        return digest([('sequence', f.name, fingerprint(f)) for f in files])
    files = sorted(Path(data.motion_root).glob('*.npz'))
    if not files:
        raise FileNotFoundError(f'No motions under {data.motion_root}')
    for root, names in [(data.hood_root, data.hood_garments), (data.ccraft_root, data.ccraft_garments)]:
        files.extend(Path(root) / 'nedo_garments' / (name + '.pt') for name in names)
    files.extend(sorted(Path(data.smpl_root).rglob('*.pkl')))
    return digest([(str(f), f.stat().st_size, f.stat().st_mtime_ns) for f in files])


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--data', type=Path, help='Prepared NeDO dataset directory')
    source.add_argument('--sequences', type=Path, help='Directory of independent cloth NPZ clips')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, default=Path.home()/'.cache'/'trido')
    parser.add_argument('--backend', choices=('auto','reference','fast'), default='auto')
    parser.add_argument('--steps', type=int, help='Truncate the 5000-step schedule for testing')
    parser.add_argument('--no-static-cache', action='store_true')
    args = parser.parse_args()
    if not __debug__:
        parser.error('Run with assertions enabled')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(key, '1')
    os.environ.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '4')
    import torch
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        parser.error('A CUDA GPU with native BF16 support is required')
    if not hasattr(torch.optim, 'Muon'):
        parser.error('Install a PyTorch build with Muon support')
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    accelerated = args.backend != 'reference'
    from importlib.metadata import version
    info = dict(device=props.name, capability=[props.major, props.minor], sms=props.multi_processor_count,
                python=sys.version, cuda=torch.version.cuda, torch=torch.__version__, triton=version('triton'),
                warp=version('warp-lang'), source=source_key(), backend='fast' if accelerated else 'reference')
    key = digest(info)
    cache = args.cache.expanduser().resolve()/key
    cache.mkdir(parents=True, exist_ok=True, mode=0o700)
    if cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077:
        raise PermissionError(f'Expected a private cache directory: {cache}')
    for var in ('TORCHINDUCTOR_CACHE_DIR','TRITON_CACHE_DIR','WARP_CACHE_PATH','CUDA_CACHE_PATH'):
        os.environ[var] = str(cache/var)
    from nedo.train import load_train_config, train
    from validate import check_ops
    from exposure import Exposure
    cfg = load_train_config(ROOT/'train.yaml', data_root=args.data)
    if args.sequences is not None:
        from dataclasses import replace
        cfg = replace(cfg, data=replace(cfg.data, sequence_root=str(args.sequences.resolve())))
    if (cfg.train.pool_size, cfg.train.batch_size) != (Exposure.size, Exposure.batch_size):
        parser.error('Pool and batch sizes must match replay quotas')
    if args.steps is not None and not 1 <= args.steps <= cfg.train.steps:
        parser.error('Invalid number of steps')
    artifacts = dict(source=info['source'], inputs=inputs(cfg.data))
    static = None
    if accelerated and not args.no_static_cache:
        static = cache / artifacts['inputs']
        static.mkdir(mode=0o700, exist_ok=True)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    info.update(cache=key, previous_success=(cache/'ready').exists(), inputs=artifacts['inputs'])
    if accelerated and not info['previous_success']:
        try:
            info['checks'] = check_ops()
        except (AssertionError, RuntimeError) as error:
            if args.backend != 'auto' or isinstance(error, torch.AcceleratorError):
                raise
            info.update(backend='reference', fallback_reason=str(error))
            accelerated = False
    (out/'run.json').write_text(json.dumps(info, indent=2))
    print(json.dumps(info), flush=True)
    print(json.dumps(dict(phase='setup',seconds=time.monotonic()-start)), flush=True)
    train(cfg, out, steps=args.steps, accelerated=accelerated, artifacts=artifacts,
          static=static if accelerated else None)
    torch.cuda.synchronize()
    if 'fallback_reason' not in info and not (out/'PAUSE').exists():
        (cache/'ready').touch()
    print(json.dumps(dict(through_sync=time.monotonic()-start)), flush=True)


if __name__ == '__main__':
    main()
