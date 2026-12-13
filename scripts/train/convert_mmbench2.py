"""Convert released MMBench2 Dreamer 4 checkpoints to a stable-worldmodel checkpoint.

Downloads ``<variant>/tokenizer.pt`` and ``<variant>/dynamics.pt`` from
https://huggingface.co/nicklashansen/mmbench2-models (MIT; ~350M parameters,
224x224 RGB, 16-dim actions in [-1, 1]) unless local files are given, then
writes ``$STABLEWM_HOME/checkpoints/<run_name>/{weights.pt,config.json}``,
loadable with ``swm.wm.utils.load_pretrained('<run_name>')``::

    python scripts/train/convert_mmbench2.py --variant combined
    python scripts/train/convert_mmbench2.py \
        --tokenizer path/to/tokenizer.pt --dynamics path/to/dynamics.pt \
        --run-name mmbench2_local

The released models were trained on MMBench2 tasks: their action layout and
[-1, 1] range are those of MMBench2's environments, not of this repo's.
"""

import argparse

from stable_worldmodel.wm.dreamer4 import load_mmbench2
from stable_worldmodel.wm.utils import save_pretrained

REPO_ID = 'nicklashansen/mmbench2-models'
VARIANTS = ('base', 'coverage_aware', 'combined')


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('--variant', choices=VARIANTS, default='combined')
    p.add_argument('--tokenizer', help='local tokenizer.pt (skips download)')
    p.add_argument('--dynamics', help='local dynamics.pt (skips download)')
    p.add_argument('--run-name', help='default: mmbench2_<variant>')
    p.add_argument(
        '--sampling-steps',
        type=int,
        default=4,
        help='denoising steps per imagined frame (upstream planner: 8)',
    )
    args = p.parse_args()

    if bool(args.tokenizer) != bool(args.dynamics):
        p.error('give both --tokenizer and --dynamics, or neither')
    if args.tokenizer:
        tok_path, dyn_path = args.tokenizer, args.dynamics
    else:
        from huggingface_hub import hf_hub_download

        tok_path, dyn_path = (
            hf_hub_download(REPO_ID, f'{args.variant}/{name}')
            for name in ('tokenizer.pt', 'dynamics.pt')
        )

    model, cfg = load_mmbench2(
        tok_path, dyn_path, sampling_steps=args.sampling_steps
    )
    run_name = args.run_name or f'mmbench2_{args.variant}'
    save_pretrained(
        model, run_name=run_name, config=cfg, filename='weights.pt'
    )
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f'Saved {n:.0f}M-parameter Dreamer4 to checkpoints/{run_name}/')


if __name__ == '__main__':
    main()
