"""Script to evaluate a World Model using MPC on a dataset of episodes."""

import os

os.environ['MUJOCO_GL'] = 'egl'

import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms

import stable_worldmodel as swm
from stable_worldmodel.data import ZScoreScaler
from stable_worldmodel.wm.lewm_gcbc import LeWMGCBC


def candidate_bounds(cfg, dataset, process):
    """++clip_candidates=true: clamp CEM candidates to the dataset's action
    range (normalized, tiled over the action block) before scoring, so the
    world model only scores plans the env would execute as planned."""
    if not cfg.get('clip_candidates', False):
        return None
    raw = np.asarray(dataset.get_col_data('action'), dtype=np.float64)
    raw = raw[~np.isnan(raw).any(axis=1)]
    block = cfg.plan_config.action_block
    return tuple(
        torch.tensor(
            np.tile(process['action'].transform(b[None]).reshape(-1), block),
            dtype=torch.float32,
        )
        for b in (raw.min(0), raw.max(0))
    )


def make_policy(cfg, model, process, transform, action_bounds=None):
    """Use native BC execution or CEM, optionally initialized by a BC prior."""
    mode = cfg.get('policy_mode', 'cem')
    if mode not in ('bc', 'cem'):
        raise ValueError('policy_mode must be bc or cem')
    prior = model if isinstance(model, LeWMGCBC) else None
    # Multi-view models keep a frame history for every view.
    history_keys = tuple(getattr(model, 'views', None) or ('pixels',))
    if prior is not None:
        if prior.action_block != cfg.plan_config.action_block:
            raise ValueError('Prior action_block must match planning config')
        process = {
            key: ZScoreScaler(**stats)
            for key, stats in prior.normalization.items()
        }
        process.update(
            {f'goal_{k}': v for k, v in list(process.items()) if k != 'action'}
        )
        model = prior.world_model
        history_keys = tuple(
            getattr(model, 'state_columns', ()) or ('pixels',)
        )
    if mode == 'bc':
        if prior is None:
            raise ValueError('BC evaluation requires a LeWMGCBC checkpoint')
        return swm.policy.FeedForwardPolicy(
            prior,
            process=process,
            transform=transform,
            action_chunk_size=prior.action_block,
            history_keys=history_keys,
            clip_actions=True,
        )
    objective = hydra.utils.instantiate(cfg.objective)
    cost = swm.planning.ShootingCostEvaluator(
        model, objective, prior=prior, action_bounds=action_bounds
    )
    solver = hydra.utils.instantiate(cfg.solver, cost=cost)
    return swm.policy.WorldModelPolicy(
        solver=solver,
        config=swm.PlanConfig(**cfg.plan_config),
        process=process,
        transform=transform,
        history_keys=history_keys,
    )


def img_transform(cfg, dtype=torch.float32):
    transform = transforms.Compose(
        [
            transforms.ToImage(),
            transforms.ToDtype(dtype, scale=True),
            transforms.Normalize(**spt.data.dataset_stats.ImageNet),
            transforms.Resize(size=cfg.eval.img_size),
        ]
    )
    return transform


def episode_col(dataset):
    """Name of the episode-index column, robust across dataset formats.

    HDF5 lists every column (including index columns) in ``column_names``,
    but the Lance reader deliberately excludes its index columns
    (``episode_idx``/``step_idx``) from ``column_names`` and only exposes
    them via ``_schema_names``. Consult both so ``episode_idx`` is found
    regardless of format.
    """
    names = set(dataset.column_names)
    names |= set(getattr(dataset, '_schema_names', ()))
    return 'episode_idx' if 'episode_idx' in names else 'ep_idx'


def get_dataset(cfg, dataset_name):
    dataset = swm.data.load_dataset(
        dataset_name,
        cache_dir=cfg.get('cache_dir', None),
        keys_to_cache=list(cfg.dataset.keys_to_cache),
    )
    return dataset


def evaluation_kwargs(cfg, dataset):
    """Select native World.evaluate inputs for reset or dataset evaluation."""
    source = cfg.eval.get('source', 'dataset')
    if source == 'env':
        options = OmegaConf.to_container(cfg.eval.get('env_options', {}))
        if cfg.world.get('expert_checkpoint') is not None:
            options['start_from_beginning'] = bool(
                cfg.eval.get('start_from_beginning', False)
            )
        return {
            'episodes': cfg.eval.num_eval,
            'seed': cfg.seed,
            'options': options,
        }
    if source != 'dataset':
        raise ValueError(f'Unknown evaluation source: {source!r}')
    col_name = episode_col(dataset)
    print('[eval] reading episode indices...', flush=True)
    episode_idx = dataset.get_col_data(col_name)
    print('[eval] reading step indices...', flush=True)
    step_idx = dataset.get_col_data('step_idx')
    print('[eval] computing valid starting points...', flush=True)
    episodes, row_episode = np.unique(episode_idx, return_inverse=True)
    last_step = np.full(len(episodes), -1, dtype=step_idx.dtype)
    np.maximum.at(last_step, row_episode, step_idx)
    valid_mask = (
        step_idx <= last_step[row_episode] - cfg.eval.goal_offset_steps
    )
    valid_indices = np.nonzero(valid_mask)[0]
    print(valid_mask.sum(), 'valid starting points found for evaluation.')

    g = np.random.default_rng(cfg.seed)
    random_episode_indices = g.choice(
        len(valid_indices), size=cfg.eval.num_eval, replace=False
    )

    # sort increasingly to avoid issues with HDF5Dataset indexing
    random_episode_indices = np.sort(valid_indices[random_episode_indices])

    print(random_episode_indices)

    # Index the full index columns directly: the Lance reader excludes
    # index columns (episode_idx/step_idx) from get_row_data, but get_col_data
    # exposes them (and both are already cached from the checks above).
    eval_episodes = episode_idx[random_episode_indices]
    eval_start_idx = step_idx[random_episode_indices]

    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError(
            'Not enough episodes with sufficient length for evaluation.'
        )

    return {
        'dataset': dataset,
        'start_steps': eval_start_idx.tolist(),
        'goal_offset': cfg.eval.goal_offset_steps,
        'eval_budget': cfg.eval.eval_budget,
        'episodes_idx': eval_episodes.tolist(),
        'callables': OmegaConf.to_container(
            cfg.eval.get('callables'), resolve=True
        ),
    }


def log_eval_to_wandb(cfg, metrics, results_file, eval_time):
    """Copy an eval's results to wandb (``eval_wandb.enabled``), so they can be read
    without access to the cluster's filesystem. Never fails the eval: any wandb error
    (no network, no login) is printed and the results stay only in ``results_file``.

    One run per eval cell, named after the results dir (e.g. <model>_ep10_g10), with
    the scalar metrics and the per-episode lists in the summary and the results file
    uploaded as is (it holds the config and metrics that the analysis scripts parse).
    """
    wcfg = cfg.get('eval_wandb') or {}
    if not wcfg.get('enabled', False):
        return
    try:
        import wandb

        name = Path(str(cfg.subdir)).name if cfg.get('subdir') else None
        try:
            config = OmegaConf.to_container(cfg, resolve=True)
        except Exception:  # noqa: BLE001 - unresolvable interpolations
            config = OmegaConf.to_container(cfg, resolve=False)
        run = wandb.init(
            entity=wcfg.get('entity'),
            project=wcfg.get('project', 'stable-wm-eval'),
            name=name,
            group=wcfg.get('group') or Path(str(cfg.policy)).parent.name,
            job_type='eval',
            tags=[f'h{cfg.plan_config.horizon}'],
            config=config,
            dir=os.environ.get('SLURM_TMPDIR') or str(results_file.parent),
            settings=wandb.Settings(init_timeout=float(wcfg.get('init_timeout', 120))),
        )
        # One history point: wandb only draws charts from logged history, not the summary.
        run.log({k: np.asarray(v).item() for k, v in metrics.items() if np.ndim(v) == 0})
        for key, value in metrics.items():
            value = np.asarray(value)
            run.summary[key] = value.item() if value.ndim == 0 else value.tolist()
        run.summary['evaluation_time'] = eval_time
        run.summary['slurm_job_id'] = os.environ.get('SLURM_JOB_ID')
        run.summary['results_path'] = str(results_file)
        run.save(str(results_file), base_path=str(results_file.parent), policy='now')
        run.finish()
        print(f'[eval] results logged to wandb: {run.url}', flush=True)
    except Exception as e:  # noqa: BLE001 - wandb must never fail the eval
        print(f'[eval] wandb logging failed ({type(e).__name__}: {e}); results only in {results_file}', flush=True)


@hydra.main(version_base=None, config_path='./config', config_name='pusht')
def run(cfg: DictConfig):
    """Run evaluation of dinowm vs random policy."""
    assert (
        cfg.plan_config.horizon * cfg.plan_config.action_block
        <= cfg.eval.eval_budget
    ), 'Planning horizon must be smaller than or equal to eval_budget'

    # Dataset goals do not need PPO expert rollouts.
    if (
        cfg.eval.get('source', 'dataset') == 'dataset'
        and 'expert_checkpoint' in cfg.world
    ):
        cfg.world.expert_checkpoint = None

    # create world environment
    if cfg.world.get('max_episode_steps') is None:
        cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    image_size = cfg.eval.get('img_size', 224)
    world = swm.World(**cfg.world, image_shape=(image_size, image_size))

    # create the transform
    img_dtype = torch.bfloat16 if cfg.get('bf16', False) else torch.float32
    transform = {
        key: img_transform(cfg, img_dtype)
        for key in cfg.eval.get('image_keys', ['pixels', 'goal'])
    }

    dataset = get_dataset(cfg, cfg.eval.dataset_name)
    stats_dataset = dataset  # get_dataset(cfg, cfg.dataset.stats)

    process = {}
    for col in cfg.dataset.keys_to_cache:
        if col in ['pixels']:
            continue
        processor = preprocessing.StandardScaler()
        col_data = stats_dataset.get_col_data(col)
        col_data = col_data[~np.isnan(col_data).any(axis=1)]
        processor.fit(col_data)
        process[col] = processor

        if col != 'action':
            process[f'goal_{col}'] = process[col]

    # -- run evaluation
    policy = cfg.get('policy', 'random')

    if policy != 'random':
        print('[eval] loading model checkpoint...', flush=True)
        model = swm.wm.utils.load_pretrained(cfg.get('bc_prior') or cfg.policy)
        print('[eval] moving model to planning device...', flush=True)
        if cfg.get('bf16', False):
            model = model.to(torch.bfloat16)
        model = model.to(cfg.solver.get('device', 'cuda'))
        model = model.eval()
        model.requires_grad_(False)
        model.interpolate_pos_encoding = True
        dynamics = model.world_model if isinstance(model, LeWMGCBC) else model
        if cfg.get('compile', False):
            encoder_attr = (
                'backbone' if hasattr(dynamics, 'backbone') else 'encoder'
            )
            setattr(
                dynamics,
                encoder_attr,
                torch.compile(getattr(dynamics, encoder_attr)),
            )
            dynamics.predictor = torch.compile(dynamics.predictor)
        # Multi-view models: every view and its goal get the image transform.
        for view in getattr(dynamics, 'views', None) or []:
            for key in (view, 'goal' if view == 'pixels' else f'goal_{view}'):
                transform.setdefault(key, img_transform(cfg, img_dtype))
        policy = make_policy(
            cfg,
            model,
            process,
            transform,
            candidate_bounds(cfg, dataset, process),
        )

    else:
        policy = swm.policy.RandomPolicy()

    results_path = (
        Path(
            swm.data.utils.get_cache_dir(sub_folder='checkpoints'), cfg.policy
        ).parent
        if cfg.policy != 'random'
        else Path(__file__).parent
    )

    if cfg.get('subdir'):
        results_path = results_path / 'evals' / cfg.subdir

    print('[eval] selecting evaluation starts and goals...', flush=True)
    eval_kwargs = evaluation_kwargs(cfg, dataset)
    if eval_kwargs.get('episodes') == world.num_envs:
        # Each env runs once; avoid generating expert goals for unused resets.
        eval_kwargs['reset_mode'] = 'wait'

    world.set_policy(policy)

    results_path.mkdir(parents=True, exist_ok=True)
    # ++save_videos=false skips the per-episode mp4s (100 files per eval).
    video_path = results_path if cfg.get('save_videos', True) else None
    if video_path:
        print(
            f'[eval] saving videos to {results_path.resolve()} '
            '(videos follow the seed order in the results)'
        )

    autocast_ctx = torch.autocast(
        device_type='cuda',
        dtype=torch.bfloat16,
        enabled=cfg.get('bf16', False),
    )

    if cfg.get('compile', False):
        print('Warming up compiled model...')
        warmup_autocast_ctx = torch.autocast(
            device_type='cuda',
            dtype=torch.bfloat16,
            enabled=cfg.get('bf16', False),
        )
        with warmup_autocast_ctx:
            warmup_kwargs = dict(eval_kwargs)
            if 'episodes' in warmup_kwargs:
                warmup_kwargs['episodes'] = world.num_envs
            world.evaluate(**warmup_kwargs, video=video_path)
        print('Warmup done.')

    print('[eval] starting evaluation...', flush=True)
    start_time = time.time()
    with autocast_ctx:
        metrics = world.evaluate(**eval_kwargs, video=video_path)
    end_time = time.time()

    world.close()
    print(metrics)
    if video_path:
        print(f'[eval] videos saved to {results_path.resolve()}')

    results_path = results_path / cfg.output.filename
    results_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open('a') as f:
        f.write('\n')  # separate from previous runs

        f.write('==== CONFIG ====\n')
        f.write(OmegaConf.to_yaml(cfg))
        f.write('\n')

        f.write('==== RESULTS ====\n')
        f.write(f'metrics: {metrics}\n')
        f.write(f'evaluation_time: {end_time - start_time} seconds\n')

    log_eval_to_wandb(cfg, metrics, results_path, end_time - start_time)


if __name__ == '__main__':
    run()
