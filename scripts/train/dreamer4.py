"""Train a Dreamer 4 world model (port of the MMBench2 recipe) in two stages.

Stage 1 trains the MAE video tokenizer::

    python scripts/train/dreamer4.py --config-name dreamer4_tokenizer \
        output_model_name=dreamer4_tok_pusht

Stage 2 trains the shortcut-forcing dynamics on the frozen tokenizer::

    python scripts/train/dreamer4.py \
        tokenizer_ckpt=dreamer4_tok_pusht/weights_step_100000.pt

For the objective comparison with LeWM, ``dreamer4_lewm_tokenizer`` /
``dreamer4_lewm`` reuse the LeWM baseline's data, clips, optimizer, schedule
and sizes (cluster launcher: ``slurm_scripts/submit_dreamer4_lewm_cluv.sh``).

``tokenizer_ckpt`` resolves like ``load_pretrained`` (relative to
``$STABLEWM_HOME/checkpoints``). Stage 2 copies the tokenizer's config into
``model.tokenizer``, so its ``config.json`` and weights hold the whole world
model and ``load_pretrained`` / ``scripts/plan/eval_wm.py`` use it directly.
"""

import logging
import os
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict
from stable_pretraining import data as dt

import stable_worldmodel as swm
from stable_worldmodel.data import column_normalizer
from stable_worldmodel.wm.dreamer4 import (
    EmaRms,
    shortcut_forcing_loss,
    tokenizer_loss,
)
from stable_worldmodel.wm.utils import _resolve, save_pretrained

logger = logging.getLogger(__name__)


class OfflineWandbManager(spt.Manager):
    """Skip spt's reload of a previous offline W&B run when there is none."""

    def init_and_sync_wandb(self):
        import wandb

        if (
            wandb.run is not None
            and wandb.run.offline
            and self._wandb_previous_dir() is None
        ):
            return
        super().init_and_sync_wandb()


class SaveCkptCallback(Callback):
    """Export weights like LeWM's trainer.

    ``weights_epoch_N.pt`` every ``epoch_interval`` epochs, ``weights_step_N.pt``
    every ``step_interval`` batches (if set), and the final weights when
    training ends off-interval.
    """

    def __init__(self, run_name, cfg, epoch_interval=1, step_interval=None):
        super().__init__()
        self.run_name = run_name
        self.cfg = cfg
        self.epoch_interval = epoch_interval
        self.step_interval = step_interval
        self._saved_epoch = None

    def _save(self, pl_module, filename):
        save_pretrained(
            pl_module.model,
            run_name=self.run_name,
            config=self.cfg,
            filename=filename,
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, idx):
        step = trainer.fit_loop.total_batch_idx + 1
        if (
            self.step_interval
            and trainer.is_global_zero
            and step % self.step_interval == 0
        ):
            self._save(pl_module, f'weights_step_{step}.pt')

    def on_train_epoch_end(self, trainer, pl_module):
        epoch = trainer.current_epoch + 1
        if trainer.is_global_zero and epoch % self.epoch_interval == 0:
            self._saved_epoch = epoch
            self._save(pl_module, f'weights_epoch_{epoch}.pt')

    def on_train_end(self, trainer, pl_module):
        # current_epoch counts finished epochs, plus one if stopped mid-epoch
        epoch = max(trainer.current_epoch, 1)
        if trainer.is_global_zero and self._saved_epoch != epoch:
            self._saved_epoch = epoch
            self._save(pl_module, f'weights_epoch_{epoch}.pt')


def tokenizer_forward(self, batch, stage, cfg):
    """Stage 1: MAE reconstruction of every frame in the clip."""
    frames = self.model.to_unit(batch['pixels'])
    training = stage in ('fit', 'train')
    loss, aux = tokenizer_loss(
        self.model,
        frames,
        rms_mse=self.rms_mse if training else None,
        lpips_fn=getattr(self, 'lpips_fn', None),
        lpips_weight=cfg.loss.lpips.weight,
        lpips_frac=cfg.loss.lpips.frac,
        rms_lp=self.rms_lp if training else None,
    )
    batch['loss'] = loss
    self.log_dict(
        {f'{stage}/{k}': v for k, v in {'loss': loss.detach(), **aux}.items()},
        on_step=True,
        sync_dist=True,
    )
    return batch


def dynamics_forward(self, batch, stage, cfg):
    """Stage 2: shortcut forcing on frozen tokenizer latents."""
    model = self.model
    with torch.no_grad():
        # clip encoded jointly (causal tokenizer), as upstream's trainer does
        z1 = model.encode_frames(batch['pixels'], independent=False)
    actions, act_mask = model.led_to_actions(batch['action'])

    B = z1.shape[0]
    B_self = max(0, min(B - 1, round(cfg.loss.self_fraction * B)))
    training = stage in ('fit', 'train')
    loss, aux = shortcut_forcing_loss(
        model.dynamics,
        z1=z1,
        actions=actions,
        act_mask=act_mask,
        B_self=B_self,
        step=self.global_step,
        bootstrap_start=cfg.loss.bootstrap_start,
        reward_head=model.reward_head,
        rewards=batch.get('reward'),
        reward_weight=cfg.loss.reward.weight,
        policy_head=model.policy_head,
        bc_weight=cfg.loss.bc.weight,
        rms_flow=self.rms_flow if training else None,
        rms_rew=self.rms_rew if training else None,
        rms_bc=self.rms_bc if training else None,
    )
    if training and self.trainer.world_size > 1:
        # as upstream: average the running RMS over ranks after each update
        for rms in (self.rms_flow, self.rms_rew, self.rms_bc):
            rms.sync(self.trainer.world_size)
    batch['loss'] = loss
    self.log_dict(
        {f'{stage}/{k}': v for k, v in {'loss': loss.detach(), **aux}.items()},
        on_step=True,
        sync_dist=True,
    )
    return batch


def load_tokenizer(cfg):
    """Put the stage-1 tokenizer's config in ``cfg.model.tokenizer``; return its weights."""
    if not cfg.get('tokenizer_ckpt'):
        raise ValueError(
            'stage 2 needs tokenizer_ckpt=<run>/weights_step_N.pt'
        )
    cache = swm.data.utils.get_cache_dir(sub_folder='checkpoints')
    path, tok_cfg = _resolve(cfg.tokenizer_ckpt, cache)
    with open_dict(cfg):
        cfg.model.tokenizer = OmegaConf.create(tok_cfg)
        # the tokenizer is frozen: no masking, no dropout
        cfg.model.tokenizer.mae_p_min = 0.0
        cfg.model.tokenizer.mae_p_max = 0.0
        cfg.model.tokenizer.dropout = 0.0
    logger.info(f'Tokenizer from {path}')
    return torch.load(path, map_location='cpu')


@hydra.main(version_base=None, config_path='./config', config_name='dreamer4')
def run(cfg):
    if cfg.stage not in ('tokenizer', 'dynamics'):
        raise ValueError("stage must be 'tokenizer' or 'dynamics'")
    pl.seed_everything(cfg.seed)

    #########################
    ##       dataset       ##
    #########################

    keys = list(cfg.data.dataset.keys_to_load)
    needed = ['pixels'] + (['action'] if cfg.stage == 'dynamics' else [])
    if cfg.stage == 'dynamics' and cfg.loss.reward.weight > 0:
        needed.append('reward')
    with open_dict(cfg):
        cfg.data.dataset.keys_to_load = [k for k in keys if k in needed]
        cfg.data.dataset.keys_to_cache = [
            k for k in cfg.data.dataset.get('keys_to_cache', []) if k in needed
        ]

    dataset_cfg = OmegaConf.to_container(cfg.data.dataset, resolve=True)
    dataset_name = dataset_cfg.pop('name')
    cache_dir = dataset_cfg.pop('cache_dir', None) or os.environ.get(
        'LOCAL_DATASET_DIR'
    )
    dataset = swm.data.load_dataset(
        dataset_name, transform=None, cache_dir=cache_dir, **dataset_cfg
    )

    # uint8 frames at the tokenizer's resolution; [0, 1] in the forward
    transforms = [
        dt.transforms.Compose(
            dt.transforms.ToImage(
                dtype=torch.uint8, source='pixels', target='pixels'
            ),
            dt.transforms.Resize(
                cfg.img_size, source='pixels', target='pixels'
            ),
        )
    ]
    if cfg.stage == 'dynamics':
        # z-scored, as the eval process step feeds the planner
        transforms.append(column_normalizer(dataset, 'action', 'action'))
    dataset.transform = spt.data.transforms.Compose(*transforms)

    rnd_gen = torch.Generator().manual_seed(cfg.seed)
    train_set, val_set = spt.data.random_split(
        dataset,
        lengths=[cfg.train_split, 1 - cfg.train_split],
        generator=rnd_gen,
    )
    train = torch.utils.data.DataLoader(
        train_set, **cfg.loader, generator=rnd_gen
    )
    val_cfg = {**cfg.loader, 'shuffle': False, 'drop_last': False}
    val = torch.utils.data.DataLoader(val_set, **val_cfg)

    ##############################
    ##       model / optim      ##
    ##############################

    extra = {}
    if cfg.stage == 'tokenizer':
        with open_dict(cfg):
            cfg.model.img_size = cfg.img_size
        world_model = hydra.utils.instantiate(cfg.model)
        extra['rms_mse'] = EmaRms()
        extra['rms_lp'] = EmaRms()
        if cfg.loss.lpips.weight > 0:
            import lpips  # pip install lpips

            lpips_fn = lpips.LPIPS(net=cfg.loss.lpips.net).eval()
            lpips_fn.requires_grad_(False)
            extra['lpips_fn'] = lpips_fn
        forward = tokenizer_forward
    else:
        tok_state = load_tokenizer(cfg)
        with open_dict(cfg):
            cfg.model.action_dim = (
                cfg.data.dataset.frameskip * dataset.get_dim('action')
            )
            cfg.model.max_context = cfg.data.dataset.num_steps
        world_model = hydra.utils.instantiate(cfg.model)
        world_model.tokenizer.load_state_dict(tok_state)
        extra['rms_flow'] = EmaRms()
        extra['rms_rew'] = EmaRms()
        extra['rms_bc'] = EmaRms()
        forward = dynamics_forward

    # as LeWM: the schedule spans max_epochs (if > 0) or max_steps
    max_epochs = cfg.trainer.max_epochs
    total_steps = (
        max_epochs * len(train) if max_epochs > 0 else cfg.trainer.max_steps
    )
    optim = {
        'model_opt': {
            'modules': 'model',
            'optimizer': dict(cfg.optimizer),
            'scheduler': {
                'type': 'LinearWarmupCosineAnnealingLR',
                'warmup_steps': max(
                    1, int(cfg.get('warmup_ratio', 0.01) * total_steps)
                ),
                'max_steps': max(1, total_steps),
            },
            'interval': 'step',
        }
    }
    module = spt.Module(
        model=world_model,
        **extra,
        forward=partial(forward, cfg=cfg),
        optim=optim,
    )
    n_train = sum(
        p.numel() for p in world_model.parameters() if p.requires_grad
    )
    logger.info(f'Trainable parameters: {n_train / 1e6:.1f}M')

    ##########################
    ##       training       ##
    ##########################

    run_dir = Path(
        swm.data.utils.get_cache_dir(sub_folder='checkpoints'),
        cfg.get('subdir') or '',
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / 'config.yaml', 'w') as f:
        OmegaConf.save(cfg, f)

    wandb_logger = None
    if cfg.wandb.enabled:
        wandb_logger = WandbLogger(**cfg.wandb.config)
        wandb_logger.log_hyperparams(OmegaConf.to_container(cfg))

    trainer = pl.Trainer(
        **OmegaConf.to_container(cfg.trainer, resolve=True),
        callbacks=[
            SaveCkptCallback(
                cfg.output_model_name,
                cfg.model,
                epoch_interval=cfg.get('save_epoch_interval', 1),
                step_interval=cfg.get('save_step_interval'),
            )
        ],
        num_sanity_val_steps=1,
        logger=wandb_logger,
        enable_checkpointing=True,
    )
    ckpt_path = cfg.get('ckpt_path') or (
        run_dir / f'{cfg.output_model_name}_weights.ckpt'
    )
    OfflineWandbManager(
        trainer=trainer,
        module=module,
        data=spt.data.DataModule(train=train, val=val),
        ckpt_path=ckpt_path if Path(ckpt_path).exists() else None,
    )()


if __name__ == '__main__':
    logging.basicConfig(
        level=logging.INFO, format='%(levelname)s | %(name)s | %(message)s'
    )
    run()
