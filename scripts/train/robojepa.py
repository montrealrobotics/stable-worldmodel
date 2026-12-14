"""Train a RoboJEPA-style world model: frozen V-JEPA 2.1 encoder + L1 predictor.

    python scripts/train/robojepa.py --config-name robojepa_lewm \
        data.dataset.name=<dataset> encoder_ckpt=/path/to/vjepa2_1_vitb_dist_vitG_384.pt

The encoder is frozen and runs on every frame of each clip; only the
predictor trains, with RoboJEPA's teacher-forced + autoregressive L1 loss
(``stable_worldmodel.wm.robojepa.robojepa_loss``). Weights export like
LeWM's trainer (``weights_epoch_N.pt``) and include the encoder, so
``load_pretrained`` / ``scripts/plan/eval_wm.py`` use them directly.
"""

import logging
import os
import sys
from functools import partial
from pathlib import Path

import hydra
import lightning as pl
import stable_pretraining as spt
import torch
from lightning.pytorch.loggers import WandbLogger
from omegaconf import OmegaConf, open_dict
from stable_pretraining import data as dt

import stable_worldmodel as swm
from stable_worldmodel.data import column_normalizer
from stable_worldmodel.wm.robojepa import load_vjepa2_1_weights, robojepa_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dreamer4 import OfflineWandbManager, SaveCkptCallback

logger = logging.getLogger(__name__)


def robojepa_forward(self, batch, stage, cfg):
    model = self.model
    z = model.encode_frames(batch['pixels'])  # frozen, no grad
    loss, aux = robojepa_loss(
        model.predictor,
        z,
        batch['action'],
        rollout_steps=cfg.loss.rollout_steps,
        tf_weight=cfg.loss.tf_weight,
        ar_weight=cfg.loss.ar_weight,
    )
    batch['loss'] = loss
    self.log_dict(
        {f'{stage}/{k}': v for k, v in {'loss': loss.detach(), **aux}.items()},
        on_step=True,
        sync_dist=True,
    )
    return batch


@hydra.main(
    version_base=None, config_path='./config', config_name='robojepa_lewm'
)
def run(cfg):
    pl.seed_everything(cfg.seed)

    #########################
    ##       dataset       ##
    #########################

    needed = ['pixels', 'action']
    with open_dict(cfg):
        cfg.data.dataset.keys_to_load = [
            k for k in cfg.data.dataset.keys_to_load if k in needed
        ]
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
    # uint8 frames at the encoder's input size; actions z-scored, as the eval
    # process step feeds the planner
    dataset.transform = spt.data.transforms.Compose(
        dt.transforms.Compose(
            dt.transforms.ToImage(
                dtype=torch.uint8, source='pixels', target='pixels'
            ),
            dt.transforms.Resize(
                cfg.img_size, source='pixels', target='pixels'
            ),
        ),
        column_normalizer(dataset, 'action', 'action'),
    )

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

    with open_dict(cfg):
        cfg.model.action_dim = cfg.data.dataset.frameskip * dataset.get_dim(
            'action'
        )
        cfg.model.max_context = cfg.data.dataset.num_steps - 1
        cfg.model.encoder_ckpt = None
    world_model = hydra.utils.instantiate(cfg.model)
    load_vjepa2_1_weights(
        world_model.encoder, cfg.model.encoder_name, cfg.encoder_ckpt
    )
    logger.info(f'Encoder {cfg.model.encoder_name} from {cfg.encoder_ckpt}')

    max_epochs = cfg.trainer.max_epochs
    total_steps = (
        max_epochs * len(train) if max_epochs > 0 else cfg.trainer.max_steps
    )
    optim = {
        'model_opt': {
            'modules': 'model.predictor',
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
        forward=partial(robojepa_forward, cfg=cfg),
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
