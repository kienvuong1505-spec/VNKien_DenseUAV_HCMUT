# -*- coding: utf-8 -*-
"""DenseUAV training (original pipeline) + RadialDecayRingHead / ContinuousLoss / geo-sampler support.

Backward compatible: running it with the original arguments trains the original
model with the original losses and the original random class sampler
(new defaults: --cont_weight 0, --sampler auto -> random when continuous loss is disabled).

New options:
  --output_dir DIR           checkpoints/logs/metrics dir (default checkpoints/<name>)
  --head RadialDecayRingHead radial decay ring head (models/Head/RadialDecayRingHead.py)
  --cont_weight/--cont_*     ContinuousLoss (losses/ContinuousLoss.py)
  --sampler geo|random|auto  neighbourhood-aware sampler (datasets/geo_sampler.py)
  --accum_steps N            gradient accumulation
  --resume auto|PATH         resume model + optimizer + scheduler + GradScaler + epoch + RNG
  --freeze_backbone_epochs K train only the head during the first K epochs
  --smoke_test               a few real forward/backward steps + checkpoint round trip, then exit
Exit codes: 0 ok, 2 error, 3 CUDA out of memory, 4 resume/config mismatch.
"""

from __future__ import print_function, division
import argparse
import csv
import json
import math
import os
import platform
import random
import sys
import time
import traceback
import warnings

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from optimizers.make_optimizer import make_optimizer
# from models.model import make_model
from models.taskflow import make_model
from datasets.make_dataloader import make_dataset, has_geo_loss
from tool.utils import (copyfiles2checkpoints, get_preds, get_logger, set_seed, opt_to_dict,
                        save_checkpoint, load_checkpoint_file, restore_rng, make_grad_scaler,
                        autocast_ctx, is_oom_error, atomic_torch_save, model_state_cpu)
from tool.config import load_config, config_to_opt, add_config_args
from losses.loss import Loss
from losses.registry import build_training_loss


warnings.filterwarnings("ignore")

EXIT_OK, EXIT_ERROR, EXIT_OOM, EXIT_CONFIG = 0, 2, 3, 4


def get_parse(argv=None):
    parser = argparse.ArgumentParser(description='Training')
    parser.add_argument('--gpu_ids', default='0', type=str,
                        help='gpu_ids: e.g. 0  0,1,2  0,2')
    parser.add_argument('--name', default='test',
                        type=str, help='the experiment name that will be saved in checkpoints dir in the root')
    parser.add_argument('--data_dir', default='',
                        type=str, help='training dir path, e.g. <DenseUAV>/train')
    parser.add_argument('--num_worker', default=4, type=int, help='')
    parser.add_argument('--batchsize', default=16, type=int, help='batchsize')
    parser.add_argument('--pad', default=0, type=int, help='padding')
    parser.add_argument('--h', default=224, type=int, help='height')
    parser.add_argument('--w', default=224, type=int, help='width')
    parser.add_argument('--rr', default="uav", type=str, help='random rotate')
    parser.add_argument('--ra', default="satellite", type=str, help='random affine')
    parser.add_argument('--re', default="satellite", type=str, help='random erasing')
    parser.add_argument('--cj', default="no", type=str, help='color jitter')
    parser.add_argument('--erasing_p', default=0.3, type=float,
                        help='random erasing probability, in [0,1]')
    parser.add_argument('--warm_epoch', default=0, type=int,
                        help='the first K epoch that needs warm up')
    parser.add_argument('--lr', default=0.003, type=float, help='learning rate')
    parser.add_argument('--DA', action='store_true',
                        help='use Color Data Augmentation')
    parser.add_argument('--droprate', default=0.5,
                        type=float, help='drop rate')
    parser.add_argument('--autocast', action='store_true',
                        default=True, help='use mix precision')
    parser.add_argument('--block', default=2, type=int, help='')
    parser.add_argument('--cls_loss', default="CELoss", type=str, help='loss type of representation learning')
    parser.add_argument('--feature_loss', default="WeightedSoftTripletLoss", type=str, help='loss type of metric learning')
    parser.add_argument('--kl_loss', default="KLLoss", type=str, help='loss type of mutual learning')
    parser.add_argument('--sample_num', default=1, type=int,
                        help='num of repeat sampling')
    parser.add_argument('--num_epochs', default=120, type=int, help='total epoches for training')
    parser.add_argument('--num_bottleneck', default=512, type=int, help='the dimensions for embedding the feature')
    parser.add_argument('--load_from', default="", type=str, help='checkpoints path for pre-loading')
    parser.add_argument('--backbone', default="ViTB-224", type=str, help='backbone network for applying')
    parser.add_argument('--head', default="FSRA", type=str, help='head type for applying')
    parser.add_argument('--head_pool', default="max", type=str, help='head pooling type for applying')

    # ------------------------------------------------------------------ new
    g = parser.add_argument_group('modified DenseUAV')
    g.add_argument('--exp', default='', type=str, help='experiment tag (B0/FSRA/RDR), informational')
    g.add_argument('--output_dir', default='', type=str, help='default: checkpoints/<name>')
    g.add_argument('--seed', default=666, type=int)
    g.add_argument('--no_autocast', action='store_true', help='disable mixed precision')
    g.add_argument('--accum_steps', default=1, type=int, help='gradient accumulation steps')
    g.add_argument('--lr_milestones', default='orig', type=str,
                   help="'orig' = [70,110]; 'auto' = [70,110] scaled to num_epochs; or e.g. '12,18'")
    g.add_argument('--resume', default='', type=str, help="'auto' (<output_dir>/last.pth if present) or a path")
    g.add_argument('--force_resume', action='store_true', help='resume even if the saved config differs')
    g.add_argument('--save_every', default=1, type=int, help='save last.pth every N epochs (and at the end)')
    g.add_argument('--save_best', default=1, type=int, help='save best.pth (lowest epoch training loss)')
    g.add_argument('--freeze_backbone_epochs', default=0, type=int)
    g.add_argument('--smoke_test', action='store_true')
    g.add_argument('--smoke_iters', default=3, type=int)
    g.add_argument('--max_iters_per_epoch', default=0, type=int, help='debug only: cap iterations per epoch')
    g.add_argument('--debug_stop_after_epoch', default=-1, type=int,
                   help='debug only: exit after this epoch is saved (simulates a Colab disconnect)')
    g.add_argument('--backbone_pretrained', default=1, type=int, help='1: timm ImageNet weights (original)')
    g.add_argument('--backbone_weights', default='', type=str, help='local pretrained file for timm')
    # ContinuousLoss + geo-sampler
    g.add_argument('--geo_radius', default=60.0, type=float, help='metres for geo sampler')
    g.add_argument('--geo_min_dist', default=1.0, type=float, help='pairs closer than this = same location')
    g.add_argument('--cont_weight', default=0.0, type=float, help='weight of ContinuousLoss (HCMUT)')
    g.add_argument('--cont_alpha', default=0.01, type=float, help='target feature dist per metre (ContinuousLoss)')
    g.add_argument('--cont_radius_m', default=60.0, type=float, help='max GPS radius in metres (ContinuousLoss)')
    g.add_argument('--gps_file', default='', type=str, help='default <data_dir>/../Dense_GPS_train.txt')
    g.add_argument('--gps_order', default='auto', type=str, choices=['auto', 'latlon', 'lonlat'])
    g.add_argument('--sampler', default='auto', type=str,
                   choices=['auto', 'random', 'geo'])
    g.add_argument('--geo_batch_ratio', default=1.0, type=float, help='fraction of a batch filled by neighbour groups')
    g.add_argument('--geo_group_size', default=2, type=int)
    g.add_argument('--geo_partner', default='uniform', type=str, choices=['uniform', 'inverse'])
    add_config_args(g)

    raw_args = sys.argv[1:] if argv is None else list(argv)
    explicit = set()
    for a in parser._actions:
        for s in a.option_strings:
            if any(arg == s or arg.startswith(s + '=') for arg in raw_args):
                explicit.add(a.dest)

    opt = parser.parse_args(argv)
    if getattr(opt, 'config', '') or getattr(opt, 'overrides', None):
        cfg = load_config(opt.config or None, opt.overrides)
        cfg_opt = config_to_opt(cfg, require_data=False)
        for k, v in vars(cfg_opt).items():
            if k in ('config', 'overrides'):
                continue
            if k not in explicit or k in ('loss_cfg', 'loss_on_incompatible', 'geometry',
                                          'hybrid', 'segmentation', 'quality', 'eval'):
                setattr(opt, k, v)
    else:
        opt.loss_cfg = None
    print(opt)
    return opt


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
RESUME_KEYS = ['backbone', 'head', 'head_pool', 'num_bottleneck', 'droprate', 'h', 'w', 'block',
               'cls_loss', 'feature_loss', 'kl_loss', 'geo_radius',
               'geo_min_dist', 'cont_weight', 'cont_alpha', 'cont_radius_m',
               'sampler_resolved', 'geo_batch_ratio', 'geo_group_size', 'geo_partner',
               'batchsize', 'accum_steps', 'lr', 'num_epochs', 'lr_milestones', 'seed', 'rr', 'ra',
               're', 'cj', 'erasing_p', 'DA', 'pad', 'sample_num', 'freeze_backbone_epochs',
               'nclasses', 'autocast']


def resolve_milestones(opt):
    spec = str(opt.lr_milestones).strip().lower()
    if spec in ('orig', 'original', ''):
        return [70, 110]
    if spec == 'auto':
        if opt.num_epochs == 120:
            return [70, 110]
        ms = sorted(set(max(1, int(round(m * opt.num_epochs / 120.0))) for m in (70, 110)))
        return [m for m in ms if m < opt.num_epochs] or [max(1, opt.num_epochs - 1)]
    return [int(x) for x in spec.replace(' ', '').split(',') if x]


def finalize_opt(opt):
    if not opt.data_dir:
        raise ValueError("--data_dir is required (e.g. /content/data/DenseUAV/train)")
    opt.output_dir = opt.output_dir or os.path.join('checkpoints', opt.name)
    opt.autocast = bool(opt.autocast) and not opt.no_autocast
    opt.accum_steps = max(1, int(opt.accum_steps))
    opt.lr_milestones = resolve_milestones(opt)
    opt.use_gpu = torch.cuda.is_available()
    opt.amp_active = bool(opt.autocast and opt.use_gpu)
    return opt


def check_train_dir(data_dir):
    for sub in ('satellite', 'drone'):
        if not os.path.isdir(os.path.join(data_dir, sub)):
            raise FileNotFoundError("{} must contain satellite/ and drone/ (missing {})".format(data_dir, sub))
    sat = set(os.listdir(os.path.join(data_dir, 'satellite')))
    dro = set(os.listdir(os.path.join(data_dir, 'drone')))
    if sat != dro:
        raise ValueError("train/satellite and train/drone class folders differ: {} only-satellite, "
                         "{} only-drone (e.g. {})".format(len(sat - dro), len(dro - sat),
                                                         sorted(sat ^ dro)[:5]))
    return len(sat)


def env_info():
    info = dict(python=platform.python_version(), torch=torch.__version__,
                cuda_available=torch.cuda.is_available(), cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version() if torch.cuda.is_available() else None,
                host=platform.node(), argv=sys.argv)
    try:
        import timm
        info['timm'] = timm.__version__
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info['gpu'] = p.name
        info['gpu_mem_gb'] = round(p.total_memory / 1024 ** 3, 2)
    return info


def write_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)
    os.replace(tmp, path)


def set_backbone_trainable(model, flag):
    for p in model.backbone.parameters():
        p.requires_grad_(flag)


def grad_norm(params):
    tot, n, nonfinite = 0.0, 0, 0
    for p in params:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        if not torch.isfinite(g).all():
            nonfinite += 1
            continue
        tot += float(g.norm() ** 2)
        n += 1
    return math.sqrt(tot), n, nonfinite


CSV_FIELDS = ['epoch', 'lr_backbone', 'lr_head', 'loss', 'loss_original', 'cls_loss', 'triplet_loss',
              'kl_loss', 'cont_loss', 'cont_loss_weighted', 'lambda_cont', 'cont_in_loss',
              'n_batches', 'n_pairs_total', 'pairs_per_batch_mean', 'pairs_per_batch_min',
              'zero_pair_batches', 'pair_geo_dist_mean_m', 'pair_emb_dist_mean', 'pair_active_frac',
              'emb_dist_all_mean', 'sat_acc', 'drone_acc', 'nonfinite_steps', 'amp_skipped_steps',
              'backbone_frozen', 'sampler', 'sampler_reused', 'sampler_coverage', 'epoch_time_s',
              'gpu_peak_mem_gb']


def init_csv(path, resumed_epoch):
    """Create train_log.csv, or on resume keep only rows of epochs <= resumed_epoch."""
    rows = []
    if resumed_epoch is not None and os.path.isfile(path):
        with open(path, newline='') as f:
            rows = [r for r in csv.DictReader(f) if r.get('epoch') not in (None, '') and
                    int(r['epoch']) <= resumed_epoch]
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def append_csv(path, row):
    with open(path, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        w.writerow({k: ('' if v is None else v) for k, v in row.items()})


def fmt(v, nd=4):
    return 'n/a' if v is None else ('{:.%df}' % nd).format(v)


class EpochMeter(object):
    def __init__(self):
        self.n_samples = 0
        self.sums = dict(loss=0.0, loss_original=0.0, cls_loss=0.0, triplet_loss=0.0, kl_loss=0.0,
                         cont_loss=0.0)
        self.raw_sums = {}
        self.weighted_sums = {}
        self.corrects = 0.0
        self.corrects2 = 0.0
        self.n_batches = 0
        self.pairs = []
        self.pair_geo, self.pair_emb, self.pair_active, self.emb_all = [], [], [], []
        self.cont_batches = 0
        self.nonfinite = 0
        self.amp_skipped = 0

    def update(self, ld, bs, outputs, outputs2, labels, labels3):
        self.n_batches += 1
        self.n_samples += bs
        for k in ('loss', 'loss_original', 'cls_loss', 'triplet_loss', 'kl_loss'):
            v = ld[k]
            self.sums[k] += float(v.detach() if torch.is_tensor(v) else v) * bs
        for k, v in (ld.get('raw') or {}).items():
            self.raw_sums[k] = self.raw_sums.get(k, 0.0) + float(v.detach() if torch.is_tensor(v) else v) * bs
        for k, v in (ld.get('weighted') or {}).items():
            self.weighted_sums[k] = self.weighted_sums.get(k, 0.0) + float(v.detach() if torch.is_tensor(v) else v) * bs
        gs = ld.get('geo_stats')
        if gs is not None:
            self.cont_batches += 1
            self.sums['cont_loss'] += float(ld['cont_loss'].detach()) * bs
            self.pairs.append(gs['n_pairs'])
            for lst, key in ((self.pair_geo, 'pair_geo_dist_mean'), (self.pair_emb, 'pair_emb_dist_mean'),
                             (self.pair_active, 'pair_active_frac'), (self.emb_all, 'emb_dist_all_mean')):
                if gs.get(key) is not None:
                    lst.append(gs[key])
        preds, preds2 = get_preds(outputs[0], outputs2[0])
        if isinstance(preds, list) and isinstance(preds2, list):
            self.corrects += sum([float(torch.sum(pred == labels.data)) for pred in preds]) / len(preds)
            self.corrects2 += sum([float(torch.sum(pred == labels3.data)) for pred in preds2]) / len(preds2)
        else:
            self.corrects += float(torch.sum(preds == labels.data))
            self.corrects2 += float(torch.sum(preds2 == labels3.data))

    def summary(self):
        n = max(1, self.n_samples)
        out = {k: v / n for k, v in self.sums.items()}
        if self.raw_sums:
            out['raw_losses'] = {k: v / n for k, v in self.raw_sums.items()}
            out['weighted_losses'] = {k: v / n for k, v in self.weighted_sums.items()}
        if not self.cont_batches:
            out['cont_loss'] = None
        out['sat_acc'] = self.corrects / n
        out['drone_acc'] = self.corrects2 / n
        out['n_batches'] = self.n_batches
        if self.pairs:
            out['n_pairs_total'] = int(sum(self.pairs))
            out['pairs_per_batch_mean'] = float(np.mean(self.pairs))
            out['pairs_per_batch_min'] = int(min(self.pairs))
            out['zero_pair_batches'] = int(sum(1 for p in self.pairs if p == 0))
        else:
            out.update(n_pairs_total=None, pairs_per_batch_mean=None, pairs_per_batch_min=None,
                       zero_pair_batches=None)
        out['pair_geo_dist_mean_m'] = float(np.mean(self.pair_geo)) if self.pair_geo else None
        out['pair_emb_dist_mean'] = float(np.mean(self.pair_emb)) if self.pair_emb else None
        out['pair_active_frac'] = float(np.mean(self.pair_active)) if self.pair_active else None
        out['emb_dist_all_mean'] = float(np.mean(self.emb_all)) if self.emb_all else None
        out['nonfinite_steps'] = self.nonfinite
        out['amp_skipped_steps'] = self.amp_skipped
        return out


def move_batch(data, data3, device):
    inputs, labels = data
    inputs3, labels3 = data3
    nb = device.type == 'cuda'
    return (inputs.to(device, non_blocking=nb), labels.to(device, non_blocking=nb),
            inputs3.to(device, non_blocking=nb), labels3.to(device, non_blocking=nb))


def optimizer_step(optimizer, scaler, meter, opt):
    scale_before = scaler.get_scale() if opt.amp_active else None
    scaler.step(optimizer)
    scaler.update()
    if opt.amp_active and scaler.get_scale() < scale_before:
        meter.amp_skipped += 1
    optimizer.zero_grad(set_to_none=True)


def seed_epoch(opt, epoch, dataloaders):
    """Same data order/augmentation for a given (seed, epoch): resume-safe and identical
    across B0/B1/B2/B3 runs that share the sampler."""
    if hasattr(dataloaders.sampler, 'set_epoch'):
        dataloaders.sampler.set_epoch(epoch)
    s = int(opt.seed) * 1000 + int(epoch)
    np.random.seed(s % (2 ** 32))
    random.seed(s)
    gen = getattr(dataloaders, 'generator', None)
    if gen is not None:
        gen.manual_seed(s)


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def train_model(model, opt, optimizer, scheduler, scaler, dataloaders, dataset_sizes, nnloss,
                device, logger, start_epoch=0, best_loss=None):
    num_epochs = opt.num_epochs
    out = opt.output_dir
    csv_path = os.path.join(out, 'train_log.csv')
    since = time.time()
    sampler_name = getattr(opt, 'sampler_resolved', 'random')
    for epoch in range(start_epoch, num_epochs):
        logger.info('Epoch {}/{}'.format(epoch, num_epochs - 1))
        logger.info('-' * 50)
        t_epoch = time.time()
        seed_epoch(opt, epoch, dataloaders)
        frozen = epoch < opt.freeze_backbone_epochs
        set_backbone_trainable(model, not frozen)
        if frozen:
            logger.info('backbone frozen for this epoch (--freeze_backbone_epochs {})'.format(
                opt.freeze_backbone_epochs))
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()

        model.train(True)  # Set model to training mode
        meter = EpochMeter()
        micro = 0
        optimizer.zero_grad(set_to_none=True)
        for it, (data, data3) in enumerate(dataloaders):
            if opt.max_iters_per_epoch and it >= opt.max_iters_per_epoch:
                break
            # Read input drone and satellite batches (data = satellite, data3 = drone)
            now_batch_size = data[0].shape[0]
            if now_batch_size < opt.batchsize:  # skip the last batch
                continue
            inputs, labels, inputs3, labels3 = move_batch(data, data3, device)

            # Forward pass
            with autocast_ctx(opt.amp_active):
                outputs, outputs2 = model(inputs, inputs3)
            # Compute loss
            ld = nnloss(outputs, outputs2, labels, labels3, return_dict=True)
            loss = ld['loss']
            if not bool(torch.isfinite(loss.detach())):
                meter.nonfinite += 1
                logger.warning('non-finite loss at iter {} (cls {} tri {} kl {} cont {}) -> step skipped'.format(
                    it, ld['cls_loss'], ld['triplet_loss'], ld['kl_loss'], ld['cont_loss']))
                optimizer.zero_grad(set_to_none=True)
                micro = 0
                if meter.nonfinite > 20:
                    raise RuntimeError('more than 20 non-finite losses in one epoch, aborting')
                continue
            # Backward pass (with optional gradient accumulation)
            scaler.scale(loss / opt.accum_steps).backward()
            micro += 1
            if micro == opt.accum_steps:
                optimizer_step(optimizer, scaler, meter, opt)
                micro = 0
            meter.update(ld, now_batch_size, outputs, outputs2, labels, labels3)
        if micro > 0:  # flush an incomplete accumulation window
            optimizer_step(optimizer, scaler, meter, opt)

        s = meter.summary()
        lr_backbone = optimizer.state_dict()['param_groups'][0]['lr']
        lr_other = optimizer.state_dict()['param_groups'][1]['lr']
        cont_w = None if s['cont_loss'] is None else s['cont_loss'] * nnloss.lambda_cont
        logger.info('Loss: {:.4f} Cls_Loss:{:.4f} KL_Loss:{:.4f} Triplet_Loss {:.4f} Satellite_Acc: {:.4f}  '
                    'Drone_Acc: {:.4f} lr_backbone:{:.6f} lr_other {:.6f}'.format(
                        s['loss'], s['cls_loss'], s['kl_loss'], s['triplet_loss'], s['sat_acc'],
                        s['drone_acc'], lr_backbone, lr_other))
        if s.get('raw_losses'):
            parts = ['{}: raw={:.4f} weighted={:.4f}'.format(k, s['raw_losses'][k], s['weighted_losses'].get(k, 0.0))
                     for k in s['raw_losses']]
            logger.info('LossBreakdown: ' + ' | '.join(parts))
        if s['cont_loss'] is not None:
            logger.info('GeoCont: L_cont {} ({}) lambda {} -> weighted {} | pairs/batch mean {} min {} | '
                        'zero-pair batches {}/{} | pair geo {} m, pair emb {} , active {} | all-pairs emb {}'.format(
                            fmt(s['cont_loss']), 'in loss' if nnloss.lambda_cont > 0 else 'monitor only',
                            nnloss.lambda_cont, fmt(cont_w), fmt(s['pairs_per_batch_mean'], 2),
                            s['pairs_per_batch_min'], s['zero_pair_batches'], s['n_batches'],
                            fmt(s['pair_geo_dist_mean_m'], 1), fmt(s['pair_emb_dist_mean'], 3),
                            fmt(s['pair_active_frac'], 3), fmt(s['emb_dist_all_mean'], 3)))
            if nnloss.lambda_cont > 0 and s['zero_pair_batches']:
                logger.warning('{} / {} batches had NO valid neighbour pair -> L_cont = 0 for those batches'.format(
                    s['zero_pair_batches'], s['n_batches']))
            if nnloss.lambda_cont > 0 and s['n_pairs_total'] == 0:
                logger.warning('Geographic Continuity Loss was INACTIVE for the whole epoch (no pairs)!')
            if s['emb_dist_all_mean'] is not None and s['emb_dist_all_mean'] < 0.2:
                logger.warning('mean embedding distance between different classes is {:.3f} -> possible '
                               'embedding collapse'.format(s['emb_dist_all_mean']))
        sp = getattr(dataloaders.sampler, 'last_plan_stats', {}) or {}
        peak = torch.cuda.max_memory_allocated() / 1024 ** 3 if device.type == 'cuda' else None
        if meter.amp_skipped:
            logger.info('AMP: {} optimizer steps skipped by GradScaler (inf/nan grads, normal at start)'.format(
                meter.amp_skipped))

        scheduler.step()

        epoch_time = time.time() - t_epoch
        row = dict(epoch=epoch, lr_backbone=lr_backbone, lr_head=lr_other, lambda_cont=nnloss.lambda_cont,
                   cont_loss_weighted=cont_w, cont_in_loss=int(nnloss.lambda_cont > 0),
                   backbone_frozen=int(frozen), sampler=sampler_name,
                   sampler_reused=sp.get('reused'), sampler_coverage=sp.get('coverage'),
                   epoch_time_s=round(epoch_time, 2), gpu_peak_mem_gb=None if peak is None else round(peak, 3))
        row.update(s)
        append_csv(csv_path, row)

        improved = best_loss is None or s['loss'] < best_loss
        if improved:
            best_loss = s['loss']
        last_epoch = epoch == num_epochs - 1
        if opt.save_best and improved:
            save_checkpoint(os.path.join(out, 'best.pth'), model, epoch, opt, best_loss=best_loss,
                            extra=dict(criterion='lowest epoch training loss (no test data used)'))
        if last_epoch or (epoch + 1) % max(1, opt.save_every) == 0:
            save_checkpoint(os.path.join(out, 'last.pth'), model, epoch, opt, optimizer=optimizer,
                            scheduler=scheduler, scaler=scaler, best_loss=best_loss)
        if epoch % 10 == 9 and epoch >= 110:  # original rule: net_119.pth for a 120-epoch run
            atomic_torch_save(model_state_cpu(model), os.path.join(out, 'net_%03d.pth' % epoch))
        write_json(os.path.join(out, 'train_state.json'), dict(
            status='completed' if last_epoch else 'running', last_completed_epoch=epoch,
            num_epochs=num_epochs, best_loss=best_loss, last_loss=s['loss'],
            last_ckpt_epoch=epoch if (last_epoch or (epoch + 1) % max(1, opt.save_every) == 0) else None,
            updated=time.strftime('%Y-%m-%d %H:%M:%S')))

        time_elapsed = time.time() - since
        since = time.time()
        logger.info('Training complete in {:.0f}m {:.0f}s'.format(
            time_elapsed // 60, time_elapsed % 60))
        if opt.debug_stop_after_epoch == epoch and not last_epoch:
            logger.info('[debug] stopping after epoch {} (--debug_stop_after_epoch)'.format(epoch))
            break
    return best_loss


# ----------------------------------------------------------------------------
# smoke test
# ----------------------------------------------------------------------------
def run_smoke_test(model, opt, optimizer, scheduler, scaler, dataloaders, nnloss, device, logger):
    report = dict(status='failed', iters=[], backbone=opt.backbone, head=opt.head,
                  batchsize=opt.batchsize, lambda_cont=nnloss.lambda_cont,
                  sampler=getattr(opt, 'sampler_resolved', None), amp=opt.amp_active)
    out = opt.output_dir
    seed_epoch(opt, 0, dataloaders)
    model.train(True)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    data_iter = iter(dataloaders)
    total_pairs, finite_grad_iters = 0, 0
    t0 = time.time()
    for k in range(opt.smoke_iters):
        data, data3 = next(data_iter)
        inputs, labels, inputs3, labels3 = move_batch(data, data3, device)
        if labels.unique().numel() != labels.numel():
            raise AssertionError('batch contains duplicated classes: {}'.format(labels.tolist()))
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx(opt.amp_active):
            outputs, outputs2 = model(inputs, inputs3)
        ld = nnloss(outputs, outputs2, labels, labels3, return_dict=True)
        loss = ld['loss']
        if not bool(torch.isfinite(loss.detach())):
            raise AssertionError('non-finite loss in smoke test: {}'.format(ld))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        head_g = grad_norm(model.head.parameters())
        bb_g = grad_norm(model.backbone.parameters())
        it = dict(iter=k, loss=float(loss.detach()), cls=float(ld['cls_loss']), triplet=float(ld['triplet_loss']),
                  kl=float(ld['kl_loss']), head_grad_norm=head_g[0], head_grads=head_g[1],
                  backbone_grad_norm=bb_g[0], backbone_grads=bb_g[1], nonfinite_grads=head_g[2] + bb_g[2],
                  labels=labels.tolist())
        if ld.get('geo_stats') is not None:
            it['cont_loss'] = float(ld['cont_loss'].detach())
            it['n_pairs'] = ld['geo_stats']['n_pairs']
            it['pair_geo_dist_mean_m'] = ld['geo_stats']['pair_geo_dist_mean']
            total_pairs += ld['geo_stats']['n_pairs']
        if it['nonfinite_grads'] == 0:
            finite_grad_iters += 1
        scale_before = scaler.get_scale() if opt.amp_active else None
        scaler.step(optimizer)
        scaler.update()
        it['amp_step_skipped'] = bool(opt.amp_active and scaler.get_scale() < scale_before)
        report['iters'].append(it)
        logger.info('[smoke] iter {} loss {:.4f} (cls {:.4f} tri {:.4f} kl {:.4f} cont {}) pairs {} | grad head {:.3e} '
                    '({} t) backbone {:.3e} ({} t) nonfinite {}'.format(
                        k, it['loss'], it['cls'], it['triplet'], it['kl'], fmt(it.get('cont_loss')),
                        it.get('n_pairs'), it['head_grad_norm'], it['head_grads'], it['backbone_grad_norm'],
                        it['backbone_grads'], it['nonfinite_grads']))
    report['time_s'] = round(time.time() - t0, 2)
    if finite_grad_iters == 0:
        raise AssertionError('all smoke iterations produced non-finite gradients')
    last = report['iters'][-1]
    if last['head_grads'] == 0:
        raise AssertionError('head received no gradient')
    if opt.freeze_backbone_epochs == 0 and last['backbone_grads'] == 0:
        raise AssertionError('backbone received no gradient')
    if nnloss.lambda_cont > 0 and total_pairs == 0:
        raise AssertionError('Continuous loss found no neighbour pair in {} smoke batches'.format(
            opt.smoke_iters))
    report['total_pairs'] = total_pairs
    if device.type == 'cuda':
        report['gpu_peak_mem_gb'] = round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3)
        report['gpu_total_mem_gb'] = round(torch.cuda.get_device_properties(0).total_memory / 1024 ** 3, 2)
        logger.info('[smoke] peak GPU memory {:.2f} GB / {:.2f} GB at batchsize {}'.format(
            report['gpu_peak_mem_gb'], report['gpu_total_mem_gb'], opt.batchsize))

    # retrieval interface used by test.py: model(None, img)[1] -> [B, num_bottleneck]
    model.eval()
    x = inputs[:2].float()
    with torch.no_grad():
        f_a = model(None, x)[1][1].float()   # exactly what test.py uses: outputs[1]
        f_b = model(x, None)[0][1].float()
    # [B, D] for global heads; [B, D, parts] for FSRA/LPN (test.py normalises each part)
    if f_a.dim() not in (2, 3) or f_a.shape[1] != opt.num_bottleneck:
        raise AssertionError('embedding shape {} != [B, {}(, parts)]'.format(tuple(f_a.shape), opt.num_bottleneck))
    if not torch.allclose(f_a, f_b, atol=1e-5):
        raise AssertionError('drone/satellite branches are not shared')
    report['embedding_shape'] = list(f_a.shape)

    # checkpoint round trip (save -> fresh model -> load -> same embedding)
    ck = os.path.join(out, 'last.pth')
    save_checkpoint(ck, model, 0, opt, optimizer=optimizer, scheduler=scheduler, scaler=scaler, best_loss=None)
    saved = (opt.load_from, opt.backbone_pretrained)
    opt.load_from, opt.backbone_pretrained = '', 0
    try:
        model2 = make_model(opt).to(device)
    finally:
        opt.load_from, opt.backbone_pretrained = saved
    ckpt = load_checkpoint_file(ck)
    model2.load_state_dict(ckpt['model'], strict=True)
    model2.eval()
    with torch.no_grad():
        f_c = model2(None, x)[1][1].float()
    diff = float((f_a - f_c).abs().max())
    if diff > 1e-4 * max(1.0, float(f_a.abs().max())):
        raise AssertionError('checkpoint round trip changed the embedding (max diff {})'.format(diff))
    opt2, sch2 = make_optimizer(model2, opt)
    opt2.load_state_dict(ckpt['optimizer'])
    sch2.load_state_dict(ckpt['scheduler'])
    sc2 = make_grad_scaler(opt.amp_active)
    sc2.load_state_dict(ckpt['scaler'])
    report['checkpoint_roundtrip_max_diff'] = diff
    report['checkpoint_size_mb'] = round(os.path.getsize(ck) / 1024 ** 2, 1)
    del model2, opt2
    report['status'] = 'ok'
    write_json(os.path.join(out, 'smoke_report.json'), report)
    logger.info('[smoke] embedding {} | checkpoint round trip max diff {:.2e} | resume state OK | ckpt {} MB'.format(
        report['embedding_shape'], diff, report['checkpoint_size_mb']))
    logger.info('[smoke] SMOKE TEST PASSED')
    return report


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main(argv=None):
    opt = get_parse(argv)
    opt = finalize_opt(opt)
    set_seed(opt.seed)
    str_ids = opt.gpu_ids.split(',')
    gpu_ids = []
    for str_id in str_ids:
        gid = int(str_id)
        if gid >= 0:
            gpu_ids.append(gid)

    use_gpu = opt.use_gpu
    # set gpu ids
    if use_gpu and len(gpu_ids) > 0:
        torch.cuda.set_device(gpu_ids[0])
        cudnn.benchmark = True
    device = torch.device('cuda') if use_gpu else torch.device('cpu')
    if not use_gpu:
        print('[WARN] CUDA not available: training on CPU (AMP disabled). Use a GPU runtime for real runs.')

    os.makedirs(opt.output_dir, exist_ok=True)
    resume_path = None
    if opt.resume and not opt.smoke_test:
        resume_path = os.path.join(opt.output_dir, 'last.pth') if opt.resume == 'auto' else opt.resume
        if not os.path.isfile(resume_path):
            if opt.resume != 'auto':
                raise FileNotFoundError('--resume checkpoint not found: {}'.format(resume_path))
            resume_path = None

    n_cls = check_train_dir(opt.data_dir)
    dataloaders, class_names, dataset_sizes = make_dataset(opt)
    opt.nclasses = len(class_names)
    assert opt.nclasses == n_cls
    geo_meta = getattr(dataloaders.dataset, 'geo_meta', None)

    model = make_model(opt)
    model = model.to(device)
    optimizer_ft, exp_lr_scheduler = make_optimizer(model, opt)
    scaler = make_grad_scaler(opt.amp_active)
    nnloss = build_training_loss(opt, geo_meta=geo_meta).to(device)

    start_epoch, best_loss, resumed_epoch = 0, None, None
    if resume_path:
        ckpt = load_checkpoint_file(resume_path)
        saved_cfg = ckpt.get('config', {})
        now_cfg = opt_to_dict(opt)
        diffs = [(k, saved_cfg.get(k), now_cfg.get(k)) for k in RESUME_KEYS
                 if k in saved_cfg and saved_cfg.get(k) != now_cfg.get(k)]
        if diffs and not opt.force_resume:
            print('[resume] config of {} differs from the current run:'.format(resume_path))
            for k, a, b in diffs:
                print('    {}: saved={} now={}'.format(k, a, b))
            print('[resume] refusing to resume. Use another --output_dir/--run-name, or --force_resume.')
            return EXIT_CONFIG
        model.load_state_dict(ckpt['model'], strict=True)
        optimizer_ft.load_state_dict(ckpt['optimizer'])
        exp_lr_scheduler.load_state_dict(ckpt['scheduler'])
        if ckpt.get('scaler'):
            scaler.load_state_dict(ckpt['scaler'])
        start_epoch = int(ckpt['epoch']) + 1
        resumed_epoch = int(ckpt['epoch'])
        best_loss = ckpt.get('best_loss')
        restore_rng(ckpt.get('rng'))
        del ckpt
        if start_epoch >= opt.num_epochs:
            # same config, already trained: leave the run dir (code snapshot, logs) untouched
            print('[resume] {}: training already completed ({} epochs) with the same config - nothing to do'.format(
                resume_path, opt.num_epochs))
            return EXIT_OK
        print('[resume] {} -> continue at epoch {} (best_loss {})'.format(resume_path, start_epoch, best_loss))

    # Copy snapshot files and opts.yaml to checkpoint directory
    copyfiles2checkpoints(opt)
    if opt.smoke_test:
        logger = get_logger(os.path.join(opt.output_dir, 'smoke_test.log'))
    else:
        logger = get_logger(os.path.join(opt.output_dir, 'train.log'), mode='a' if resume_path else 'w')
    cfg = opt_to_dict(opt)
    cfg['env'] = env_info()
    cfg['dataset_sizes'] = dataset_sizes
    cfg['sampler_description'] = dataloaders.sampler.describe() if hasattr(dataloaders.sampler, 'describe') \
        else 'Sampler_University (original random)'
    n_params = sum(p.numel() for p in model.parameters())
    n_head = sum(p.numel() for p in model.head.parameters())
    cfg['params_total'], cfg['params_head'] = n_params, n_head
    if getattr(model, 'load_report', None):
        cfg['load_from_report'] = model.load_report
    write_json(os.path.join(opt.output_dir, 'config_smoke.json' if opt.smoke_test else 'config.json'), cfg)
    if geo_meta is not None:
        write_json(os.path.join(opt.output_dir, 'geo_report.json'), geo_meta.report)
    logger.info('exp={} backbone={} head={} head_pool={} block={} bottleneck={} droprate={} cont_weight={} '
                'sampler={} ratio={} batch={} accum={} lr={} epochs={} milestones={} amp={} seed={}'.format(
                    opt.exp, opt.backbone, opt.head, opt.head_pool,
                    getattr(opt, 'block', None), getattr(opt, 'num_bottleneck', None),
                    getattr(opt, 'droprate', None), getattr(opt, 'cont_weight', 0.0),
                    getattr(opt, 'sampler_resolved', None), getattr(opt, 'geo_batch_ratio', None),
                    opt.batchsize, opt.accum_steps, opt.lr,
                    opt.num_epochs, opt.lr_milestones, opt.amp_active, opt.seed))
    logger.info('aug: ra={} re={} cj={} rr={} sample_num={} freeze_backbone_epochs={} | '
                'geo: radius={}m min_dist={}m cont_alpha={} cont_radius={}m'.format(
                    getattr(opt, 'ra', None), getattr(opt, 're', None),
                    getattr(opt, 'cj', None), getattr(opt, 'rr', None),
                    getattr(opt, 'sample_num', None), getattr(opt, 'freeze_backbone_epochs', None),
                    getattr(opt, 'geo_radius', None), getattr(opt, 'geo_min_dist', None),
                    getattr(opt, 'cont_alpha', None), getattr(opt, 'cont_radius_m', None)))
    if hasattr(nnloss, 'describe'):
        logger.info('loss_config: {}'.format(nnloss.describe()))
    else:
        logger.info('loss_config: cls={} feature={} kl={}'.format(
            getattr(opt, 'cls_loss', None), getattr(opt, 'feature_loss', None),
            getattr(opt, 'kl_loss', None)))
    logger.info('params: total {:.2f} M, head {:.3f} M | output_dir {}'.format(
        n_params / 1e6, n_head / 1e6, os.path.abspath(opt.output_dir)))
    if has_geo_loss(opt) and getattr(opt, 'sampler_resolved', 'random') != 'geo':
        logger.warning('continuous/geo loss is enabled with the RANDOM sampler: most batches will have no neighbour pair '
                       '(check zero-pair batches in the log)')

    if opt.smoke_test:
        run_smoke_test(model, opt, optimizer_ft, exp_lr_scheduler, scaler, dataloaders, nnloss, device, logger)
        return EXIT_OK

    init_csv(os.path.join(opt.output_dir, 'train_log.csv'), resumed_epoch)
    train_model(model, opt, optimizer_ft, exp_lr_scheduler, scaler, dataloaders, dataset_sizes, nnloss,
                device, logger, start_epoch=start_epoch, best_loss=best_loss)
    return EXIT_OK


def oom_help(argv):
    bs = None
    for i, a in enumerate(argv):
        if a == '--batchsize' and i + 1 < len(argv):
            bs = argv[i + 1]
        elif a.startswith('--batchsize='):
            bs = a.split('=', 1)[1]
    print('\n' + '=' * 70)
    print('CUDA OUT OF MEMORY at --batchsize {}'.format(bs))
    print('Nothing was changed automatically. Options:')
    try:
        b = int(bs)
        if b >= 4:
            print('  * --batchsize {} --accum_steps 2   (same optimizer batch for CE/KL;'.format(b // 2))
            print('    note: triplet hard-mining and the continuity pairs then use the micro-batch)')
    except (TypeError, ValueError):
        pass
    print('  * --freeze_backbone_epochs K  (less memory only while frozen)')
    print('  * a GPU with more memory, or ViTS-224 (a DIFFERENT experiment - report it as such)')
    print('=' * 70)


if __name__ == '__main__':
    try:
        code = main()
    except Exception as e:  # noqa
        if is_oom_error(e):
            traceback.print_exc()
            oom_help(sys.argv)
            code = EXIT_OOM
        else:
            traceback.print_exc()
            code = EXIT_ERROR
    sys.exit(code)
