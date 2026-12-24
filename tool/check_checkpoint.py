# -*- coding: utf-8 -*-
"""Check that a checkpoint can initialise a given backbone (used by run_colab.sh).

Prints the number of tensors that match (name + shape) the target model and
refuses an incompatible backbone width (e.g. a ViT-S checkpoint for ViT-B).

usage: python tool/check_checkpoint.py --ckpt net_119.pth --backbone ViTB-224 [--head RadialDecayRingHead]
exit 0 = compatible, 1 = incompatible / unreadable
"""
from __future__ import print_function

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.taskflow import extract_state_dict, _torch_load, _embed_dim_of  # noqa: E402

EMBED = {'ViTS-224': 384, 'ViTS-384': 384, 'ViTB-224': 768, 'DeitS-224': 384, 'SwinB-224': 1024}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--backbone', required=True)
    ap.add_argument('--head', default='')
    ap.add_argument('--build', action='store_true', help='build the model (no download) and count matches')
    ap.add_argument('--nclasses', default=2256, type=int)
    a = ap.parse_args(argv)
    if not os.path.isfile(a.ckpt):
        print('[check_checkpoint] not found: {}'.format(a.ckpt))
        return 1
    try:
        sd = extract_state_dict(_torch_load(a.ckpt))
    except Exception as e:
        print('[check_checkpoint] cannot read {}: {}'.format(a.ckpt, e))
        return 1
    dim = _embed_dim_of(sd)
    want = EMBED.get(a.backbone)
    n_bb = sum(1 for k in sd if k.startswith('backbone.'))
    n_head = sum(1 for k in sd if k.startswith('head.'))
    print('[check_checkpoint] {}: {} tensors ({} backbone, {} head), backbone embed_dim={}'.format(
        a.ckpt, len(sd), n_bb, n_head, dim))
    if dim is not None and want is not None and dim != want:
        print('[check_checkpoint] INCOMPATIBLE: checkpoint embed_dim {} but {} needs {}. '
              'Not loading it (e.g. ViT-S -> ViT-B is not allowed).'.format(dim, a.backbone, want))
        return 1
    if a.build:
        import argparse as _ap
        opt = _ap.Namespace(backbone=a.backbone, head=a.head or 'SingleBranch', head_pool='global', h=224, w=224,
                            nclasses=a.nclasses, droprate=0.5, num_bottleneck=512, block=1, load_from='',
                            backbone_pretrained=0)
        from models.taskflow import Model
        m = Model(opt)
        msd = m.state_dict()
        ok = sum(1 for k, v in sd.items() if k in msd and msd[k].shape == v.shape)
        mism = sum(1 for k, v in sd.items() if k in msd and msd[k].shape != v.shape)
        print('[check_checkpoint] would load {}/{} model tensors, {} shape mismatches, {} not in model'.format(
            ok, len(msd), mism, sum(1 for k in sd if k not in msd)))
    print('[check_checkpoint] compatible')
    return 0


if __name__ == '__main__':
    sys.exit(main())
