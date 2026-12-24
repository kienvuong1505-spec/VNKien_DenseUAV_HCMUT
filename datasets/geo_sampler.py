# -*- coding: utf-8 -*-
"""Neighbourhood-aware sampler for ContinuousLoss.

The original ``Sampler_University`` draws classes uniformly at random, so a
batch of 16 classes out of 2256 contains on average ~0.5 pairs of satellite
tiles that are geographically close (< 60 m).  ContinuousLoss needs such
pairs in EVERY batch, therefore this sampler builds each batch as

    n_groups x [seed class + (group_size-1) GPS neighbours within radius]
    + random classes for the remaining slots.

Guarantees (checked by tests/test_modified_denseuav.py and tests/test_geo_sampler.py):
  * every batch has exactly ``batch_size`` DISTINCT class indices
    (required by the original hard-mining triplet losses, which reshape the
    positive/negative masks with ``view(N, -1)``);
  * the number of batches per epoch equals floor(num_classes*sample_num/batch_size),
    i.e. the same training budget as the original sampler (whose last
    incomplete batch is skipped by train.py);
  * each class is used about once per epoch (partners are taken from classes
    not used yet in the epoch whenever possible, re-use is counted);
  * deterministic given (seed, epoch) -> identical batches after a resume and
    across experiments that use the same seed.

The sampler yields a flat stream of indices; the DataLoader (batch_size=B)
cuts it into the planned batches.
"""
from __future__ import print_function

import numpy as np


class GeoNeighborBatchSampler(object):
    """Epoch-level permutation (without replacement) with GPS neighbour groups."""

    def __init__(self, num_classes, neighbors, batch_size, sample_num=1,
                 batch_ratio=1.0, group_size=2, partner='uniform',
                 neighbor_dists=None, seed=666):
        if batch_size < 2:
            raise ValueError("Geo sampler needs batch_size >= 2 to form neighbour pairs")
        if num_classes < batch_size:
            raise ValueError("num_classes ({}) < batch_size ({})".format(num_classes, batch_size))
        if group_size < 2:
            raise ValueError("geo_group_size must be >= 2")
        self.num_classes = int(num_classes)
        self.neighbors = [np.asarray(nb, dtype=np.int64) for nb in neighbors]
        self.neighbor_dists = None if neighbor_dists is None else \
            [np.asarray(d, dtype=np.float64) for d in neighbor_dists]
        self.batch_size = int(batch_size)
        self.sample_num = int(sample_num)
        self.batch_ratio = float(batch_ratio)
        self.group_size = int(min(group_size, batch_size))
        n_groups = int(round(self.batch_size * self.batch_ratio / self.group_size))
        self.n_groups = max(1, min(n_groups, self.batch_size // self.group_size))
        if partner not in ('uniform', 'inverse'):
            raise ValueError("partner must be 'uniform' or 'inverse'")
        if partner == 'inverse' and self.neighbor_dists is None:
            raise ValueError("partner='inverse' needs neighbor_dists")
        self.partner = partner
        self.seed = int(seed)
        self.num_batches = max(1, (self.num_classes * self.sample_num) // self.batch_size)
        self.epoch = 0
        self.last_plan_stats = {}

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def __len__(self):
        return self.num_batches * self.batch_size

    def __iter__(self):
        batches, stats = self.plan_epoch(self.epoch)
        self.last_plan_stats = stats
        self.epoch += 1  # in case set_epoch() is not called
        for b in batches:
            for idx in b:
                yield int(idx)

    def _select_partners(self, rng, seed_c, mask, k):
        cand = self.neighbors[seed_c][mask]
        if self.partner == 'inverse':
            w = 1.0 / np.maximum(self.neighbor_dists[seed_c][mask], 1.0)
            w = w / w.sum()
            return rng.choice(cand, size=k, replace=False, p=w)
        return rng.choice(cand, size=k, replace=False)

    def describe(self):
        return ("GeoNeighborBatchSampler(batch={}, groups/batch={}, group_size={}, partner={}, "
                "batches/epoch={}, with_replacement=False)".format(
                    self.batch_size, self.n_groups, self.group_size, self.partner, self.num_batches))

    def plan_epoch(self, epoch):
        rng = np.random.default_rng([self.seed, int(epoch), 7919])
        n = self.num_classes
        state = dict(pool=rng.permutation(n), ptr=0, rounds=1)
        used = np.zeros(n, dtype=bool)
        deferred = []
        n_reused = 0
        n_groups_formed = 0
        n_partner_short = 0
        seen = np.zeros(n, dtype=np.int64)

        def pool_next():
            if state['ptr'] >= len(state['pool']):
                # every class used once -> start a new round (only with sample_num > 1
                # or heavy partner re-use)
                state['pool'] = rng.permutation(n)
                state['ptr'] = 0
                state['rounds'] += 1
                used[:] = False
            c = int(state['pool'][state['ptr']])
            state['ptr'] += 1
            return c

        batches = []
        for _ in range(self.num_batches):
            batch = []
            in_batch = set()

            # 1) neighbour groups
            for _g in range(self.n_groups):
                room = self.batch_size - len(batch)
                if room < 2:
                    break
                seed_c = None
                tries = 0
                while tries < 4 * n:
                    tries += 1
                    c = pool_next()
                    if used[c] or c in in_batch:
                        continue
                    nb = self.neighbors[c]
                    if nb.size and any(int(j) not in in_batch for j in nb):
                        seed_c = c
                        break
                    deferred.append(c)  # no usable neighbour now -> random filler later
                if seed_c is None:
                    break
                k = min(self.group_size - 1, room - 1)
                nb = self.neighbors[seed_c]
                cand_mask = np.array([int(j) not in in_batch for j in nb], dtype=bool)
                fresh_mask = cand_mask & (~used[nb])
                mask = fresh_mask if fresh_mask.sum() >= k else cand_mask
                cand = nb[mask]
                if cand.size < k:
                    n_partner_short += 1
                    k = int(cand.size)
                partners = self._select_partners(rng, seed_c, mask, k)
                for c in [seed_c] + [int(p) for p in partners]:
                    if used[c]:
                        n_reused += 1
                    used[c] = True
                    batch.append(c)
                    in_batch.add(c)
                n_groups_formed += 1

            # 2) random fill (deferred classes first, then the shuffled pool)
            guard = 0
            while len(batch) < self.batch_size:
                guard += 1
                if guard > 8 * n:
                    raise RuntimeError("GeoNeighborBatchSampler could not fill a batch")
                if deferred:
                    c = deferred.pop(0)
                else:
                    c = pool_next()
                if used[c] or c in in_batch:
                    continue
                used[c] = True
                batch.append(c)
                in_batch.add(c)
            seen[batch] += 1
            batches.append(batch)

        stats = dict(epoch=int(epoch), num_batches=len(batches),
                     groups_formed=int(n_groups_formed),
                     groups_planned=int(self.n_groups * len(batches)),
                     partner_short=int(n_partner_short), reused=int(n_reused),
                     coverage=float((seen > 0).mean()), rounds=int(state['rounds']))
        return batches, stats
