import os
from torchvision import transforms
from .Dataloader_University import Sampler_University, Dataloader_University, train_collate_fn
from .autoaugment import ImageNetPolicy
import torch
from .queryDataset import RotateAndCrop, RandomCrop, RandomErasing
from .geo_utils import build_geo_meta, default_gps_file
from .geo_sampler import GeoNeighborBatchSampler


def has_geo_loss(opt):
    if float(getattr(opt, 'cont_weight', 0.0) or 0.0) > 0:
        return True
    loss_cfg = getattr(opt, 'loss_cfg', None) or {}
    return bool((loss_cfg.get('continuous') or {}).get('enabled'))


def resolve_sampler(opt):
    """'auto' -> geo when the continuity loss is on, else the original random sampler."""
    sampler = getattr(opt, 'sampler', 'auto') or 'auto'
    if sampler == 'auto':
        sampler = 'geo' if has_geo_loss(opt) else 'random'
    if sampler not in ('random', 'geo'):
        raise ValueError("unknown --sampler {} (expected auto|random|geo)".format(sampler))
    return sampler


def make_dataset(opt):
    transform_train_list = []
    transform_satellite_list = []
    if "uav" in opt.rr:
        transform_train_list.append(RotateAndCrop(0.5))
    if "satellite" in opt.rr:
        transform_satellite_list.append(RotateAndCrop(0.5))
    transform_train_list += [
        transforms.Resize((opt.h, opt.w), interpolation=3),
        transforms.Pad(opt.pad, padding_mode='edge'),
        transforms.RandomHorizontalFlip(),
    ]

    transform_satellite_list += [
        transforms.Resize((opt.h, opt.w), interpolation=3),
        transforms.Pad(opt.pad, padding_mode='edge'),
        transforms.RandomHorizontalFlip(),
    ]

    transform_val_list = [
        transforms.Resize(size=(opt.h, opt.w),
                          interpolation=3),  # Image.BICUBIC
    ]

    if "uav" in opt.ra:
        transform_train_list = transform_train_list + \
            [transforms.RandomAffine(180)]
    if "satellite" in opt.ra:
        transform_satellite_list = transform_satellite_list + \
            [transforms.RandomAffine(180)]

    if "uav" in opt.re:
        transform_train_list = transform_train_list + \
            [RandomErasing(probability=opt.erasing_p)]
    if "satellite" in opt.re:
        transform_satellite_list = transform_satellite_list + \
            [RandomErasing(probability=opt.erasing_p)]

    if "uav" in opt.cj:
        transform_train_list = transform_train_list + \
            [transforms.ColorJitter(brightness=0.5, contrast=0.1, saturation=0.1,
                                    hue=0)]
    if "satellite" in opt.cj:
        transform_satellite_list = transform_satellite_list + \
            [transforms.ColorJitter(brightness=0.5, contrast=0.1, saturation=0.1,
                                    hue=0)]

    if opt.DA:
        transform_train_list = [ImageNetPolicy()] + transform_train_list

    last_aug = [
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ]

    transform_train_list += last_aug
    transform_satellite_list += last_aug
    transform_val_list += last_aug

    print(transform_train_list)
    print(transform_satellite_list)

    data_transforms = {
        'train': transforms.Compose(transform_train_list),
        'val': transforms.Compose(transform_val_list),
        'satellite': transforms.Compose(transform_satellite_list)}

    # custom Dataset
    image_datasets = Dataloader_University(
        opt.data_dir, transforms=data_transforms)

    # ---- TRAIN GPS metadata (new): needed by the geo sampler / continuity loss ----
    sampler_type = resolve_sampler(opt)
    opt.sampler_resolved = sampler_type
    gps_file = getattr(opt, 'gps_file', '') or default_gps_file(opt.data_dir)
    need_geo = sampler_type == 'geo' or has_geo_loss(opt)
    geo_meta = None
    if need_geo or os.path.isfile(gps_file):
        if not os.path.isfile(gps_file):
            raise FileNotFoundError(
                "TRAIN GPS file not found: {} (needed by --sampler geo / continuous loss). "
                "Pass --gps_file <DenseUAV>/Dense_GPS_train.txt".format(gps_file))
        if 'test' in os.path.basename(gps_file).lower():
            raise ValueError("Refusing to use a TEST GPS file for training: {}".format(gps_file))
        geo_meta = build_geo_meta(gps_file, image_datasets.cls_names,
                                  radius_m=getattr(opt, 'geo_radius', 60.0),
                                  min_dist_m=getattr(opt, 'geo_min_dist', 1.0),
                                  split='train', gps_order=getattr(opt, 'gps_order', 'auto'))
        if need_geo and geo_meta.report['n_classes_with_gps'] == 0:
            raise ValueError("no TRAIN class could be matched to {}".format(gps_file))
        opt.gps_file = gps_file
    image_datasets.geo_meta = geo_meta

    if sampler_type == 'geo':
        samper = GeoNeighborBatchSampler(
            len(image_datasets), geo_meta.neighbors, batch_size=opt.batchsize,
            sample_num=opt.sample_num, batch_ratio=getattr(opt, 'geo_batch_ratio', 1.0),
            group_size=getattr(opt, 'geo_group_size', 2), partner=getattr(opt, 'geo_partner', 'uniform'),
            neighbor_dists=geo_meta.neighbor_dists, seed=getattr(opt, 'seed', 666))
        print("[Sampler] " + samper.describe())
    else:
        samper = Sampler_University(
            image_datasets, batchsize=opt.batchsize, sample_num=opt.sample_num)
        print("[Sampler] original Sampler_University (random classes)")
    # dedicated generator -> worker seeds (augmentation) do not depend on the model init
    generator = torch.Generator()
    generator.manual_seed(int(getattr(opt, 'seed', 666)))
    dataloaders = torch.utils.data.DataLoader(image_datasets, batch_size=opt.batchsize,
                                              sampler=samper, num_workers=opt.num_worker, pin_memory=True,
                                              collate_fn=train_collate_fn, generator=generator)
    dataset_sizes = {x: len(image_datasets) *
                     opt.sample_num for x in ['satellite', 'drone']}
    class_names = image_datasets.cls_names
    return dataloaders, class_names, dataset_sizes
