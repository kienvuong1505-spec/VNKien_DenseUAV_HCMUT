import os
import torch
import yaml
import random
import matplotlib.pyplot as plt
import numpy as np
import cv2
from shutil import copyfile, copytree, rmtree, ignore_patterns
import logging
from models.taskflow import make_model, extract_state_dict, _torch_load
import math
import json
import time


def get_logger(filename, verbosity=1, name=None, mode="w"):
    level_dict = {0: logging.DEBUG, 1: logging.INFO, 2: logging.WARNING}
    formatter = logging.Formatter(
        "[%(asctime)s][%(levelname)s] %(message)s"
    )
    logger = logging.getLogger(name)
    logger.setLevel(level_dict[verbosity])
    for h in list(logger.handlers):  # avoid duplicated lines when called twice
        logger.removeHandler(h)
    logger.propagate = False

    fh = logging.FileHandler(filename, mode)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    sh = logging.StreamHandler()
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    return logger


def copy_file_or_tree(path, target_dir):
    target_path = os.path.join(target_dir, path)
    if os.path.isdir(path):
        if os.path.exists(target_path):
            rmtree(target_path)
        copytree(path, target_path, ignore=ignore_patterns('__pycache__', '*.pyc'))
    elif os.path.isfile(path):
        copyfile(path, target_path)


def _yaml_safe(v):
    if isinstance(v, (str, bool, int, float)) or v is None:
        return v
    if isinstance(v, (list, tuple)):
        return [_yaml_safe(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _yaml_safe(x) for k, x in v.items()}
    if isinstance(v, np.generic):
        return v.item()
    return str(v)


def opt_to_dict(opt):
    return {k: _yaml_safe(v) for k, v in vars(opt).items()}


def copyfiles2checkpoints(opt):
    """Snapshot the code + opts.yaml next to the checkpoints (as the original repo does),
    so that `cd <output_dir> && python test.py ...` evaluates exactly the trained code."""
    dir_name = getattr(opt, 'output_dir', '') or os.path.join('checkpoints', opt.name)
    dir_abs = os.path.abspath(dir_name)
    os.makedirs(dir_abs, exist_ok=True)
    src_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for item in ['train.py', 'test.py', 'evaluate_gpu.py', 'evaluateDistance.py', 'datasets',
                 'losses', 'models', 'optimizers', 'tool', 'train_test_local.sh', 'run_colab.sh']:
        src = os.path.join(src_root, item)
        dst = os.path.join(dir_abs, item)
        if os.path.abspath(src) == os.path.abspath(dst):
            continue
        if os.path.isdir(src):
            if os.path.exists(dst):
                rmtree(dst)
            copytree(src, dst, ignore=ignore_patterns('__pycache__', '*.pyc'))
        elif os.path.isfile(src):
            copyfile(src, dst)

    # save opts
    with open(os.path.join(dir_abs, 'opts.yaml'), 'w') as fp:
        yaml.dump(opt_to_dict(opt), fp, default_flow_style=False)


def make_weights_for_balanced_classes(images, nclasses):
    count = [0] * nclasses
    for item in images:
        count[item[1]] += 1  # count the image number in every class
    weight_per_class = [0.] * nclasses
    N = float(sum(count))
    for i in range(nclasses):
        weight_per_class[i] = N/float(count[i])
    weight = [0] * len(images)
    for idx, val in enumerate(images):
        weight[idx] = weight_per_class[val[1]]
    return weight

# Get model list for resume


def get_model_list(dirname, key):
    if os.path.exists(dirname) is False:
        print('no dir: %s' % dirname)
        return None
    gen_models = [os.path.join(dirname, f) for f in os.listdir(dirname) if
                  os.path.isfile(os.path.join(dirname, f)) and key in f and ".pth" in f]
    if gen_models is None:
        return None
    gen_models.sort()
    last_model_name = gen_models[-1]
    return last_model_name

######################################################################
# Save model
# ---------------------------


def save_network(network, dirname, epoch_label):
    if not os.path.isdir('./checkpoints/'+dirname):
        os.mkdir('./checkpoints/'+dirname)
    if isinstance(epoch_label, int):
        save_filename = 'net_%03d.pth' % epoch_label
    else:
        save_filename = 'net_%s.pth' % epoch_label
    save_path = os.path.join('./checkpoints', dirname, save_filename)
    torch.save(network.cpu().state_dict(), save_path)
    if torch.cuda.is_available:
        network.cuda()


class UnNormalize(object):
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, tensor):
        """
        Args:
        :param tensor: tensor image of size (B,C,H,W) to be un-normalized
        :return: UnNormalized image
        """
        for t, m, s in zip(tensor, self.mean, self.std):
            t.mul_(s).add_(m)
        return tensor


def check_box(images, boxes):
    # Unorm = UnNormalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    # images = Unorm(images)*255
    images = images.permute(0, 2, 3, 1).cpu().detach().numpy()
    boxes = (boxes.cpu().detach().numpy()/16*255).astype(np.int)
    for img, box in zip(images, boxes):
        fig = plt.figure()
        ax = fig.add_subplot(111)
        plt.imshow(img)
        rect = plt.Rectangle(box[0:2], box[2]-box[0], box[3]-box[1])
        ax.add_patch(rect)
        plt.show()


######################################################################
#  Load model for resume
# ---------------------------
def load_network(opt):
    """Build the model from opts and load a trained checkpoint (strict).

    Works with the original raw state_dict (net_119.pth) and with the new
    checkpoints (last.pth / best.pth = {'model': state_dict, ...}).
    """
    save_filename = opt.checkpoint
    saved = (getattr(opt, 'load_from', ''), getattr(opt, 'backbone_pretrained', 1))
    opt.load_from = ''            # the trained checkpoint below overrides any init weights
    opt.backbone_pretrained = 0   # -> no ImageNet download at test time
    try:
        model = make_model(opt)
    finally:
        opt.load_from, opt.backbone_pretrained = saved
    # print('Load the model from %s' % save_filename)
    network = model
    state = extract_state_dict(_torch_load(save_filename))
    missing, unexpected = network.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError("Checkpoint {} does not match the model built from opts.yaml: "
                           "{} missing (e.g. {}), {} unexpected (e.g. {})".format(
                               save_filename, len(missing), missing[:3], len(unexpected), unexpected[:3]))
    print("[load_network] {}: loaded {} tensors (strict)".format(save_filename, len(state)))
    return network


def toogle_grad(model, requires_grad):
    for p in model.parameters():
        p.requires_grad_(requires_grad)


def update_average(model_tgt, model_src, beta):
    toogle_grad(model_src, False)
    toogle_grad(model_tgt, False)

    param_dict_src = dict(model_src.named_parameters())

    for p_name, p_tgt in model_tgt.named_parameters():
        p_src = param_dict_src[p_name]
        assert(p_src is not p_tgt)
        p_tgt.copy_(beta*p_tgt + (1. - beta)*p_src)

    toogle_grad(model_src, True)


def get_preds(outputs, outputs2):
    if isinstance(outputs, list):
        preds = []
        preds2 = []
        for out, out2 in zip(outputs, outputs2):
            preds.append(torch.max(out.data, 1)[1])
            preds2.append(torch.max(out2.data, 1)[1])
    else:
        _, preds = torch.max(outputs.data, 1)
        _, preds2 = torch.max(outputs2.data, 1)
    return preds, preds2


def calc_flops_params(model,
                      input_size_drone,
                      input_size_satellite,
                      ):
    from thop import profile, clever_format  # pip install thop (only needed here)
    inputs_drone = torch.randn(input_size_drone).cuda()
    inputs_satellite = torch.randn(input_size_satellite).cuda()
    total_ops, total_params = profile(
        model, (inputs_drone, inputs_satellite,), verbose=False)
    macs, params = clever_format([total_ops, total_params], "%.3f")
    return macs, params


def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = True
    random.seed(seed)


def Distance(lata, loga, latb, logb):
    # EARTH_RADIUS = 6371.0
    EARTH_RADIUS = 6378.137
    PI = math.pi
    # convert to radians
    lat_a = lata * PI / 180
    lat_b = latb * PI / 180
    a = lat_a - lat_b
    b = loga * PI / 180 - logb * PI / 180
    dis = 2 * math.asin(math.sqrt(math.pow(math.sin(a / 2), 2) + math.cos(lat_a)
                                  * math.cos(lat_b) * math.pow(math.sin(b / 2), 2)))

    distance = EARTH_RADIUS * dis * 1000
    return distance

######################################################################
# New helpers: checkpoints, AMP compatibility
# ---------------------------
def atomic_torch_save(obj, path):
    """Write to <path>.tmp then rename (safe on Google Drive if the runtime dies mid-write)."""
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def model_state_cpu(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items()}


def save_checkpoint(path, model, epoch, opt, optimizer=None, scheduler=None, scaler=None,
                    best_loss=None, extra=None):
    ckpt = dict(format='denseuav_mod_v1', epoch=int(epoch), model=model_state_cpu(model),
                best_loss=best_loss, config=opt_to_dict(opt), torch_version=torch.__version__,
                saved_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    if optimizer is not None:
        ckpt['optimizer'] = optimizer.state_dict()
    if scheduler is not None:
        ckpt['scheduler'] = scheduler.state_dict()
    if scaler is not None:
        ckpt['scaler'] = scaler.state_dict()
    if optimizer is not None:  # resume checkpoint -> also RNG states
        ckpt['rng'] = dict(torch=torch.get_rng_state(), numpy=np.random.get_state(),
                           python=random.getstate(),
                           cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    if extra:
        ckpt.update(extra)
    atomic_torch_save(ckpt, path)
    return path


def load_checkpoint_file(path):
    return _torch_load(path)


def restore_rng(rng):
    if not rng:
        return
    try:
        torch.set_rng_state(rng['torch'])
        np.random.set_state(rng['numpy'])
        random.setstate(rng['python'])
        if rng.get('cuda') is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng['cuda'])
    except Exception as e:  # RNG restore is best effort (e.g. different number of GPUs)
        print("[resume] could not restore RNG state: {}".format(e))


def make_grad_scaler(enabled):
    try:
        return torch.amp.GradScaler('cuda', enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_ctx(enabled):
    if not enabled:
        import contextlib
        return contextlib.nullcontext()
    try:
        return torch.autocast(device_type='cuda', dtype=torch.float16, enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.autocast(enabled=True)


def is_oom_error(e):
    oom_cls = getattr(torch.cuda, 'OutOfMemoryError', None)
    if oom_cls is not None and isinstance(e, oom_cls):
        return True
    return isinstance(e, RuntimeError) and 'out of memory' in str(e).lower()
