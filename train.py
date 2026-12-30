"""Fine-tune a MobilePoint checkpoint on unlabeled images, not from scratch."""

import argparse
import copy
import hashlib
import importlib.util
import math
from pathlib import Path

import cv2
import torch
import yaml
from torch.utils.data import DataLoader

from models import create_model, model_path
from utils.dataloaders import ImagePairs, validation_pairs
from utils.loss import objective
from utils.metrics import evaluate, score


STAGES = {'mnv3': 'pinpoint', 'mnv4': 'refine'}
HYPS = Path(__file__).resolve().parent / 'data' / 'hyps'


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', '--model', choices=STAGES, required=True)
    parser.add_argument('--data', required=True, type=Path, help='Directory of training images, e.g. train2014')
    parser.add_argument('--val', type=Path, help='Disjoint validation directory, e.g. val2017')
    parser.add_argument('--weights', type=Path, help='Initial student .pt (default: released checkpoint)')
    parser.add_argument('--teacher', type=Path, help='MNv3: trusted local rpautrat/SuperPoint directory; '
                                                    'MNv4: optional MNv3 .pt (default: released MNv3)')
    parser.add_argument('--hyp', type=Path, help='Recipe YAML; only the final stage is executable')
    parser.add_argument('--steps', type=int, help='Total step limit; 0 means train until a plateau with --val')
    parser.add_argument('--batch-size', '--batch', dest='batch', type=int, help='Image pairs per optimizer step')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--interval', type=int, help='Steps between checkpoints and validation passes')
    parser.add_argument('--device', default='cpu', help='cpu, cuda or cuda:0')
    parser.add_argument('--project', type=Path, default=Path('runs/train'))
    parser.add_argument('--name', default='exp', help='New run name below --project')
    parser.add_argument('--resume', action='store_true', help='Restore the last checkpoint for this run')
    args = parser.parse_args()
    if args.arch == 'mnv3' and not args.teacher:
        parser.error('MNv3 requires --teacher pointing to a local rpautrat/SuperPoint checkout')
    if args.resume and args.weights:
        parser.error('Use either --resume or --weights, not both')
    if not args.name or Path(args.name).name != args.name or args.name == '..':
        parser.error('--name must be a single directory name')
    path = args.hyp or HYPS / f'hyp.{args.arch}.yaml'
    recipe = yaml.safe_load(path.read_text(encoding='utf-8'))
    if recipe['arch'] != args.arch:
        parser.error('Recipe architecture does not match --arch')
    hyp = recipe['stages'][STAGES[args.arch]].copy()
    for key in ('init', 'selected_step'):
        hyp.pop(key, None)  # Historical metadata, not run settings.
    for key in ('steps', 'batch', 'workers', 'lr', 'interval'):
        if getattr(args, key) is not None:
            hyp[key] = getattr(args, key)
    if not args.val and not hyp['steps']:
        parser.error('Provide --val for plateau stopping or a positive --steps for a fixed run')
    if min(hyp['steps'], hyp['workers']) < 0 or min(hyp['batch'], hyp['patience'], hyp['interval']) < 1:
        parser.error('Invalid step, batch, worker, patience or interval setting')
    if not all(math.isfinite(hyp[key]) and hyp[key] > 0 for key in ('temp', 'lr')):
        parser.error('Learning rate and temperature must be positive and finite')
    if not hyp.get('border', True) or any(hyp.get(k) for k in ('warm', 'tilt', 'eq', 'rel', 'det_only')):
        parser.error('Only the final full-network, border-supervised recipe is supported')
    return args, hyp


def load_teacher(arch, path):
    if arch == 'mnv4':
        return create_model('mnv3', weights=path or model_path('mnv3'))

    # Only execute code from a trusted checkout explicitly supplied by the user.
    source = path / 'superpoint_pytorch.py'
    weights = path / 'weights' / 'superpoint_v6_from_tf.pth'
    if not source.is_file() or not weights.is_file():
        raise FileNotFoundError(f'--teacher must contain {source.name} and weights/{weights.name}')
    expected = 'cd5d19a5061848e248c17728878ea166b66512076d43c77dbcf27f4a88a56084'
    if hashlib.sha256(weights.read_bytes()).hexdigest() != expected:
        raise ValueError(f'Unexpected SHA-256 for {weights.name}')
    spec = importlib.util.spec_from_file_location('superpoint_pytorch', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    teacher = module.SuperPoint()
    teacher.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
    return teacher


@torch.no_grad()
def update_ema(ema, net, step):
    weight = max(0.005, 1 / (step + 1))
    for old, new in zip(ema.parameters(), net.parameters()):
        old.lerp_(new, weight)
    for old, new in zip(ema.buffers(), net.buffers()):
        if old.is_floating_point():
            old.lerp_(new, 0.025)
        else:
            old.copy_(new)


def save(state, path):
    tmp = path.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(path)


def train(args, hyp):
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(hyp['seed'])
    device = torch.device(args.device)
    cuda = device.type == 'cuda'
    amp = cuda and torch.cuda.is_bf16_supported()
    output = args.project / args.name / 'weights'
    last = output / 'last.pt'
    if output.exists() and not args.resume:
        raise FileExistsError(f'{output} exists; choose another --name or use --resume')
    pairs = ImagePairs(args.data, hyp['seed'])
    if len(pairs) < hyp['batch']:
        raise ValueError(f'Only {len(pairs)} training images; lower --batch-size')
    teacher = load_teacher(args.arch, args.teacher).eval().requires_grad_(False)
    teacher.to(device, memory_format=torch.channels_last)
    net = create_model(args.arch, weights=last if args.resume else args.weights or model_path(args.arch))
    net.train().to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(net.parameters(), lr=hyp['lr'], fused=cuda)
    step = stale = drops = 0
    best = anchor = -1.0
    if args.resume:
        state = torch.load(last, map_location='cpu', weights_only=True)
        if state['arch'] != args.arch or state['validated'] != bool(args.val) or state['hyp'] != hyp:
            raise ValueError('Resume requires the same architecture, validation mode and hyperparameters')
        net.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step, best, anchor, stale, drops = (state[k] for k in ('step', 'best', 'anchor', 'stale', 'drops'))
        if step == hyp['steps'] or stale >= hyp['patience']:
            raise ValueError('This run has finished; use --weights and a new --name to fine-tune further')
    dev = validation_pairs(args.val, pairs.files, args.arch) if args.val else None
    reference = evaluate(teacher, dev) if dev and args.arch == 'mnv4' else None
    loader = DataLoader(pairs, batch_size=hyp['batch'], shuffle=True, drop_last=True, pin_memory=cuda,
                        num_workers=hyp['workers'], persistent_workers=hyp['workers'] > 0,
                        generator=torch.Generator().manual_seed(hyp['seed'] + step))
    output.mkdir(parents=True, exist_ok=args.resume)
    delta = 0.0015 if args.arch == 'mnv4' else 0.001
    print(f"{args.arch} {STAGES[args.arch]}: {len(pairs)} images, batch={hyp['batch']}, device={device}")
    while True:
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            batch = [v.to(device, non_blocking=True) for v in batch]
            loss, values = objective(net, teacher, batch, args.arch, hyp, amp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            update_ema(ema, net, step)
            if step == 1 or step % 100 == 0 or step == hyp['steps']:
                details = ' '.join(f'{v:.5f}' for v in values.tolist())
                print(f'Step {step} loss/heat/kd/sparse/dense/rep/align: {details}', flush=True)
            stop = step == hyp['steps']
            if step % hyp['interval'] and not stop:
                continue

            checkpoint = dict(arch=args.arch, step=step, state_dict=ema.state_dict(), hyp=hyp)
            if dev:
                result = evaluate(ema, dev)
                rank = score(result, reference)
                if not math.isfinite(rank) or rank <= 0:
                    raise ValueError(f'Invalid development score: {result}')
                precision, correct = result['overall']
                print(f'Step {step} precision={precision:.2%} correct/pair={correct:.2f} score={rank:.6f}', flush=True)
                if rank > best:
                    best = rank
                    save(checkpoint, output / 'best.pt')
                if best >= anchor + delta:
                    anchor, stale = best, 0
                else:
                    stale += 1
                if not stop and stale >= hyp['patience']:
                    if drops == 2:
                        stop = True
                    else:
                        stale, drops = 0, drops + 1
                        optimizer.param_groups[0]['lr'] *= 0.5
                        print(f"Step {step} lr={optimizer.param_groups[0]['lr']:.6g}")
            checkpoint.update(model=net.state_dict(), optimizer=optimizer.state_dict(), validated=bool(dev),
                              best=best, anchor=anchor, stale=stale, drops=drops)
            save(checkpoint, last)
            if stop:
                print(f'Last EMA and training state: {last}')
                return


if __name__ == '__main__':
    train(*parse_args())
