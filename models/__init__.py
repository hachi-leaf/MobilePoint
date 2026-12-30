"""Construct the original, unmodified MobilePoint networks without downloads."""
from pathlib import Path

import torch


def model_path(arch, suffix='.pt'):
    """Path to a bundled artifact, independent of the process working directory."""
    if arch not in ('mnv3', 'mnv4') or suffix not in ('.pt', '.onnx', '.bin'):
        raise ValueError('Expected mnv3/mnv4 and .pt/.onnx/.bin')
    folder = Path(__file__).resolve().parent / f'MobilePoint-MNv{arch[-1]}'
    return folder / f'mobilepoint_{arch}_1x1x448x640{suffix}'


def create_model(arch, weights=None):
    """Build on CPU. Explicitly call .eval() when using the model for inference."""
    if arch == 'mnv3':
        from .mobilepoint_mnv3 import MobilePoint
        net = MobilePoint(pretrained=False)
    elif arch == 'mnv4':
        from .mobilepoint_mnv4 import MobilePointV4
        net = MobilePointV4()
    else:
        raise ValueError('Expected --arch mnv3 or mnv4')
    if weights is not None:
        checkpoint = torch.load(weights, map_location='cpu', weights_only=True)
        state = checkpoint.get('state_dict', checkpoint)
        net.load_state_dict(state, strict=True)
    return net
