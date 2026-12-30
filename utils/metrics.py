"""Rank EMA checkpoints on synthetic warps of held-out development images."""

import math

import torch
import torch.nn.functional as F

from .loss import point_map


def _extract(logits, descriptors):
    prob = point_map(logits.float())
    _, h, w = prob.shape
    peaks = prob == F.max_pool2d(prob[:, None], 9, 1, 4)[:, 0]
    peaks[:, :4] = peaks[:, -4:] = False
    peaks[:, :, :4] = peaks[:, :, -4:] = False
    scores, indices = prob.masked_fill(~peaks, 0).flatten(1).topk(500, dim=1)
    xy = torch.stack((indices % w, indices // w), -1).float()
    grid = xy / xy.new_tensor([w / 2, h / 2]) - 1
    feats = F.grid_sample(descriptors.float(), grid[:, None], align_corners=False)
    return scores > 0, xy, F.normalize(feats[:, :, 0], dim=1)


@torch.inference_mode()
def evaluate(net, data, batch_size=4):
    """Count mutual nearest neighbors first, then apply the 3 px criterion."""
    device = next(net.parameters()).device
    images, matrices = data
    counts = []
    for pairs, matrix in zip(images.split(batch_size), matrices.split(batch_size)):
        x = pairs.transpose(0, 1).flatten(0, 1)[:, None]
        x = x.to(device, dtype=torch.float32, memory_format=torch.channels_last) / 255
        valid, points, descriptors = _extract(*net(x)[:2])
        a, b = points.chunk(2)
        u, v = descriptors.chunk(2)
        ma, mb = valid.chunk(2)
        sim = u.transpose(1, 2) @ v
        sim.masked_fill_(~(ma[:, :, None] & mb[:, None, :]), -2.0)
        j, k = sim.argmax(2), sim.argmax(1)
        keep = ma & mb.gather(1, j) & (k.gather(1, j) == torch.arange(500, device=device))
        pred = F.pad(a, (0, 1), value=1.0) @ matrix.to(device).transpose(1, 2)
        target = b.gather(1, j[..., None].expand(-1, -1, 2))
        error = torch.linalg.vector_norm(pred[..., :2] / pred[..., 2:] - target, dim=2)
        correct = keep & (error <= 3)
        counts.append(torch.stack((keep.sum(1), correct.sum(1)), dim=1))
    rows = torch.cat(counts).cpu()

    def stats(selected):
        matches, correct = selected.sum(0).tolist()
        return correct / max(1, matches), correct / len(selected)

    # Each block of six pairs contains two viewpoint changes, at offsets 1 and 5.
    view = rows.reshape(-1, 6, 2)[:, (1, 5)].reshape(-1, 2)
    return {'overall': stats(rows), 'view': stats(view)}


def score(result, reference=None):
    """Normalize MNv3 against its fixed reference, MNv4 against the frozen MNv3."""
    precision, correct = result['overall']
    if reference is None:
        p, q = precision / 0.865960257, correct / 303.911458
        return 0.5 * min(p, q) + 0.5 * math.sqrt(p * q)
    if min(*reference['view'], *reference['overall']) <= 0:
        raise ValueError('The MNv3 teacher has no correct matches on the development split')
    p = result['view'][0] / reference['view'][0]
    q = result['view'][1] / reference['view'][1]
    a = precision / reference['overall'][0]
    b = correct / reference['overall'][1]
    return 0.6 * min(p, q) + 0.2 * math.sqrt(p * q) + 0.2 * math.sqrt(a * b)
