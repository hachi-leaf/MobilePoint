"""Detector distillation, descriptor matching and localization for paired views."""

import torch
import torch.nn.functional as F


def point_map(logits):
    return F.pixel_shuffle(logits.softmax(1)[:, :64], 8)[:, 0]


def _inverse(matrix):
    a, b, c = matrix.unbind(1)
    u, v, w = torch.linalg.cross(b, c), torch.linalg.cross(c, a), torch.linalg.cross(a, b)
    return torch.stack([u, v, w], -1) / (a * u).sum(-1)[:, None, None]


def _xy(indices, width):
    return torch.stack((indices % width, indices // width), -1).float()


def _project(xy, matrix):
    q = F.pad(xy, (0, 1), value=1.0) @ matrix.transpose(1, 2)
    return q[..., :2] / q[..., 2:].clamp_min(0.01)


def _sample(image, grid):
    return F.grid_sample(image[:, None], grid[:, None], align_corners=False)[:, 0, 0]


@torch.no_grad()
def anchors(prob, mask):
    peaks = prob == F.max_pool2d(prob[:, None], 9, 1, 4)[:, 0]
    scores = prob.masked_fill(~peaks | (mask < 0.5), 0).flatten(1)
    values, indices = scores.topk(320, dim=1)
    return torch.zeros_like(scores).scatter_(1, indices, (values > 0.001).float()).view_as(prob)


@torch.no_grad()
def _pairs(matrix, points, mask, max_points, randomize):
    """Select visible projections before capping the number of descriptor pairs."""
    _, h, w = points.shape
    interior = points[:, 8:-8, 8:-8].flatten(1)
    k = min(max_points, interior.size(1))
    scores, indices = interior.topk(min(max(512, k), interior.size(1)), sorted=False)
    src = _xy(indices, w - 16) + 8
    mapped = F.pad(src, (0, 1), value=1.0) @ matrix.transpose(1, 2)
    z = mapped[..., 2]
    valid = torch.isfinite(z) & (z.abs() > 1e-6)
    dst = mapped[..., :2] / torch.where(valid, z, 1.0)[..., None]
    x, y = dst.unbind(-1)
    valid &= (scores > 0) & (x >= 8) & (x < w - 8) & (y >= 8) & (y < h - 8)
    dst = dst.masked_fill(~valid[..., None], 0.0)
    # Masks live at integer pixel centers; descriptors at stride-8 cell centers.
    grid = (dst + 0.5) / dst.new_tensor([w / 2, h / 2]) - 1
    valid &= _sample(mask, grid) >= 0.9999
    priority = valid.float()
    if randomize:
        priority += 0.5 * torch.rand_like(priority)
    keep = priority.topk(k, sorted=False).indices
    indices = keep[..., None].expand(-1, -1, 2)
    return src.gather(1, indices), dst.gather(1, indices), valid.gather(1, keep)


def metric_loss(desc_a, desc_b, matrix, keypoints, mask, *, max_points=256, temperature=0.08):
    """Symmetric within-image InfoNCE. Exclude near-neighbors in either view."""
    batch, h, w = keypoints.shape

    def features(raw, xy):
        unit = F.normalize(raw.float(), dim=1, eps=1e-6)
        grid = xy / xy.new_tensor([w / 2, h / 2]) - 1
        sampled = F.grid_sample(unit, grid[:, None], align_corners=False)
        return F.normalize(sampled[:, :, 0], dim=1, eps=1e-6)

    with torch.autocast(device_type=desc_a.device.type, enabled=False):
        src, dst, valid = _pairs(matrix, keypoints, mask, max_points, torch.is_grad_enabled())
        allowed = valid[:, :, None] & valid[:, None, :]
        for xy in (src, dst):
            allowed &= (xy[:, :, None] - xy[:, None, :]).square().sum(-1) >= 8 ** 2
        active = allowed.any(dim=2)
        # A padded anchor keeps one finite logit, giving exactly zero loss.
        allowed.diagonal(dim1=1, dim2=2).fill_(True)
        logits = features(desc_a, src).transpose(1, 2) @ features(desc_b, dst) / temperature
        logits = logits.masked_fill(~allowed, -torch.inf)
        labels = torch.arange(logits.size(1), device=logits.device).expand(batch, -1)
        ab = F.cross_entropy(logits.transpose(1, 2), labels, reduction='none')
        ba = F.cross_entropy(logits, labels, reduction='none')
        return (ab + ba).sum() / (2 * active.sum().clamp_min(1))


def descriptor_loss(desc_a, desc_b, matrix, mask):
    """Dense stride-8 hinge loss with row and column normalization."""
    batch, _, h, w = desc_a.shape
    ys = torch.arange(h, device=matrix.device, dtype=torch.float32)
    xs = torch.arange(w, device=matrix.device, dtype=torch.float32)
    y, x = torch.meshgrid(ys, xs, indexing='ij')
    centers = torch.stack((x, y), -1).reshape(-1, 2) * 8 + 4
    warped = torch.einsum('bij,nj->bni', matrix, F.pad(centers, (0, 1), value=1.0))
    z = warped[..., 2:]
    xy = warped[..., :2] / torch.where(z.abs() > 1e-6, z, torch.ones_like(z))
    x, y = xy.unbind(-1)
    src = (z[..., 0].abs() > 1e-6) & (x >= 0) & (x < w * 8) & (y >= 0) & (y < h * 8)
    dst = F.avg_pool2d(mask[:, None], 8, 8).flatten(1) >= 0.9999
    valid = src[:, :, None] & dst[:, None, :]
    distance = torch.cdist(xy, centers.expand(batch, -1, -1), compute_mode='donot_use_mm_for_euclid_dist')
    a, b = [F.normalize(t.flatten(2), dim=1) for t in (desc_a, desc_b)]
    dot = torch.bmm(a.transpose(1, 2), b).relu().masked_fill(~valid, 0.0)
    dot = F.normalize(F.normalize(dot, dim=2, eps=1e-6), dim=1, eps=1e-6)
    loss = torch.where(distance <= 7.5, 0.05 * (1 - dot).relu(), (dot - 0.2).relu())
    return 10000 * loss.masked_fill(~valid, 0.0).sum() / valid.sum().clamp_min(1)


def repeat_loss(pa, pb, a, b, matrix, va, vb):
    """Encourage detections near projected teacher peaks in both directions."""
    _, h, w = pa.shape
    kernel = pa.new_tensor([0.061, 0.34, 0.76, 1, 0.76, 0.34, 0.061])
    kernel = torch.outer(kernel, kernel)[None, None]

    def direction(src, dst, transform, mask):
        values, indices = src.flatten(1).topk(320, dim=1)
        target = _project(_xy(indices, w), transform)
        grid = (target + 0.5) / target.new_tensor([w / 2, h / 2]) - 1
        valid = (_sample(mask, grid) > 0.999) & (values > 0)
        mass = F.conv2d(dst[:, None], kernel, padding=3)
        sampled = _sample(mass[:, 0], grid)
        return -((sampled + 1e-4).clamp_max(1).log() * valid).sum() / valid.sum().clamp_min(1)

    return 0.5 * (direction(a, pb, matrix, vb) + direction(b, pa, _inverse(matrix), va))


def local_alignment(pa, pb, matrix, va, vb):
    """Detach student peak coordinates, then train the opposite 11 x 11 patch."""
    batch, h, w = pa.shape
    prob = torch.cat((pa, pb))
    valid = torch.cat((va, vb))
    with torch.no_grad():
        peaks = prob == F.max_pool2d(prob[:, None], 9, 1, 4)[:, 0]
        scores, indices = prob.masked_fill(~peaks | (valid < 0.99), 0).flatten(1).topk(160, dim=1)
        target = _project(_xy(indices, w), torch.cat((matrix, _inverse(matrix))))
        scale = target.new_tensor([w / 2, h / 2])
        center = (target + 0.5) / scale - 1
        support = _sample(valid.roll(batch, 0), center)
        inside = (support > 0.999) & (scores > 0.002) & (target > 6).all(2) & (target < 2 * scale - 7).all(2)
        axis = torch.arange(-5, 6, device=pa.device)
        y, x = torch.meshgrid(axis, axis, indexing='ij')
        delta = torch.stack((x, y), -1).float().reshape(1, 1, -1, 2)
        grid = center[:, :, None] + delta / scale
        prior = torch.exp(-delta.square().sum(-1) / (2 * 1.25 ** 2))
    sample = F.grid_sample(prob.roll(batch, 0)[:, None], grid, align_corners=False)[:, 0]
    mass = (sample * prior).sum(-1)
    loss = (sample.sum(-1) + 0.025).log() - (mass + 0.001).log()
    return (loss * inside).sum() / inside.sum().clamp_min(1)


def objective(net, teacher, batch, arch, hyp, amp=False):
    """Final-stage objective. Only MNv4 aligns its descriptor basis to the teacher."""
    a, b, matrix, va, vb, overlap, clean = batch
    images = torch.cat((a, b)).contiguous(memory_format=torch.channels_last)
    with torch.autocast(images.device.type, dtype=torch.bfloat16, enabled=amp):
        with torch.no_grad():
            if arch == 'mnv3':
                guide_images = torch.cat((clean, b)).contiguous(memory_format=torch.channels_last)
                guide = teacher.detector(teacher.backbone(guide_images))
            else:
                guide, unit, _ = teacher(images)
        logits, _, raw = net(images)
    logits, raw, guide = logits.float(), raw.float(), guide.float()
    visible = F.avg_pool2d(torch.cat((va, vb))[:, None], 8, 8) >= 0.75
    target = guide.softmax(1) * visible
    target[:, 64:] += ~visible  # Teach the dustbin class at padded boundaries.
    heat = F.kl_div(logits.log_softmax(1), target, reduction='none').sum(1).mean()
    kd = heat.new_zeros(())
    if arch == 'mnv4':
        cos = 1 - (F.normalize(raw, dim=1) * unit.float()).sum(1)
        kd = (cos * visible[:, 0]).sum() / visible.sum().clamp_min(1)
    qa, qb = point_map(guide).chunk(2)
    peaks_a, peaks_b = anchors(qa, va), anchors(qb, vb)
    pa, pb = point_map(logits).chunk(2)
    da, db = raw.chunk(2)
    sparse = metric_loss(da, db, matrix, peaks_a, overlap, temperature=hyp['temp'])
    dense = descriptor_loss(da, db, matrix, overlap) if hyp['dense'] else heat.new_zeros(())
    rep = repeat_loss(pa, pb, peaks_a, peaks_b, matrix, va, vb) if hyp['rep'] else heat.new_zeros(())
    align = local_alignment(pa, pb, matrix, va, vb) if hyp['align'] else heat.new_zeros(())
    loss = (heat + hyp.get('kd', 0) * kd + hyp['sparse'] * sparse + hyp['dense'] * dense
            + hyp['rep'] * rep + hyp['align'] * align)
    return loss, torch.stack((loss, heat, kd, sparse, dense, rep, align)).detach()
