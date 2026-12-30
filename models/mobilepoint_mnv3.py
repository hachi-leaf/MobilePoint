"""MobilePoint: MobileNetV3-Large backbone (stride 8) + SuperPoint-style heads."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights


class MobilePoint(nn.Module):
    def __init__(self, pretrained=True, desc_dim=256, grid_size=8, adapt_dim=128):
        super().__init__()
        weights = MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        net = mobilenet_v3_large(weights=weights)
        feats = net.features[:7]  # output 40 channels at stride 8
        # Adapt the RGB stem to 1-channel grayscale by averaging pretrained filters.
        old = feats[0][0]
        new = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                        stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        feats[0][0] = new
        self.backbone = feats
        self.adapt = nn.Sequential(
            nn.Conv2d(40, adapt_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.det_head = nn.Sequential(
            nn.Conv2d(adapt_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, grid_size * grid_size + 1, kernel_size=1),
        )
        self.desc_head = nn.Sequential(
            nn.Conv2d(adapt_dim, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, desc_dim, kernel_size=1),
        )
        self.grid_size = grid_size

    def forward(self, x):
        """x: [B,1,H,W] -> logits [B,65,H/8,W/8], normalized desc [B,256,H/8,W/8]."""
        feat = self.adapt(self.backbone(x))
        semi = self.det_head(feat)
        raw_desc = self.desc_head(feat)
        desc = F.normalize(raw_desc, p=2, dim=1, eps=1e-12)
        return semi, desc, raw_desc

    def detector_logits(self, x):
        feat = self.adapt(self.backbone(x))
        return self.det_head(feat)

    def prob_map(self, x):
        """Full-resolution keypoint probability heatmap [B,H,W] (dustbin removed)."""
        logits = self.detector_logits(x)
        prob = F.softmax(logits, dim=1)[:, :-1]  # [B,64,H/8,W/8]
        return F.pixel_shuffle(prob, self.grid_size).squeeze(1)


def load_backbone_partial(model, ckpt_path, device='cpu'):
    """Load only matching backbone/head tensors from a checkpoint (e.g. stage-1 detector)."""
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and 'state_dict' in state:
        state = state['state_dict']
    own = model.state_dict()
    loaded = 0
    for k, v in state.items():
        if k in own and own[k].shape == v.shape:
            own[k] = v
            loaded += 1
    model.load_state_dict(own)
    return loaded
