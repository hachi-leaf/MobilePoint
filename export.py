"""Export a static FP32 MobilePoint with two outputs and validate it on CPU."""

import argparse
import io
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from models import create_model, model_path


class ExportModel(torch.nn.Module):
    def __init__(self, network, normalize):
        super().__init__()
        self.network = network
        self.normalize = normalize

    def forward(self, image):
        logits, unit, raw = self.network(image)
        return logits, unit if self.normalize else raw


@torch.inference_mode()
def export(arch, weights, destination, normalize):
    if destination.exists():
        raise FileExistsError(f'Choose a new path; refusing to overwrite {destination}')
    if destination.suffix.lower() != '.onnx':
        raise ValueError('Expected an .onnx destination')
    destination.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    network = ExportModel(create_model(arch, weights=weights), normalize).eval()
    shape = (1, 1, 448, 640)
    image = torch.rand(shape, generator=torch.Generator().manual_seed(713))
    # Export in memory first so a failed validation cannot replace a working model.
    buffer = io.BytesIO()
    torch.onnx.export(network, image, buffer, opset_version=11, dynamo=False,
                      input_names=['image'], output_names=['semi', 'desc'],
                      do_constant_folding=True)
    graph = onnx.load_model_from_string(buffer.getvalue())
    onnx.helper.set_model_props(graph, {'architecture': arch, 'desc_normalized': str(normalize).lower(),
                                       'image': 'NCHW, grayscale float32 [0, 1]'})
    onnx.checker.check_model(graph)
    data = graph.SerializeToString()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(data, sess_options=options, providers=['CPUExecutionProvider'])
    for test in (image, torch.zeros_like(image), torch.full_like(image, 0.5)):
        results = session.run(['semi', 'desc'], {'image': test.numpy()})
        for i, (expected, actual) in enumerate(zip(network(test), results)):
            reference = expected.numpy()
            if reference.shape != (1, (65, 256)[i], 56, 80) or actual.shape != reference.shape:
                raise ValueError(f'Invalid output {i}: {actual.shape}')
            delta = actual - reference
            rel = np.linalg.norm(delta) / max(1e-12, np.linalg.norm(reference))
            if not np.isfinite(delta).all() or np.max(abs(delta)) >= 0.005 or rel >= 1e-4:
                raise ValueError(f'ONNX and PyTorch disagree on output {i}: relative L2 error {rel:g}')
    with destination.open('xb') as stream:
        stream.write(data)
    print(f'{destination} | desc: {"L2 normalized" if normalize else "raw (normalize before sampling)"}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arch', '--model', dest='model', choices=['mnv3', 'mnv4'], required=True)
    parser.add_argument('--weights', type=Path, help='Override the bundled PyTorch weights')
    parser.add_argument('--output', type=Path, help='New .onnx file; defaults to runs/export/')
    parser.add_argument('--normalize', action='store_true', help='Keep the per-cell L2 in the exported graph')
    args = parser.parse_args()
    destination = args.output or Path('runs/export') / model_path(args.model, '.onnx').name
    export(args.model, args.weights or model_path(args.model), destination, args.normalize)


if __name__ == '__main__':
    main()
