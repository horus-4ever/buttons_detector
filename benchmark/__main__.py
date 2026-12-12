from model.prtr import load_model_from_weights
from argparse import ArgumentParser
from pathlib import Path
import torch
import numpy as np
from pprint import pprint


def init_parser():
    parser = ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--what", type=str, required=False, default="time", choices=["time"])
    parser.add_argument("--device", type=str, required=False, default="auto")
    return parser


def get_device(name: str | None):
    if name is None:
        try:
            return torch.device("cuda")
        except:
            return torch.device("cpu")
    return torch.device(name)


@torch.inference_mode()
def benchmark(model, x, masks, warmup=100, repetitions=1000):
    model.eval()
    device = x.device
    # Initialize CUDA events
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    timings = np.zeros(repetitions)
    # Warm-up (not included in measurements)
    for _ in range(warmup):
        _ = model(x, masks)
    torch.cuda.synchronize(device)
    # Measure inference time
    for i in range(repetitions):
        starter.record()
        _ = model(x, masks)
        ender.record()
        torch.cuda.synchronize(device)
        timings[i] = starter.elapsed_time(ender)
    return {
        "mean_ms": np.mean(timings),
        "std_ms": np.std(timings, ddof=1),
        "median_ms": np.median(timings),
        "p95_ms": np.percentile(timings, 95),
        "fps": x.shape[0] * 1000 / np.mean(timings)
    }


if __name__ == "__main__":
    parser = init_parser()
    args = parser.parse_args()
    device = get_device(args.device)
    model = load_model_from_weights(args.model, device=device)

    # [B, 3, W, H]
    x = torch.randn(1, 3, 512, 512, device=device)
    masks = torch.zeros([1, 512, 512], device=device)
    results = benchmark(model, x, masks)
    pprint(results)