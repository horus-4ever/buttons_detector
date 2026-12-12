import gc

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


@torch.inference_mode()
def benchmark_memory(model, x, masks, warmup=100, repetitions=100):
    model.eval()
    device = x.device
    gc.collect()
    torch.cuda.empty_cache()
    # Warm-up
    for _ in range(warmup):
        output = model(x, masks)
        del output
    torch.cuda.synchronize(device)
    # Clear unused cached memory
    torch.cuda.empty_cache()
    # Memory before inference
    baseline = torch.cuda.memory_allocated(device)
    # Reset peak memory statistics
    torch.cuda.reset_peak_memory_stats(device)
    # Run inference
    for _ in range(repetitions):
        output = model(x, masks)
        torch.cuda.synchronize(device)
        del output
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    mib = 1024 ** 2
    return {
        "baseline_mib": baseline / mib,
        "peak_allocated_mib": peak_allocated / mib,
        "peak_reserved_mib": peak_reserved / mib,
        "additional_inference_mib": (
            peak_allocated - baseline
        ) / mib
    }


if __name__ == "__main__":
    parser = init_parser()
    args = parser.parse_args()
    device = get_device(args.device)
    model = load_model_from_weights(args.model, device=device)
    model.to(device=device)

    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)
    print("cuDNN:", torch.backends.cudnn.version())
    print("GPU:", torch.cuda.get_device_name(0))
    print("TF32:", torch.backends.cuda.matmul.allow_tf32)

    # [B, 3, W, H]
    x = torch.randn(1, 3, 512, 512, device=device)
    masks = torch.zeros([1, 512, 512], device=device, dtype=torch.bool)
    results = benchmark(model, x, masks)
    mem_results = benchmark_memory(model, x, masks)
    pprint(results)
    pprint(mem_results)