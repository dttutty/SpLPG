from functools import lru_cache
from pathlib import Path

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = PROJECT_ROOT / "datasets"
OUTPUT_DIR = PROJECT_ROOT / "output"


@lru_cache(maxsize=1)
def dgl_supports_cuda() -> bool:
    if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
        return False

    import dgl

    probe_graph = dgl.graph((torch.tensor([0]), torch.tensor([0])), num_nodes=1)
    try:
        probe_graph.to("cuda:0")
    except Exception:
        return False

    return True


def select_distributed_backend(number_partition: int) -> str:
    if not dgl_supports_cuda():
        return "gloo"

    if torch.cuda.device_count() == number_partition:
        return "nccl"

    return "gloo"


def select_worker_device(proc_id: int, init_backend: str) -> torch.device:
    if not dgl_supports_cuda():
        return torch.device("cpu")

    if init_backend == "nccl":
        return torch.device(f"cuda:{proc_id}")

    return torch.device(f"cuda:{proc_id % torch.cuda.device_count()}")
