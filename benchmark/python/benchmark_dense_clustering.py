"""Run one clustering case per process so peak working sets are comparable."""

import argparse
import hashlib
import statistics
import time

import numpy as np
import psutil

import inferrt_ops_py as ops


def measure(case, neighbors=None):
    rng = np.random.default_rng(16)
    hierarchical = case in ("Cosine", "Minkowski", "Wide", "Sparse")
    if hierarchical:
        n, dims = {"Cosine": (3072, 8), "Minkowski": (768, 8),
                   "Wide": (1024, 128), "Sparse": (2048, 3)}[case]
        centers = np.eye(dims)[np.arange(n) % min(4, dims)]
        samples = (centers + rng.normal(0, 0.09, (n, dims))).astype(np.float32)
        if case == "Sparse":
            samples[::8] *= 30
        config = ops.HDBSCANConfig()
        config.metric = getattr(ops.ClusteringMetric, case, ops.ClusteringMetric.Euclidean)
        if neighbors is not None:
            config.min_samples = neighbors
        config.algorithm = ops.ClusteringAlgorithm.Brute
        config.minkowski_p = 1.5
        config.min_cluster_size = 5
        config.alpha = 1.3
        run = ops.hdbscan
    else:
        samples = rng.uniform(0, 0.1, (4096, 3)).astype(np.float32)
        config = ops.DBSCANConfig()
        config.algorithm = getattr(ops.ClusteringAlgorithm, case)
        config.min_samples = 5
        config.eps = 1.0
        run = ops.dbscan

    result = run(samples, config)
    timings = []
    for _ in range(7):
        start = time.perf_counter_ns()
        result = run(samples, config)
        timings.append((time.perf_counter_ns() - start) / 1e6)

    peak = getattr(psutil.Process().memory_info(), "peak_wset", None)
    memory = f"{peak / 2**20:.2f}" if peak is not None else "unavailable"
    digest = hashlib.sha256(np.asarray(result.labels, dtype="<i8").tobytes())
    extra = result.probabilities if hierarchical else result.core_sample_indices
    digest.update(np.asarray(extra, dtype="<f8" if hierarchical else "<i8").tobytes())
    print(f"{case} median_ms={statistics.median(timings):.3f} peak_MiB={memory} sha256={digest.hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("Brute", "KDTree", "BallTree", "Cosine", "Minkowski", "Wide", "Sparse"))
    parser.add_argument("--neighbors", type=int, help="HDBSCAN min_samples")
    args = parser.parse_args()
    if args.neighbors is not None and args.case in ("Brute", "KDTree", "BallTree"):
        parser.error("--neighbors applies only to HDBSCAN")
    measure(args.case, args.neighbors)
