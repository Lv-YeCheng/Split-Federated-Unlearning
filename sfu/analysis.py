"""Compare checkpoints on the same validation samples in a common embedding."""

import csv

import numpy as np
import torch
from torch import nn

from ._engine import run_algorithm_batch as batch
from .data import resolve_saved_run
from .evaluation import benchmark, device_for
from .models import load_pair


def linear_cka(left, right):
    x = np.asarray(left, dtype=np.float64)
    y = np.asarray(right, dtype=np.float64)
    x, y = x - x.mean(0), y - y.mean(0)
    denom = np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)
    return float(np.clip(np.linalg.norm(x.T @ y) ** 2 / denom, 0, 1)) if denom else None


def _pool(value):
    if value.ndim > 2:
        value = value.flatten(2).mean(2)
    return value.flatten(1).cpu().numpy()


@torch.no_grad()
def _extract(pair, loader, device, include_layers):
    client, server = (model.to(device).eval() for model in pair)
    features = {"cut": [], "pre_classifier": []}
    handles = []
    try:
        head = server.fc2 if hasattr(server, "fc2") else server.fc
        handles.append(head.register_forward_pre_hook(
            lambda module, inputs: features["pre_classifier"].append(_pool(inputs[0]))))
        if include_layers:
            for side, model in (("client", client), ("server", server)):
                if hasattr(model, "blocks"):
                    layers = [(f"blocks.{i}", m) for i, m in enumerate(model.blocks)]
                    if side == "client" and hasattr(model, "maxpool"):
                        layers.insert(0, ("stem", model.maxpool))
                else:
                    layers = [(n, m) for n, m in model.named_modules()
                              if isinstance(m, (nn.Conv2d, nn.Linear))]
                for name, layer in layers:
                    key = f"{side}.{name}"
                    features[key] = []
                    handles.append(layer.register_forward_hook(
                        lambda module, inputs, output, key=key: features[key].append(_pool(output))))
        for images, _ in loader:
            cut = client(images.to(device))
            features["cut"].append(_pool(cut))
            server(cut)
    finally:
        for handle in handles:
            handle.remove()
        client.cpu()
        server.cpu()
    output = {key: np.concatenate(parts) for key, parts in features.items()}
    if not all(np.isfinite(values).all() for values in output.values()):
        raise FloatingPointError("Non-finite representation values")
    return output


def _embed(matrix, kind, seed):
    from sklearn.decomposition import PCA

    if matrix.shape[1] < 2:
        matrix = np.pad(matrix, ((0, 0), (0, 2 - matrix.shape[1])))
    if kind == "pca":
        return PCA(n_components=2, random_state=seed).fit_transform(matrix)
    from sklearn.manifold import TSNE
    if len(matrix) < 5:
        raise ValueError("t-SNE requires at least five feature vectors")
    if matrix.shape[1] > 50:
        matrix = PCA(n_components=min(50, len(matrix)), random_state=seed).fit_transform(matrix)
    return TSNE(n_components=2, perplexity=min(30, (len(matrix) - 1) / 3),
                init="random", learning_rate=200, random_state=seed).fit_transform(matrix)


def visualize(args):
    if args.cka and len(args.checkpoint) < 2:
        raise ValueError("--cka requires at least two --checkpoint entries")
    run = resolve_saved_run(args, args.task)
    data, labels, manifest = benchmark(run)
    validation = np.asarray(manifest["validation"], dtype=int)
    rng = np.random.RandomState(args.seed)
    classes = np.unique(labels[validation])
    per_class = max(1, args.max_samples // len(classes))
    if args.max_samples < len(classes):
        raise ValueError("--max-samples must cover every validation class")
    ids = np.sort(np.concatenate([
        rng.permutation(validation[labels[validation] == k])[:per_class] for k in classes
    ]))
    loader = batch.loader(data, ids.tolist(), run.eval_batch_size)
    features, names = [], []
    for path in args.checkpoint:
        pair, metadata = load_pair(path, run)
        features.append(_extract(pair, loader, device_for(args), args.cka))
        names.append(metadata.get("algorithm") or path.stem)
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    batch.write_json(args.output / "manifest.json", {
        "sample_indices": ids.tolist(), "index_namespace": manifest["index_namespace"],
        "checkpoints": [str(p) for p in args.checkpoint], "names": names,
        "dataset": args.dataset, "distribution": args.distribution, "task": args.task,
        "seed": args.seed, "synthetic": args.synthetic, "method": args.embedding,
        "pooling": "mean across spatial positions for feature maps",
    })
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(features), 2, squeeze=False, sharex="col", sharey="col",
                             figsize=(9, 3.1 * len(features)))
    coords = {}
    for col, endpoint in enumerate(("cut", "pre_classifier")):
        joined = np.concatenate([f[endpoint] for f in features])
        points = _embed(joined, args.embedding, args.seed).reshape(len(features), len(ids), 2)
        coords[endpoint] = points
        for i, values in enumerate(points):
            axes[i, col].scatter(values[:, 0], values[:, 1], c=labels[ids], s=10,
                                 cmap="tab10" if len(classes) <= 10 else "turbo",
                                 vmin=0, vmax=max(int(classes[-1]), 1), alpha=0.8)
            axes[i, col].set_title(f"{i + 1}. {names[i]} | {endpoint.replace('_', ' ')}")
    fig.tight_layout()
    fig.savefig(args.output / "representations.png", dpi=160)
    plt.close(fig)
    np.savez_compressed(args.output / "coordinates.npz", labels=labels[ids], **coords)
    if args.cka:
        with (args.output / "layer_cka.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("reference", "candidate", "layer", "linear_cka"))
            for i, candidate in enumerate(features[1:], 2):
                for layer, reference in features[0].items():
                    writer.writerow((1, i, layer, linear_cka(reference, candidate[layer])))
    return args.output
