"""Shared class colours, scatter plots, and legends for representations."""

import numpy as np


CLASS_COLORS = (
    '#0072B2', '#E69F00', '#009E73', '#D55E00', '#7B2CBF',
    '#00A6D6', '#CC3D82', '#8C6D31', '#6B8E23', '#333333',
)


def draw_class_points(axis, embedding, labels, size=8, **kwargs):
    """Draw 2D or 3D points with a stable colour for each digit class."""
    embedding, labels = np.asarray(embedding), np.asarray(labels)
    if embedding.ndim != 2 or embedding.shape[1] not in (2, 3):
        raise ValueError('Expected a two- or three-dimensional embedding')
    if labels.ndim != 1 or len(labels) != len(embedding):
        raise ValueError('One class label is required per embedding row')
    if not np.all(np.isin(labels, np.arange(len(CLASS_COLORS)))):
        raise ValueError('Representation labels must be class IDs 0 through 9')
    options = dict(s=size, alpha=0.85, linewidths=0)
    options.update(kwargs)
    points = []
    for class_id, colour in enumerate(CLASS_COLORS):
        mask = labels == class_id
        if mask.any():
            points.append(axis.scatter(
                *embedding[mask].T, color=colour,
                label=f'Class {class_id}', **options))
    return points


def add_class_legend(figure, ncol=5, fontsize=9):
    """Use opaque proxy markers so missing classes cannot shift the key."""
    from matplotlib.lines import Line2D
    handles = [Line2D(
        [], [], linestyle='none', marker='o', markersize=6,
        markerfacecolor=colour, markeredgecolor='none',
        label=f'Class {class_id}',
    ) for class_id, colour in enumerate(CLASS_COLORS)]
    return figure.legend(
        handles=handles, loc='lower center', ncol=ncol, frameon=False,
        fontsize=fontsize, bbox_to_anchor=(0.5, 0.01),
        handletextpad=0.45, columnspacing=1.2,
    )


def save_endpoint_pca(coords, labels, folder):
    """Save the batch runner's existing three PNGs with the same class key."""
    from pathlib import Path
    import matplotlib.pyplot as plt
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)

    def draw(axis, xy, title):
        draw_class_points(axis, xy, labels)
        axis.set_title(title)
        axis.set_xlabel('PC1')
        axis.set_ylabel('PC2')

    for name, xy in zip(('client_last', 'server_preclassifier'), coords):
        figure, axis = plt.subplots(figsize=(7, 5))
        try:
            draw(axis, xy, name)
            add_class_legend(figure)
            figure.tight_layout(rect=(0, 0.14, 1, 1))
            figure.savefig(folder / (name + '.png'), dpi=160)
        finally:
            plt.close(figure)
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    try:
        for axis, xy, title in zip(axes, coords, ('Client last', 'Server preclassifier')):
            draw(axis, xy, title)
        add_class_legend(figure)
        figure.tight_layout(rect=(0, 0.14, 1, 1))
        figure.savefig(folder / 'combined.png', dpi=160)
    finally:
        plt.close(figure)
