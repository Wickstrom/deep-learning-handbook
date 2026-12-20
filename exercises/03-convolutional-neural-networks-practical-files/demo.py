"""Apply edge filters to a synthetic image and save the responses.

Run with ``uv run python demo.py``. Use ``--help`` to see all options.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from conv import conv2d_im2col
from data import EDGE_FILTERS, make_test_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=64, help="image size in pixels")
    parser.add_argument("--padding", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("edges.png"),
        help="path for the output plot",
    )
    args = parser.parse_args()

    image = make_test_image(args.size)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("input image")

    for ax, name in zip(axes[1:], ("horizontal", "vertical")):
        response = conv2d_im2col(
            image,
            EDGE_FILTERS[name],
            padding=args.padding,
            stride=args.stride,
        )
        ax.imshow(response, cmap="gray")
        ax.set_title(f"{name} edges | shape {response.shape}")

    for ax in axes:
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(args.output, dpi=150)
    plt.close(fig)
    print(f"saved plot to {args.output}")


if __name__ == "__main__":
    main()
