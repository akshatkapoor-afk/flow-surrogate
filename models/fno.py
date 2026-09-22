"""Fourier Neural Operator, wrapping the `neuraloperator` library.

We use the library rather than reimplementing the Fourier layer: this repo is a
reproduction, and a from-scratch FNO would add bug surface without adding
evidence. See the README for the plain-language explanation of what a Fourier
layer does.

NOTE ON PACKAGE NAMES: you `pip install neuraloperator` but you `import
neuralop`. They do not match. This has cost people twenty minutes before.

positional_embedding is set to None on purpose. The library can append its own
coordinate channels, but generate_data.py already supplies x and y as input
channels so the U-Net receives exactly the same information. Letting the FNO add
a second copy would break the apples-to-apples comparison.
"""

from neuralop.models import FNO


def build_fno(in_channels=4, out_channels=3, n_modes=12, width=32, n_layers=4):
    return FNO(
        n_modes=(n_modes, n_modes),
        hidden_channels=width,
        in_channels=in_channels,
        out_channels=out_channels,
        n_layers=n_layers,
        positional_embedding=None,
    )
