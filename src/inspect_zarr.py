#!/usr/bin/env python
"""
Inspect a SpatialData zarr to find images and identify DAPI channels.

Lists every element (images / labels / shapes / points / tables) and for
each image shows shape, dtype, channel names (if available), and intensity
stats per channel.

Usage:
    python inspect_zarr.py --sdata-zarr proseg-output.zarr
"""

from typing import Optional

import numpy as np
import typer

import spatialdata as sd

app = typer.Typer()


def _array_from_element(element):
    """Get a numpy/dask array from an image/labels element regardless of multiscale."""
    # MultiscaleSpatialImage / DataTree
    if hasattr(element, "scale0"):
        # newer multiscale: pick the highest resolution
        return element["scale0"].image.data if "scale0" in element else None
    # plain DataArray
    return element.data


def _get_channel_names(element) -> Optional[list]:
    """Try to extract channel names from a DataArray or DataTree."""
    try:
        if hasattr(element, "coords") and "c" in element.coords:
            return [str(c) for c in element.coords["c"].values]
    except Exception:
        pass
    # Multiscale: peek at the highest-res node
    try:
        for key in ("scale0", "0"):
            if key in element:
                sub = element[key]
                if hasattr(sub, "image"):
                    return [str(c) for c in sub.image.coords["c"].values]
                if hasattr(sub, "coords") and "c" in sub.coords:
                    return [str(c) for c in sub.coords["c"].values]
        # iterate any keys
        first = next(iter(element.values()))
        if hasattr(first, "image"):
            return [str(c) for c in first.image.coords["c"].values]
    except Exception:
        pass
    return None


@app.command()
def main(
    sdata_zarr: str = typer.Option(..., help="Path to SpatialData zarr"),
    channel_stats: bool = typer.Option(
        True, "--stats/--no-stats",
        help="Compute per-channel intensity stats (subsampled).",
    ),
):
    sdata = sd.read_zarr(sdata_zarr)

    typer.echo(f"\n=== SpatialData zarr: {sdata_zarr} ===\n")
    typer.echo(f"Images : {list(sdata.images.keys())}")
    typer.echo(f"Labels : {list(sdata.labels.keys())}")
    typer.echo(f"Shapes : {list(sdata.shapes.keys())}")
    typer.echo(f"Points : {list(sdata.points.keys())}")
    typer.echo(f"Tables : {list(sdata.tables.keys())}\n")

    if not sdata.images:
        typer.echo("⚠  No images in this zarr. Inference needs a DAPI image.")
        typer.echo("   Possible causes:")
        typer.echo("   - Proseg output without morphology image")
        typer.echo("   - You'll need to point to a parent zarr that has 'morphology_focus'")
        raise typer.Exit(code=0)

    for name, image in sdata.images.items():
        typer.echo(f"--- images/{name} ---")

        # Get the underlying array (highest resolution if multiscale)
        try:
            if hasattr(image, "items"):  # multiscale (DataTree)
                first_key = next(iter(image.keys()))
                arr = image[first_key]
                if hasattr(arr, "image"):
                    arr = arr.image
            else:
                arr = image
            shape = arr.shape
            dtype = arr.dtype
            dims = arr.dims if hasattr(arr, "dims") else None
        except Exception as e:
            typer.echo(f"  (could not inspect: {e})")
            continue

        typer.echo(f"  shape : {shape}")
        typer.echo(f"  dtype : {dtype}")
        typer.echo(f"  dims  : {dims}")

        channel_names = _get_channel_names(image)
        n_channels = shape[0] if dims and dims[0] == "c" else 1

        if channel_names:
            typer.echo(f"  channels ({len(channel_names)}):")
            for i, ch in enumerate(channel_names):
                marker = "  ← DAPI?" if "dapi" in ch.lower() else ""
                typer.echo(f"    [{i}] {ch}{marker}")
        else:
            typer.echo(f"  channels: {n_channels} (no names — index by position)")

        if channel_stats:
            try:
                data = arr.data  # dask array
                # Subsample for speed
                if len(shape) == 3 and dims[0] == "c":
                    for c in range(min(n_channels, 10)):
                        ch_data = data[c, ::16, ::16].compute()
                        typer.echo(
                            f"    ch{c}: mean={ch_data.mean():.1f}  "
                            f"std={ch_data.std():.1f}  "
                            f"p99={np.percentile(ch_data, 99):.1f}  "
                            f"max={ch_data.max():.0f}"
                        )
                elif len(shape) == 2:
                    sample = data[::16, ::16].compute()
                    typer.echo(
                        f"    mean={sample.mean():.1f}  "
                        f"std={sample.std():.1f}  "
                        f"p99={np.percentile(sample, 99):.1f}  "
                        f"max={sample.max():.0f}"
                    )
            except Exception as e:
                typer.echo(f"  (stats failed: {e})")
        typer.echo("")

    typer.echo("=" * 60)
    typer.echo("Hint: DAPI is high-std with bright nuclear dots (high p99).")
    typer.echo("If DAPI is at images/<name> channel <i>, run inference with:")
    typer.echo("  --image-name <name> --dapi-channel <i>")


if __name__ == "__main__":
    app()