# Adipocyte instance segmentation for DAPI immunofluorescence

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25055530.svg)](https://doi.org/10.5281/zenodo.25055530)

Code for training, exporting, and applying a two-head U-Net to segment adipocyte instances from DAPI immunofluorescence images. The model predicts an adipocyte mask and a distance map; inference converts those predictions into instance labels with marker-controlled watershed. SpatialData utilities add the resulting labels and measurements to an existing Zarr store and can merge adipocytes with existing cell polygons and transcript assignments.

## Repository layout

- `src/train.py`: model definition, training, and W&B logging.
- `src/train_top_k.py` and `src/select_extended.py`: model-selection utilities.
- `src/export_onnx.py`: export trained weights to ONNX.
- `src/run_onnx.py`: sliding-window TIFF inference and watershed post-processing.
- `src/run_pipeline.py`: end-to-end DAPI inference and SpatialData integration.
- `src/tif2sdata.py`: add a label TIFF and derived measurements to SpatialData.
- `src/inspect_zarr.py`: inspect images, channels, labels, points, and tables in SpatialData.
- `apptainer.def`: container definition for GPU ONNX inference and SpatialData integration.

Training data, model weights, generated artifacts, and run logs are intentionally excluded from version control. Released weights and the ONNX export are hosted on Hugging Face.

## Model weights

The `v1.0.0` model repository is available at:

https://huggingface.co/butwhyy/adipocyte-segmentation-dapi-bone-marrow

Load the PyTorch release from the code repository:

```python
from src.train import UNetTwoHead

model = UNetTwoHead.from_pretrained(
    "butwhyy/adipocyte-segmentation-dapi-bone-marrow",
    revision="v1.0.0",
)
```

The same repository provides `model.onnx` for ONNX Runtime inference. Download `model.onnx` directly or with the Hugging Face CLI, and pass its local path with `--model-onnx`.

## Requirements

The reproducible software environment is defined by `pixi.toml` and `pixi.lock`. Install [Pixi](https://pixi.sh/), then create the required environment:

```bash
pixi install -e training
pixi install -e inferencing
```

## Inference on a TIFF

Provide an ONNX model separately under `artifacts/` or another local path, then run:

```bash
pixi run -e inferencing python src/run_onnx.py \
  --input-wsi path/to/dapi.tif \
  --output-mask artifacts/adipocytes.tif \
  --model-onnx artifacts/model.onnx
```

Multi-channel TIFFs default to channel 0. Use `--channels` when needed. Run the help command for all preprocessing and watershed options:

```bash
pixi run -e inferencing python src/run_onnx.py --help
```

## SpatialData integration

Inspect a SpatialData store to identify the DAPI channel:

```bash
pixi run -e inferencing python src/inspect_zarr.py \
  --sdata-zarr path/to/sample.zarr
```

Run ONNX inference and merge adipocyte instances with existing proseg polygons and transcript assignments:

```bash
pixi run -e inferencing python src/run_pipeline.py \
  --sdata-zarr path/to/sample.zarr \
  --model-onnx artifacts/model.onnx \
  --run-onnx src/run_onnx.py \
  --image-name morphology_focus \
  --dapi-channel 0
```

To add an already generated label TIFF to a SpatialData store instead:

```bash
pixi run -e inferencing python src/tif2sdata.py \
  --sdata-zarr path/to/sample.zarr \
  --instances-tif artifacts/adipocytes.tif \
  --polygons
```

## Training and ONNX export

Training is configured through the `AdipocyteConfig` defaults and W&B sweep configuration in `src/train.py`. Start a training run with:

```bash
pixi run -e training python src/train.py
```

Export a selected W&B model artifact:

```bash
pixi run -e training python src/export_onnx.py \
  --artifact entity/project/model:version \
  --out artifacts/model.onnx
```

## Apptainer

Build from the repository root after the Pixi inferencing environment and ONNX model are available locally:

```bash
pixi install -e inferencing
apptainer build model.sif apptainer.def
```

Run the available applications with `apptainer run-help` to see their arguments. GPU inference requires `--nv` and access to the source data/model paths used at build time. A generalized batch example is available in `scripts/run_batch_inference.sh`; replace its path and file-pattern placeholders before running.

## License

Released under the MIT License. See `LICENSE`.

## Citation

Software archive: https://doi.org/10.5281/zenodo.25055530

Model weights: https://huggingface.co/butwhyy/adipocyte-segmentation-dapi-bone-marrow

Use the versioned release and the metadata in `CITATION.cff` when citing version 1.0.0.
