# Usage

The syntax for running the HTRflow CLI is:
```
htrflow pipeline PIPELINE INPUTS
```

- `PIPELINE` is the path to a [pipeline](pipeline/index.md) configuration file.
- `INPUTS` are the paths of the input images.

## Inputs

The `INPUTS` argument can be:

- A single image:
    ```
    htrflow pipeline PIPELINE image.jpg
    ```
- Multiple images:
    ```
    htrflow pipeline PIPELINE image0.jpg image1.jpg image2.jpg
    ```
- A directory that contains images:
    ```
    htrflow pipeline PIPELINE my-images/
    ```

Most image file formats are supported[^1].
Any input file that can't be recognised as an image (for example, a text file within an input directory) is ignored.

## Logging

Set the log level and file by passing `--loglevel` and `--logfile`:
```
htrflow pipeline PIPELINE INPUTS --loglevel error --logfile logfile.log
```
By default, HTRflow writes logs to `htrflow.log` with level `INFO`.

## Outputs
The CLI supports basic control over the output format and destination through the `--output` and `--output-format` flags:
```
htrflow pipeline PIPELINE INPUTS --output my-transcriptions --output-format json
```
For more control, for example, if you need to export to multiple formats, please edit the pipeline's `Export` step.
This option adds an extra `Export` step to the end of the given pipeline, and does not alter any existing `Export` steps.

## Workers

Run HTRflow in multithreaded mode by setting `--workers`:
```
htrflow pipeline PIPELINE INPUTS --workers 4
```

In multithreaded mode, HTRflow will run each input image in a separate thread.
This speeds up batch processing, but will not have any effect when processing a single image.

[^1]: Any image file format recognised by [pillow](https://pillow.readthedocs.io/en/stable/reference/features.html#PIL.features.pilinfo).
