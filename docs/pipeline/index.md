# Pipelines

HTRflow is built around the concept of *pipelines*.
A pipeline is like a recipe that describes what steps HTRflow needs to take to process a given document.
It typically includes steps like segmentation, transcription and layout analysis.
This makes HTRflow flexible to different kinds of HTR and OCR tasks.

An HTRflow pipeline can be defined and run in two ways:

- As a yaml file, which is run by passing it to the [HTRflow CLI](../usage.md).
- As Python code, which can be run inside Python scripts.

The easiest way of running HTRflow pipelines is using yaml files.
They are easy to edit and share, and you can run them directly in the HTRflow CLI without needing to write any Python code.
Using a Python pipeline is the better option when you need to customize the process beyond what the yaml pipeline interface allows.

## Syntax

A pipeline is essentially a list of steps.
Each step performs some action, like segmentation or transcription.
HTRflow comes with a set of built-in steps for common operations.
Here is a dummy example consisting of two steps called `Step1` and `Step2`, in both yaml and Python:

=== "yaml"

    ```yaml
    steps:
      - step: Step1
      - step: Step2
    ```

    *In yaml pipeline files, the pipeline's steps are listed under the `steps` key.*
    *The names of the steps are given under the `step` key, here `Step1` and `Step2`.*

=== "Python"

    ```python
    from htrflow.pipeline import Pipeline

    pipeline = Pipeline([
      Step1(),
      Step2(),
    ])
    ```

    *In Python scripts, the `Pipeline` class is used to define a pipeline.*
    *Its constructor takes a list of pipeline steps, here `Step1()` and `Step2()`.*

The pipeline is executed sequentially.
Each step may alter the internal document tree[^1].
This creates a way of steps to pass information to subsequent steps without direct communication.
A practical example of this is segmentation:
A segmentation step adds segmented regions to the document tree, which then are transcribed by a following transcription step.

[^1]: HTRflow creates a *document tree* for each input image to hold the intermediate results of the pipeline.
      When processing is finished, the contents of the document tree can be exported in [different formats](export.md).


## Configuring steps

You can configure individual pipeline steps by passing extra arguments to them.
Different steps take different kinds of arguments.
Typical examples are model weights and generation settings for model-based steps, and different thresholds for filtering steps.
You will find configuration options for HTRflow's built-in steps in the [Reference](reference.md).

To continue the above example, we assume that `Step1` takes some string parameter called `key`, and that `Step2` has a float parameter called `threshold`.
Here is how you would pass those parameters in a yaml or Python pipeline:

=== "yaml"

    ```yaml
    steps:
      - step: Step1
        settings:
          key: "value"
      - step: Step2
        settings:
          threshold: 0.5
    ```

    *In yaml pipeline files, step arguments are passed under the `settings` key of each step.*

=== "Python"

    ```python
    from htrflow.pipeline import Pipeline

    pipeline = Pipeline([
      Step1(key="value"),
      Step2(threshold=0.5),
    ])
    ```

    *In Python scripts, step arguments are passed as keyword arguments to the step's constructor.*


## Running a pipeline

Pipelines are run differently depending on how they were defined.
Yaml pipelines are passed to the HTRflow CLI, while Python pipelines can be run anywhere inside a Python script:

=== "yaml"

    ```bash
    htrflow pipeline pipeline.yaml image.jpg
    ```

    *To run a yaml pipeline, save it to a file (here `pipeline.yaml`) and pass it to the HTRflow CLI together with your input.*
    *Here, we use a single input image by passing its path (`image.jpg`) but the CLI supports several ways of passing input.*
    *See [Usage](../usage.md) for more details.*

=== "Python"

    ```python
    from htrflow.document import Document

    document = Document("image.jpg")
    pipeline.run(document)
    ```

    *To run a Python pipeline, create a `Document` instance from your input image and pass it to the pipeline's `.run()` method.*
    *The `document` will be updated in-place with the results of each pipeline step.*

## Next steps

- See the [Examples](examples.md) section for some example pipelines.
- See the [Reference](reference.md) section for a list of all built-in pipeline steps.
