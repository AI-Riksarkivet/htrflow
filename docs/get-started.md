# Get started

## Requirements

HTRflow is written in Python and is published as a [Python package](https://pypi.org/project/htrflow/).
To run HTRflow, you need to have Python 3.10, 3.11, 3.12, 3.13 or 3.14 installed.
It is recommended, but not required, to run HTRflow on a system with a GPU.

## Installation

Install HTRflow into a virtual environment with `pip`:
```
python3 -m venv .venv
source .venv/bin/activate
pip install htrflow
```
This installs the HTRflow python package, its dependencies, and its CLI.

## Your first transcription

Once HTRflow is installed, run it with:
```
htrflow pipeline PIPELINE INPUTS
```

- `PIPELINE` is the path to a pipeline configuration file.
- `INPUTS` are the paths of the input images.

The easiest way to get started is to download the [demo pipeline](../assets/pipeline.yaml).
It uses [Riksarkivet/yolov9-lines-within-regions-1](https://huggingface.co/Riksarkivet/yolov9-lines-within-regions-1) for line detection and [Riksarkivet/trocr-base-handwritten-hist-swe-2](https://huggingface.co/Riksarkivet/trocr-base-handwritten-hist-swe-2) for text recognition.
It works well for pages with simple single-column layout, like these two:

=== "Example 1"
    <figure markdown="span">
    ![Grayscale scan of an 18th century handwritten note](../assets/A0062408_00007.jpg)
    <figcaption>An 18th century handwritten note. <a href="https://sok.riksarkivet.se/bildvisning/A0062408_00007">Source</a>.</figcaption>
    </figure>

=== "Example 2"
    <figure markdown="span">
    ![Grayscale scan of an 18th century handwritten note](../assets/A0062408_00006.jpg)
    <figcaption>An 18th century handwritten note. <a href="https://sok.riksarkivet.se/bildvisning/A0062408_00006">Source</a>.</figcaption>
    </figure>

To run the demo pipeline on your selected image, save it as `pipeline.yaml`.
Assuming the input image is called `image.jpg`, run HTRflow with:
```
htrflow pipeline pipeline.yaml image.jpg
```
The first run may take some time because the two models need to be downloaded.
The outputs are written as text files to a new directory called `outputs`.
Here are the expected results:

=== "Example 1"
    ``` title="image.txt"
    Mästaren med det lofliga hammarsmeds hämbetet bör¬
    römliga Sven Svensson Hjerpe, som med sin hustru rör¬
    bära och dygdesanna Lisa Jansdotter bortflyttrande
    till Lungsundt Sochn; bekoma härifrån följande
    bewis, at mannen är född 1746, hustrun 1754.
    begge i sina Christandoms stycken grundrade och i
    sin lofnad förelgifwande. warit till hittwarden
    sin 25/4 och wid Förhören på behörig tid.
    Carlskoja fyld 21 Sept: 1773. Bengt Forsman
    adj: Past:
    Sundberg
    ```

=== "Example 2"
    ``` title="image.txt"
    Beskedeliga mannen Jöns Håkansson
    Född 1730, som med dess hustru Åhreborn till
    Margreta Andersdotter född 1736 flygge wäl
    Liungsunds församling, kunna i ägge wäl
    Läfft i och utan bok, och förstå sin Christendom
    Förswarligen, hafwa under sitt wistelig af
    här i Församlingen fördt en Christa gång
    larbar wandel, Commarerade sista gång
    d. 21. nästl. dotren Maria är född. 1760.
    Det. Sigrid 1767. Son Anders 1768. Attr
    Philipstad d. 25. Martii 1773.
    And: Levin
    Malborj
    Comminist loci.
    ```
