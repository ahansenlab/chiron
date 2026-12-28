Loop calling and centering with CHIRON+fracshift


## Overview

This repo contains the code for CHIRON, a CNN that was built to classify loops in high-depth RCMC, and RCMC fracshift, which centers loops using sub-pixel localization methods. 

### Installation

If not already installed, install [conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html) and Git. Create a Python environment,
activate it, and clone the repository:

```sh
conda create --name chiron python=3.11 pip
conda activate chiron
git clone https://github.com/ahansenlab/chiron.git
cd chiron
```

## CPU installation (default)

CHIRON imputation does not require a GPU, especially if regions are <3 Mb. From the repository root, install the Python dependencies with `pip`:

```sh
python -m pip install 'setuptools==69.5.1' 'wheel==0.43.0' 'Cython==3.0.9' 'numpy==1.26.4'
python -m pip install --no-build-isolation -r requirements.txt
python -m pip check
```

## GPU installation (optional)

For imputing faster, or for modifying the model ex. fine-tuning on a different dataset, GPU usage must be configured. On Linux x86-64 or WSL2 with a compatible NVIDIA driver, run the same build dependency command as above, then use `requirements_gpu.txt` instead of `requirements.txt`, which simply installs `tensorflow[and-cuda]` to configure CUDA usage.

```sh
python -m pip install --no-build-isolation -r requirements_gpu.txt
python -m pip check
python -c 'import tensorflow as tf; print(tf.config.list_physical_devices("GPU"))'
```

### Usage

The complete usage for CHIRON + fracshift is to impute loops on your RCMC, merge them via local max finding, and then center them with fracshift. You could also use any of these steps separately (ex. just apply fracshift on existing loop calls), but the input formats track between all three so check the documentation for how to prepare your input for each step separately.

Example usage of CHIRON -> merge -> fracshift:

#### call loops
```sh
mcool=GM12878_merged_realigned.50.mcool
region_file=region_list.txt
regions=region4,region5
outdir=$(mktemp -d "$PWD/chiron_out")

python chiron/imputation.py GM12878 "$mcool" "$region_file" \
    -m CHIRON_v0 -r "$regions" -b 64 -o "$outdir"
```
#### merge loops

Imputation writes raw calls and a preliminary distance-based merge under `CHIRON_vX_YYYY-MM-DD/` (ex. for CHIRON v0 in this repo, CHIRON_v0_YYYY-MM-DD). Put only the raw calls in the input directory for
Gaussian merging:

```sh
python chiron/merge_loops_gaussian.py "$region_file" "$outdir" \
    "$mcool" "$outdir/merged" -r "$regions" -o merged_loops.tsv
```

#### fracshift (see also fracshift_exec_demo.py for more detail)
Use resolutions that exist in your `.mcool`. The target must divide the
initial resolution. This example estimates 200bp-res centers from 1kb inputs:

```sh
mkdir "$outdir/fracshift"
python fracshift/exec_centering.py "$region_file" \
    "$outdir/merged/merged_loops.tsv" "$mcool" "$outdir/fracshift" \
    -r "$regions" -i 1000 -t 200 -o corrected_calls
```

The output is `$outdir/fracshift/corrected_calls.tsv`.

## Loop calling with CHIRON:

Find below detailed instructions on training and running the model (note that most users can jump right to imputation and loop merging):

1. Data fetching and pre-processing scripts (preprocessing/)
```
- get_pretraining_data.py 
- get_neg_pretraining_data.py 
- get_training_data.py
- get_neg_training_data.py  
```
The negative data scripts rely on the corresponding positive data scripts, but the pretraining and fine-tuning data can be generated independently.

2. Training and imputation: (chiron/) 

- Pre-training: `model_pretrain.py`
- Fine-tuning: `model_finetune.py`
- Imputation: `imputation.py`
- Loop merging: `merge_loops_gaussian.py`

Until the fine-tuning step, all the scripts contain hard-coded paths and should be modified for each user. The fine-tuning, imputation, and loop merging can be run by specifying parameters in the command line flags (see `-h` flag for help).

3. fracshift (fracshift/):

After calling loops, there is an optional step to localize the loop centers to a theoretical "base pair" resolution (in practice, it will be limited by your read depth to about 0.1x the bin size at which the matrix is "filled in" i.e. there is sufficient signal in most of the bins). The fracshift application runs a user-facing script that runs through all the loops and applies fracshift; this script runs a few custom modules that implement all the functions.

User-facing scripts:
- `fracshift_exec_demo.py`: shell that runs a demo of exec_centering.py 
- `exec_centering.py`: main script that reads all the loops and applies fracshift.  

Modules:
- `centering.py`: contains all centering/upresolution functions
- `setup.py`
- `utils.py`  

Required inputs:
- `region_list`: a 2-column file with names for the regions and the UCSC genome coordinates for each
- `loop_path`: path to the loopcalls which should be tab-delimited point calls, as in the output of CHIRON.

## More Usage:

Example pre-training (trains a 3-layer CNN):
`python /chiron/chiron/model_pretrain.py 3 "MODEL_SAVE_NAME" "PRETRAIN_DATA_DIR" -l 0.001 -e 100 -b 64`

Example fine-tuning (finetunes the last hidden layer+ of the previous pretrained model):
`python /chiron/chiron/model_finetune.py "MODEL_SAVE_NAME" "FINETUNE_TAG" UNFREEZE -u -6 -d 0.3 -b 512 -e 50 -l 0.001 -g True`

Example imputation:
```
python /chiron/chiron/imputation.py CHIRON_v0 \
    GM12878 GM12878_merged_realigned.50.mcool \
    regions_all.bed -r region4,region5 -b 64
```
## License:

This work is shared under an MIT License.

## How to Cite:

If you make use of analysis scripts or data from this work, please cite as follows:

Hong, C.K.Y., Feng, F., Ramanathan, V., Liu, J., Hansen, A.S. BioRxiv 2025.

