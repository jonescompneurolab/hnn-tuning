# Installing hnn-tuning with Anaconda / `conda`

These instructions are an alternative to the `uv`-based [Installation
instructions in the README](README.md#installation). We recommend using `uv`,
but if you prefer or must use the [Anaconda Python
Distribution](https://www.anaconda.com/download/success) (aka `conda`), then
this repository works there too.

This repository uses **two separate `conda` environments**, because the Allen
SDK needs older versions of certain libraries:

| Environment | Used for | Installed from |
|-------------|----------|----------------|
| `hnn-tuning-env` | **Everything** in this repository (all single-cell and network simulations, all notebooks, all manuscript figures) **except** `extract_ephys/allen_get_ephys_data.py`. | `pyproject.toml` |
| `allen-sdk-env` | **Only** `extract_ephys/allen_get_ephys_data.py`. | `requirements-allen.txt` |

Most users only need `hnn-tuning-env`. The Allen features that
`allen_get_ephys_data.py` extracts are already shared in `data/allen-data/`,
so you only need `allen-sdk-env` to re-extract them yourself.

### Install Part 1: Prerequisites

1. Follow all the steps for your platform in [HNN-Core Local Installation
   Part 1](https://jonescompneurolab.github.io/textbook/content/01_getting_started/installation.html#local-installation-part-1-platform-specific-requirements).
   **Do NOT do the steps from Part 2 on that page, only do Part 1 of that page.**

2. Install the [Anaconda Python
   Distribution](https://www.anaconda.com/download/success) if you have not
   already done so. (On Windows Subsystem for Linux, install the *Linux*
   version of Anaconda inside your `Ubuntu` window, not the *Windows*
   version.) If you are unfamiliar with using Anaconda/Conda virtual
   environments, [you can find guidance about them
   here](https://www.anaconda.com/docs/getting-started/working-with-conda/conda-intro-tutorial).

3. Open a new `Terminal` (MacOS / Linux) or `Ubuntu` (Windows Subsystem for
   Linux) window.

4. Accept the Anaconda terms of service by copying, pasting, and running the
   following commands:

    ```bash
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
    conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
    ```

5. Run the command `git` in your `Terminal` / `Ubuntu` window. If it is not
   installed, [install `git` using these
   steps](https://docs.github.com/en/get-started/git-basics/set-up-git#setting-up-git).
   (On Windows Subsystem for Linux, install `git` using the *Linux* commands
   inside your `Ubuntu` window, not the *Windows* commands.)

6. Clone this repository and move into it:

    ```bash
    git clone https://github.com/jonescompneurolab/hnn-tuning
    cd hnn-tuning
    ```

### Install Part 2: The main environment, `hnn-tuning-env`

7. Copy, paste, and run all the following commands all together. From inside the
   `hnn-tuning` directory, this will create the environment, activate it, and install
   this repository with its dependencies. This installs hnn-core (with MPI support),
   NEURON, JupyterLab, and the `hnn_tuning` helper package. This then compiles the
   `single_cell_sim/epsp.mod` mechanism for your platform and, finally, checks that the
   install works:

    ```bash
    conda create -y -q -n hnn-tuning-env python=3.14
    conda activate hnn-tuning-env
    pip install -e .
    cd single_cell_sim
    nrnivmodl
    cd ..
    python -c "
    import hnn_core, hnn_tuning
    from hnn_core import neymotin_2020_model, MPIBackend, simulate_dipole
    with MPIBackend(n_procs=2):
        simulate_dipole(neymotin_2020_model(), tstop=20)
    print('--> SUCCESS: The test worked')
    print(f'--> HNN-Core version is: {hnn_core.__version__}')"
    ```

10. Note: whenever you open a new terminal to work with this repository, re-activate
    the environment before running any code (including `jupyter lab`):

    ```bash
    conda activate hnn-tuning-env
    ```

### Install Part 3 (optional): The Allen SDK environment, `allen-sdk-env`

> **Only needed to run `extract_ephys/allen_get_ephys_data.py`.** Do not use
> this environment for anything else, and do not install
> `requirements-allen.txt` into `hnn-tuning-env`. The two are incompatible.

11. Open a new `Terminal` / `Ubuntu` window (or run `conda deactivate` if
    `hnn-tuning-env` is active), go to the `hnn-tuning` directory, and run:

    ```bash
    conda create -y -q -n allen-sdk-env python=3.11
    conda activate allen-sdk-env
    pip install -r requirements-allen.txt
    ```

12. Run the script with this environment active. See the docstring at the top
    of `extract_ephys/allen_get_ephys_data.py` for usage, for example:

    ```bash
    conda activate allen-sdk-env
    cd extract_ephys
    python allen_get_ephys_data.py --all --data-dir <path_to_data>
    ```

    When you're done, run `conda deactivate` before going back to the rest of
    the repository and activating `hnn-tuning-env`.
