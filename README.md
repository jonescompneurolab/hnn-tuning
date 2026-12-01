# hnn-tuning

Code, tutorials, and analysis accompanying the manuscript:

> Next generation Human Neocortical Neurosolver model with biophysically realistic somatic, dendritic, and synaptic dynamics. Katharina Duecker, Austin Soplata, Nicholas Tolley, Sarah Pugliese, Taylor A. E. Jones, Chetan Kandpal, Darcy E. Waller, Dylan S. Daniels, Stephanie R. Jones, 2026, *biorxiv*, doi:10.64898/2026.10.29.762964

This repository contains the biophysical cell models, network configurations,
and analysis notebooks used to develop and validate the new `duecker_ET_model` developed for
[hnn-core](https://github.com/jonescompneurolab/hnn-core).

---

## Installation

This repository uses **two separate Python environments**, because the Allen
SDK needs older versions of certain libraries:

| Environment | Used for | Installed from |
|-------------|----------|----------------|
| `venv-hnn-tuning` | **Everything** in this repository (all single-cell and network simulations, all notebooks, all manuscript figures) **except** `extract_ephys/allen_get_ephys_data.py`. | `pyproject.toml` |
| `venv-allen-sdk` | **Only** `extract_ephys/allen_get_ephys_data.py`. | `requirements-allen.txt` |

Most users only need `venv-hnn-tuning`. The Allen features that
`allen_get_ephys_data.py` extracts are already shared in `data/allen-data/`,
so you only need `venv-allen-sdk` to re-extract them yourself.

These instructions are for MacOS, Linux, and Windows Subsystem for Linux (WSL), and use
the `uv` package manager. If you prefer or must use Anaconda / `conda` instead, follow
the [Anaconda / `conda` installation instructions here instead](conda-install.md).

### Install Part 1: Prerequisites

1. Follow all the steps for your platform in [HNN-Core Local Installation
   Part 1](https://jonescompneurolab.github.io/textbook/content/01_getting_started/installation.html#local-installation-part-1-platform-specific-requirements).
   **Do NOT do the steps from Part 2 on that page, only do Part 1 of that page.**

2. Open a new `Terminal` (MacOS / Linux) or `Ubuntu` (Windows Subsystem for Linux) window.

3. (Note: If you are already using Anaconda / `conda`, do not perform this step, and
   instead follow the [Anaconda / `conda` installation instructions
   here instead](conda-install.md).) Download and [install the `uv` Python package and
   project manager](https://docs.astral.sh/uv/getting-started/installation/) by copying,
   pasting, and running the following command:

    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

4. Close your `Terminal` / `Ubuntu` window, then open a new one.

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

### Install Part 2: The main environment, `venv-hnn-tuning`

7. Copy, paste, and run all the following commands all together. From inside the
   `hnn-tuning` directory, this will create the environment, activate it, and install
   this repository with its dependencies. This installs hnn-core (with MPI support),
   NEURON, JupyterLab, and the `hnn_tuning` helper package. This then compiles the
   `single_cell_sim/epsp.mod` mechanism for your platform and, finally, checks that the
   install works:

    ```bash
    uv python install 3.14
    uv venv -p 3.14 venv-hnn-tuning
    source venv-hnn-tuning/bin/activate
    hash -r
    uv pip install -e .
    cd single_cell_sim
    nrnivmodl
    cd ..
    python -c "
    import hnn_core, hnn_tuning
    from hnn_core import neymotin_2020_model, MPIBackend, simulate_dipole
    with MPIBackend(n_procs=2):
        simulate_dipole(neymotin_2020_model(), tstop=20)
    print('--> SUCCESS: The test worked')
    print(f'--> HNN-Core version is: {hnn_core.__version__}') "
    ```

10. Note: Whenever you open a new terminal to work with this repository, re-activate the
    environment from the `hnn-tuning` directory before running any code (including
    `jupyter lab`):

    ```bash
    source venv-hnn-tuning/bin/activate
    ```

### Install Part 3 (optional): The Allen SDK environment, `venv-allen-sdk`

> **Only needed to run `extract_ephys/allen_get_ephys_data.py`.** Do not use
> this environment for anything else, and do not install
> `requirements-allen.txt` into `venv-hnn-tuning`. The two are incompatible.

10. If `venv-hnn-tuning` is still active, run:

    ```bash
    deactivate
    ```

11. Run the following to create the new environment `venv-allen-sdk` and install its
    required packages:

    ```bash
    uv python install 3.11
    uv venv -p 3.11 venv-allen-sdk
    source venv-allen-sdk/bin/activate
    hash -r
    uv pip install -r requirements-allen.txt
    ```

12. If desired, run the script to access the Allen Institute database with this
    environment active. See the docstring at the top of
    `extract_ephys/allen_get_ephys_data.py` for usage, for example:

    ```bash
    source venv-allen-sdk/bin/activate
    cd extract_ephys
    python allen_get_ephys_data.py --all --data-dir ../data/allen-data
    ```

    When you're done, run `deactivate` before going back to the rest of the
    repository and activating `venv-hnn-tuning`.

---

## Repository layout

| Folder | Description |
|--------|-------------|
| `hnn_tuning/` | Helper functions for simulations and plotting |
| `data/` | Pre-processed single-cell data (can be replicated using `extract_ephys/allen_get_ephys_data.py`, see **Data**) |
| `single_cell_sim/` | Simulations of single-cell dynamics and comparison to data from the Allen Cell Types Database |
| `network_sim/` | Simulations using the tuned network |
| `results/` | Saved simulation outputs used by the figure notebooks |

---

## Workflow for reproducing manuscript figures


| Simulation | Figure | Notebook / script to plot | Generates | 
|--------|--------|---------------------------|----------------------------|
| L5 ET pyramidal| Fig. 2 & 3; Supp. Fig. 1, Supp. Fig. 2 | single_cell_sim/cells/l5_pyramidal.ipynb | L5 ET pyramidal comparison to Allen data & calcium spikes, ion channel conductances, somato-dendritic attenuation, single neuron dipoles | 
| L2/3 Pyramidal | Fig. 4 & 5; Supp. Fig. 1, Supp. Fig. 2 | single_cell_sim/cells/l23_pyramidal.ipynb | L2/3 pyramidal comparison to Allen data & calcium spikes, ion channel conductances,  somato-dendritic attenuation, single neuron dipoles | 
|Interneuron | Fig. 6 | single_cell_sim/cells/interneuron.ipynb | Interneuron comparison to Allen data | 
| Synapses | Fig. 7 | network_sim/inspect_synapses/synapses.ipynb | NMDA synapse, slow GABAA, GABAB |
| Connectivity | Fig. 8 | network_sim/connectivity/connectivity.ipynb | Space constant, maximum weights, connectivity heat maps, PSPs |
| ERP | - | network_sim/ERP/step1_handtune.ipynb | Hand-tuned starting values not shown in manuscript |
| ERP | - | network_sim/ERP/step2_optimize_ERP_cma.py | Optimization script to fit ERP drives (requires HPC, results shared in results/network_sim/ERP) |
| ERP | Fig. 9 | network_sim/ERP/step3_inspect_ERP_multiscale.ipynb | Multiscale interpretation of ERP simulation in terms of spiking, firing rates, membrane voltage, Ca2+, synaptic currents |
| Alpha-Beta | - | network_sim/alpha-beta/step1_alpha_beta_complex_simulation.py | Simulates and analyses alpha-beta complex dipoles (HPC recommended, results shared in results/network_sim/alpha_beta) | 
| Alpha-Beta | Fig. 10 | network_sim/alpha-beta/step2_alpha_beta_complex_results.ipynb | Plots results of alpha-beta simulation, analyses SI MEG dipole as in Jones et al., 2009 |
| Gamma | - | network_sim/gamma/step1_gamma_burst_simulation.py | Simulates 100 trials of 1s each with bursty gamma configuration, results saved in results/network_sim/gamma (HPC recommended, not shared because too large) |
| Gamma | Fig. 11 | network_sim/gamma/step2_inspect_gamma_multiscale.ipynb | Plots single trial continuous gamma, and bursty gamma |
| comparison neymotin_2020_model | Supp. Fig. 3 | network_sim/comparison_neymotin2020/suppfig3.ipynb | Plots weights, space constants, and single cell dipoles for neymotin_2020_model, identifies rheobase for neymotin_2020_model and duecker_ET_model | 
| Supporting information/development | - | network_sim/dipole_baseline_correction/fit_baseline_correction.ipynb | Shows development & result of baseline correction. Included for documentation. | 
| Supporting information/development | - | network_sim/make_network_configs/make_network_configs.py | Generates network configurations from legacy "flat" json files and stores them in network_sim/network_configs. Included for documentation only (not usable without flat json files). | 
---

## Data

All data required to produce the figures in the manuscript are shared in `data/`.
For the [Allen Cell Types data](https://celltypes.brain-map.org/), the extracted electrophysiological features
for the different cells (interneuron, l5, l23) are shared in `data/allen-data`.
These features were extracted using `extract_ephys/allen_get_ephys_data.py`, which requires allensdk
and has to be run in the *separate* `venv-allen-sdk` environment (see **Installation**, Part 3).

---

## Citation

If you use this model for your own work, please cite as: 

> Duecker et al., (2026). Next generation Human Neocortical Neurosolver model with biophysically realistic somatic, dendritic, and synaptic dynamics. *biorxiv* <https://www.biorxiv.org/content/10.64898/2026.10.29.762964v3>


