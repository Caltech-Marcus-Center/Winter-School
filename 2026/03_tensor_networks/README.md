# Tensor networks, quantum many-body and circuit simulation

Exercises for the tensor network session at the [Marcus Center Winter School on Quantum Many-Body Simulation](https://marcuscenter.caltech.edu/events/schools) (Tuesday, December 1, 2026).

The exercise session runs 10:45 am–12:00 pm, with office hours 1:30–3:30 pm. Notebooks 1 and 2 are the core exercises. Notebook 3 and the extras may take more time.

## Notebooks

| Notebook | Topic | Colab |
| --- | --- | --- |
| [1-counting-loops.ipynb](1-counting-loops.ipynb) | Building tensors and tensor networks by hand, exact contraction trees | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Caltech-Marcus-Center/Winter-School/blob/main/2026/03_tensor_networks/1-counting-loops.ipynb) |
| [2-circuit-amplitude.ipynb](2-circuit-amplitude.ipynb) | Shallow 2D Ising circuit as a PEPS, boundary contraction vs exact | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Caltech-Marcus-Center/Winter-School/blob/main/2026/03_tensor_networks/2-circuit-amplitude.ipynb) |
| [3-heisenberg.ipynb](3-heisenberg.ipynb) | 2D Heisenberg ground state via simple update, BP, and loop expansions | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Caltech-Marcus-Center/Winter-School/blob/main/2026/03_tensor_networks/3-heisenberg.ipynb) |

Worked solutions are in `*-solution.ipynb`.

## Running the exercises

### Option 1: Google Colab (no local setup)

Click any **Open in Colab** button above, then uncomment and run the `%pip install` cell at the top of the notebook.

### Option 2: Local with `pixi` (recommended)

Install [pixi](https://pixi.sh/), then clone the repository and launch JupyterLab:

```bash
git clone https://github.com/Caltech-Marcus-Center/Winter-School.git
cd Winter-School/2026/03_tensor_networks
pixi run lab
```

### Option 3: Local with `pip`

```bash
git clone https://github.com/Caltech-Marcus-Center/Winter-School.git
cd Winter-School/2026/03_tensor_networks
pip install quimb cotengra matplotlib networkx jupyterlab
jupyter lab
```
