# HFAI: heterogeneous federated active inference for ship–UAV maritime surveillance

Code, data pipeline and raw results of the paper

> M. Ji, D. Zhao, Q. Pan, *Heterogeneous federated active inference for ship–UAV maritime surveillance*, submitted to Ocean Engineering.

A ship and its UAVs maintain one picture of a sea area with two generative models: a coarse model of contact categories on the ship and a fine model of behaviour modes and positions on the UAVs. The UAV filters keep their tracks across the ship's updates and uplink a coarse likelihood of fixed size, which the ship multiplies into its prediction (track-preserving likelihood translation, Theorem 1).

## Installation

Python 3.10 or later:

    pip install -r requirements.txt

The figures are typeset with LaTeX (`text.usetex`), so drawing them needs a LaTeX installation with the `txfonts` package. The software-in-the-loop tests need ROS 2 Jazzy and Gazebo Harmonic (see below).

## Layout

| Path | Content |
|---|---|
| `hfai/core.py` | parameters, sensor models, realistic world (`Truth`) |
| `hfai/sim.py` | ship filter, filter bank, epistemic values (Eqs. 23–25), tasking (Lemma 3) |
| `hfai/runner.py` | episode runner of all compared methods with persistent tracks (Eqs. 10–12) |
| `hfai/worlds.py` | model-consistent world (Eq. 8) and AIS-driven world |
| `hfai/decmcts.py`, `hfai/tracks.py` | Dec-MCTS planner (DEC) and track-level fusion (TRK-A, TRK) |
| `hfai/theory.py` | numerical checks of Theorems 1–2, Corollaries 1–2 and Lemmas 1–4 |
| `realdata/prepare_ais.py` | download and preparation of the recorded AIS traffic |
| `experiments/` | experiment drivers; raw results go to `results/` |
| `analysis/` | statistics; `textnums.py` prints every number of Section 5 and Table 4 |
| `figures/draw_figures.py` | Figs. 3–5 from the raw results |
| `sitl/render/` | Gazebo scene of Fig. 1(a) (`build_meshes.py`, `build_scene.py`, `render.sh`; needs trimesh, shapely and pillow) |
| `sitl/` | ROS 2 / Gazebo software-in-the-loop implementation |
| `results/` | raw results of all runs reported in the paper, including the software-in-the-loop logs in `results/sitl/` |

## Reproducing the paper

All results in `results/` were produced by the commands below with the seeds fixed in the code. Every episode is independent, so an interrupted experiment resumes where it stopped. Times refer to two CPU cores.

| Paper | Command | Time |
|---|---|---|
| Fig. 3, Fig. 4(b), checks of Sections 5.2–5.3 | `python experiments/theory.py` | 3 min |
| Table 4, Fig. 4(a), variants | `python experiments/run.py main` | 1 h 50 min |
| Identification-limited world (5.3) | `python experiments/run.py idlim` | 3 min |
| Nuisance and relevance weights (5.5) | `python experiments/run.py eta` | 4 min |
| Uplink and downlink loss (5.5) | `python experiments/run.py uplink`, `... downlink` | 20 min |
| Fleet size, perturbed models (5.5) | `python experiments/run.py nuav`, `... perturb` | 45 min |
| Message size and resolution (5.2) | `python experiments/run.py scaling` | 17 min |
| Ship motion, sea state, link range (5.6) | `python experiments/run.py maritime` | 55 min |
| Mapping learning and BMR (5.4) | `python experiments/run.py learning` | 1 h 25 min |
| AIS-driven world, Fig. 5(a) (5.7) | `python realdata/prepare_ais.py`, then `python experiments/run.py ais` and `... py30` | 55 min |
| Software in the loop, Fig. 5(b) (5.7) | `sitl/batch.sh`, then `python analysis/sitl.py 0` | 2 h |
| All numbers of Section 5 and Table 4 | `python analysis/textnums.py`, `python analysis/table_main.py` | 1 min |
| Figs. 3–5 | `python figures/draw_figures.py` | 10 s |

`experiments/run_all.sh` runs all simulation experiments in sequence. With the stored results, `analysis/textnums.py` and `figures/draw_figures.py` run without any simulation.

## Recorded AIS traffic

The AIS-driven world replays cargo and tanker tracks recorded by the Danish Maritime Authority (January–March 2019), as pre-processed for TrAISformer by Nguyen and Fablet (IEEE Access 12, 2024; https://github.com/CIA-Oceanix/TrAISformer). `realdata/prepare_ais.py` downloads the files `ct_dma_valid.pkl` and `ct_dma_test.pkl` from that repository into `data/raw/`, splits the vessels by MMSI into training and test vessels and estimates the merchant mapping from the training vessels. The data are not redistributed here.

## Software in the loop

The ship and every UAV run as separate ROS 2 Jazzy processes that exchange binary payloads over CycloneDDS, and Gazebo Harmonic simulates three quadrotors with rotor dynamics, onboard velocity control and wind.

    pip install py-rattler
    python sitl/install_env.py /path/to/env        # RoboStack packages from conda-forge, about 4 GB
    export HFAI_ROS_ENV=/path/to/env
    sitl/batch.sh                                  # HFAI, IG-SM and MS, five 30-min flights each, 6x real time
    python analysis/sitl.py 0                      # numbers of Section 5.7 and the tracks of Fig. 5(b)

Run one mission at a time: concurrent missions on a two-core machine raise the DDS latency in simulated time.

## License

MIT, see `LICENSE`.
