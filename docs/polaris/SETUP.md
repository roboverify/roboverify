# PolaRiS-120 setup

PolaRiS-120 runs the PolaRiS DROID scenes (Isaac Sim with Gaussian-splat compositing) on a Linux machine with an
NVIDIA RTX GPU (ray-tracing cores are required for the ray-traced robot and object layer). One episode uses one GPU,
about 48 GB of host memory and runs in a single process.

## 1. Simulator and benchmark package

Set `POLARIS120_DIR` to the PolaRiS-120 package directory (part of [TakeOver-520](https://huggingface.co/datasets/jackyk02/TakeOver-520); `hf download jackyk02/TakeOver-520
--repo-type dataset --include "PolaRiS-120/*" --local-dir $TAKEOVER`). RoboVerify uses its

* `cases.json`: the 120 episodes (`id`, `task`, `instruction`, `intervention`, `budget`, `success`, `judge`,
  `snapshot`, `prefix`, `initial_conditions`, `reset_seed`);
* `judge.py`: the success check. RoboVerify creates `judge.Judge(case["task"])` and updates it with
  `judge.state_from_env(env, judge.objects)` on the restored state and after every control; the episode ends at the
  first success. The package README lists the rule of each task;
* `runtime/restore_reference.py`: `restore(env, case, snapshot)` writes the recorded intervention state into the
  simulator;
* `episodes/<id>/intervention.h5` and `episodes/<id>/prefix.h5`: the intervention state and the public prefix
  (policy observations, controls and camera frames up to the intervention);
* `runtime/environment.sh`: per-process environment variables (Kit caches, CUDA extension builds) for a Python
  environment with Isaac Sim 6.0.1, Isaac Lab 0.47.2 and the `polaris` package.

Build that Python environment as the package README describes: Isaac Lab 0.47.2 with
`runtime/isaaclab-0.47.2-isaacsim6.patch`, the splat-renderer extensions from `runtime/polaris-src/`, and
`runtime/polaris-src` on `PYTHONPATH`. Then install this repository into it:

```bash
export POLARIS_VENV=/path/to/venv POLARIS_DATA_PATH=/path/to/PolaRiS-Hub
pip install --no-deps -e $POLARIS120_DIR/runtime/polaris-src/simple-knn \
    -e $POLARIS120_DIR/runtime/polaris-src/diff-surfel-rasterization
export PYTHONPATH=$POLARIS120_DIR/runtime/polaris-src:$PYTHONPATH
source $POLARIS120_DIR/runtime/environment.sh
pip install -e /path/to/roboverify --no-deps
```

`roboverify` additionally needs `h5py`, `imageio` with ffmpeg, `opencv-python`, `scipy` and `Pillow` in the same
environment.

`environment.sh` sets `XDG_CACHE_HOME` to a fresh node-local directory per process (`POLARIS_LOCAL_TMP`, default
`/tmp`) for the Kit token and derived-data caches. The Kit experience file defaults to
`isaacsim/apps/isaacsim.exp.base.python.kit` of the installed `isaacsim` package; set `POLARIS_KIT_EXPERIENCE` to
use another one.

The environment is built as the package's `runtime/open_case.py` builds it (depth output added to both cameras,
semantic labels for the ray-traced layer, a zero-time synchronized render after every control); in addition, the wrist
camera pose is synchronized with the gripper and the robot splats are placed from the physical link poses after the
restore. See `src/roboverify/suites/polaris/simulator.py`.

## 2. Grasp service

`propose_grasps` uses PyTorch Contact-GraspNet in a separate worker process. With a CUDA build of PyTorch in the
current interpreter:

```bash
roboverify-grasp-install /path/to/grasp-service
```

This fetches PyTorch Contact-GraspNet and its checkpoint, and ORA's grasp-service adapter, at fixed commits (their
hashes are checked), and creates a virtual environment for the worker. Set `ROBOVERIFY_GRASP_DIR` to that directory.
Each episode starts its own worker on the episode's GPU.

## 3. Model

Both methods (`roboverify`, `single`) call DeepSeek; set `DEEPSEEK_API_KEY`. Images are sent through the DeepSeek
Files API and cached per episode.

## 4. Configuration

Copy `examples/polaris/config.example.env` to `examples/polaris/config.env`, fill it in and export it:

```bash
set -a; source examples/polaris/config.env; set +a
```

| Variable | Used for |
|---|---|
| `POLARIS120_DIR` | benchmark package (`cases.json`, `judge.py`, `runtime/`, `episodes/`) |
| `POLARIS_VENV`, `POLARIS_DATA_PATH` | Python environment and PolaRiS-Hub scene assets, read by `runtime/environment.sh` |
| `POLARIS_KIT_EXPERIENCE` | optional Kit experience file |
| `ROBOVERIFY_GRASP_DIR` | Contact-GraspNet worker (not needed for `--dry-run`) |
| `DEEPSEEK_API_KEY` | model calls (not needed for `--dry-run`) |

## 5. Check

A dry run restores a case, renders it, builds the first model request and stops before sending it:

```bash
roboverify polaris run --method roboverify --index 0 --output dry-runs --dry-run
```

`dry-runs/<case>/model/candidates/dry-run/generation-request.json` holds the request, and
`dry-runs/<case>/entry-verification.json` the restored state digest and the success check at entry (always false).
