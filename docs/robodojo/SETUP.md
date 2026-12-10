# RoboDojo-220 setup

This guide goes from a Linux GPU machine to one finished RoboDojo-220 episode. There are two simulator paths; pick one
in step 2 from your NVIDIA driver:

| Driver (`nvidia-smi`) | Simulator | Notes |
|---|---|---|
| 580.x production branch | **A.** Isaac Sim 5.1 / Isaac Lab 2.3 (RoboDojo's own install) | Bit-for-bit replay of the recorded prefix. |
| 590 and newer (595, 610, 615, ...) | **B.** Isaac Sim 6.2 / Isaac Lab 3.0 with `docs/robodojo/robodojo-isaacsim6.patch` | Isaac Sim 5.1 segfaults on these drivers. Run with `--restore-intervention-state`. |

Path B was tested on an Ubuntu container with 2x RTX 4090, driver 595.91.07 (CUDA 13.5) and Miniconda, using about
120 GB of disk (about 40 GB RoboDojo assets, 16 GB benchmark data, 30 GB Isaac Sim and conda environments, the rest
results and caches).

Paths used below; substitute your own:

```bash
export WORK=/root                       # where everything is checked out
export ROBOVERIFY=$WORK/roboverify      # this repository
export ROBODOJO=$WORK/RoboDojo          # RoboDojo source checkout
export DATA=$WORK/data/robodojo220      # RoboDojo-220 benchmark package (step 4)
export ASSETS=$WORK/assets220           # merged RoboDojo + benchmark assets (step 4)
export GRASP=$WORK/grasp-service        # Contact-GraspNet worker (step 6)
```

---

## 1. System packages

Isaac Sim renders through Vulkan. A minimal container image lacks the Vulkan loader and the GL/X libraries that the
NVIDIA driver and Isaac Sim load:

```bash
apt-get update
apt-get install -y libvulkan1 vulkan-tools libglu1-mesa libegl1 libgl1 libx11-6 libxext6 libxt6 \
                   xvfb xauth git git-lfs
```

Check that the GPU is visible to Vulkan (`vulkaninfo --summary` lists your NVIDIA GPU). Without these packages the
server log shows `vkCreateInstance failed ... ERROR_INCOMPATIBLE_DRIVER` and
`CUDA libs are present, but no suitable CUDA GPU was found!`, and camera capture fails at the first reset.

Install Miniconda if `conda` is not available, and the Hugging Face CLI (`pip install -U huggingface_hub`).

The evaluator sets `OMNI_KIT_ACCEPT_EULA=YES` for the simulator server it starts; set it yourself in shells where you
run Isaac Sim directly (the smoke test below).

## 2. Simulator

Clone RoboDojo with its submodules (Isaac Lab fork, cuRobo, XPolicyLab):

```bash
git clone --recursive https://github.com/robodojo-benchmark/RoboDojo $ROBODOJO
```

The Isaac Sim 6 patch was made against RoboDojo commit `f57e163`
(`[scripts] chore: bump XPolicyLab submodule to latest main`); `git -C $ROBODOJO checkout f57e163` if `main` has moved
and the patch no longer applies.

### Path A: Isaac Sim 5.1 / Isaac Lab 2.3 (driver 580.x)

```bash
cd $ROBODOJO
bash scripts/install.sh -i               # creates the `RoboDojo` conda env (Python 3.11, Isaac Sim 5.1, Isaac Lab 2.3, cuRobo)
conda activate RoboDojo
pip install -e $ROBOVERIFY --no-deps     # the simulator server is part of this package
```

`ROBODOJO_PYTHON` is then `$(conda run -n RoboDojo which python)` and `ROBODOJO_KIT_ARGS` stays empty.

**Driver requirement.** Isaac Sim 5.1 needs a production-branch 580.x driver (NVIDIA validates 580.65.06 on Linux).
Newer feature-branch drivers (595.x, 610, 615) segfault in `librtx.scenedb.plugin.so` on the first RTX frame, even
for an empty `SimulationApp({"headless": True})`. Single-GPU rendering, path tracing, disabling DLSS, `xvfb-run`,
alternative Vulkan ICD files and swapping in Isaac Sim 6's `scenedb` library do not avoid it
([isaac-sim/IsaacSim#648](https://github.com/isaac-sim/IsaacSim/discussions/648),
[#912](https://github.com/isaac-sim/IsaacSim/issues/912)). The driver comes from the host, so a container cannot work
around it; use path B instead.

### Path B: Isaac Sim 6.2 / Isaac Lab 3.0 (driver 590+)

Isaac Sim 6.2 renders on the newer drivers. RoboDojo is written against Isaac Lab 2.3, so it needs the compatibility
patch `docs/robodojo/robodojo-isaacsim6.patch`. Every change in it is version-gated, so Isaac Sim 5.1 keeps working.

**B.1 Apply the RoboDojo patch.**

```bash
cd $ROBODOJO
git switch -c isaacsim6
git apply $ROBOVERIFY/docs/robodojo/robodojo-isaacsim6.patch
```

What it changes:

| File | Change |
|---|---|
| `utils/isaac_compat.py` (new) | Shims: `acquire_physx_interface` and `create_mdl_material` (moved/removed in 6.x); RTX render settings without `RenderCfg` (removed in Isaac Lab 3.0); a torch-backend `omni.physics.tensors` view for the legacy `isaacsim.core.prims` wrappers; headless `SimulationContext.render()` that pumps Kit so Replicator annotators get frames; quaternion order conversion (Isaac Lab 3.0 uses xyzw, RoboDojo wxyz). |
| `env_cfg/rendering_modes/*.kit` (new) | Isaac Lab 2.3's `performance`/`balanced`/`quality` render presets, vendored. |
| `env/environment/base_env.py` | Render and PhysX settings through the shims; physics context optional. |
| `env/environment/isaac/isaac_rl_env.py`, `direct_rl_env.py` | Version-aware `PhysxCfg`; environment cloning only on 2.3 (one env on 3.0). |
| `env/robot_manager/robot_manager.py`, `robot_config/{x5,franka}.py` | Quaternion order of Isaac Lab poses and initial states. |
| `env/scene_manager/objects/*.py`, `env/camera_manager/camera_manager.py` | Legacy physics view and MDL material through the shims. |
| `env/camera_manager/capture/camera_view.py` | Raises on an undersized tiled camera buffer instead of segfaulting. |

**B.2 Create the environment and install Isaac Sim 6.2.**

```bash
conda create -y -n isaac6 python=3.12
conda activate isaac6
pip install -U pip
pip install "isaacsim[all,extscache]==6.2.0" --extra-index-url https://pypi.nvidia.com
```

**B.3 Install Isaac Lab 3.0** (upstream, not RoboDojo's 2.3 fork):

```bash
git clone --branch v3.0.0 --depth 1 https://github.com/isaac-sim/IsaacLab.git $WORK/IsaacLab3
cd $WORK/IsaacLab3
./isaaclab.sh --install none             # installs the isaaclab* packages into the active env (torch 2.11 + cu130)
```

**B.4 Install cuRobo and RoboDojo's Python dependencies.**

```bash
cd $ROBODOJO/third_party/curobo
pip install -e ".[cu12]" --no-build-isolation      # builds the CUDA extensions; takes several minutes
python -c "from curobo.batch_motion_planner import BatchMotionPlanner; print('curobo ok')"

pip install toml prettytable gymnasium==1.2.1 trimesh einops flatdict==4.0.0 onnx hidapi "pyglet<2" packaging \
            omegaconf pyyaml transforms3d open3d msgpack msgpack-numpy imageio imageio-ffmpeg \
            opencv-python-headless scikit-learn matplotlib websockets huggingface_hub
pip install "packaging==26.0"            # cuRobo pulls a newer one; isaacsim-core 6.2 requires packaging<=26.0
pip install -e $ROBOVERIFY --no-deps     # the simulator server is part of this package
```

**B.5 Kit arguments.** RoboDojo uses the legacy `isaacsim.core.*` extensions, which Isaac Sim 6 moved to
`extsDeprecated` and no longer loads by default. Enable them through `ROBODOJO_KIT_ARGS`:

```bash
SP=$(python -c "import site; print(site.getsitepackages()[0])")
export ROBODOJO_KIT_ARGS="--ext-folder $SP/isaacsim/extsDeprecated --enable isaacsim.core.prims \
--enable isaacsim.core.utils --enable isaacsim.core.api --enable isaacsim.sensors.camera"
```

`ROBODOJO_PYTHON` is then `$(conda run -n isaac6 which python)`.

**Replay on Isaac Sim 6.2.** Isaac Sim 6.2 ships a newer PhysX, so replaying the recorded base-policy prefix does not
reproduce the recorded scene exactly: the arms match, but free objects can drift by several
centimetres. Run episodes with `--restore-intervention-state`: the prefix is still replayed and its comparison kept in
`prefix-verification.json` under `replay`; then the recorded intervention state (robot joints, rigid and articulated
objects with their velocities) is written into the simulator and checked against the recording (`restored`). The
recovery itself runs on Isaac Sim 6.2 physics.

### Smoke test

From `$ROBODOJO`, with either environment, check that Isaac Sim starts and renders:

```bash
cd $ROBODOJO
OMNI_KIT_ACCEPT_EULA=YES $ROBODOJO_PYTHON -c "from isaacsim import SimulationApp; a = SimulationApp({'headless': True}); \
import omni.kit.app; [omni.kit.app.get_app().update() for _ in range(10)]; print('render ok'); a.close()"
```

A segfault in `librtx.scenedb.plugin.so` here is the driver problem described under path A.

## 3. RoboDojo assets

Download RoboDojo's assets (about 39 GB) into its source tree:

```bash
cd $ROBODOJO
bash scripts/init_assets.sh
# or: hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset --include "Assets/*" --local-dir $ROBODOJO
```

## 4. Benchmark package

The RoboDojo-220 package is part of [TakeOver-520](https://huggingface.co/datasets/jackyk02/TakeOver-520) on Hugging Face: `cases.json`, `judge.py`, `sources/` (the
recorded base-policy episodes) and the `Assets/` the episodes were recorded with, about 16 GB in total:

```bash
hf download jackyk02/TakeOver-520 --repo-type dataset --include "RoboDojo-220/*" --local-dir $TAKEOVER
DATA=$TAKEOVER/RoboDojo-220
cd $DATA && sha256sum -c SHA256SUMS --quiet && echo checksums ok
```

Set `ROBODOJO220_DIR=$DATA`. RoboVerify scores every episode with the package's `judge.py`.

Its `Assets/` holds only `Eval_Layout/` and `Object/`. Build a merged asset directory with RoboDojo's assets and the
benchmark's `Eval_Layout/` and `Object/` on top (the benchmark's files take precedence; they differ from RoboDojo's
only in `Object/RoboDojo/Rigid/mug/00014/metadata.json`):

```bash
R=$ROBODOJO/Assets; B=$DATA/Assets; M=$ASSETS
mkdir -p $M
for d in $R/*; do case $(basename $d) in Object|Eval_Layout) ;; *) ln -sfn $(readlink -f $d) $M/ ;; esac; done
for d in Object Eval_Layout; do  # hard-linked copies, so the overrides do not touch RoboDojo's checkout
  cp -al $(readlink -f $R/$d) $M/$d && cp -r --remove-destination $B/$d/. $M/$d/
done
```

Set `ROBODOJO_ASSETS=$ASSETS`. Hard links need `$ASSETS` on the same filesystem as `$ROBODOJO`; otherwise use `cp -a`.

### Case format

`$ROBODOJO220_DIR/cases.json` is a JSON list; relative `source` paths resolve against its directory:

```json
[{"id": "stack_blocks_by_language-013", "task": "stack_blocks_by_language", "layout_id": 17,
  "intervention": 334, "budget": 300, "source": "sources/stack_blocks_by_language-src13"}]
```

`source` is a recorded base-policy episode with `executed-actions.npz` (key `actions`, Nx14),
`scene/<tick>.npz` for tick 0 and the intervention, and `observations/<tick>.npz` camera snapshots. The evaluator
replays the actions up to `intervention`, requires the replayed (or restored) scene to match
the recorded one, and then starts the recovery policy.

## 5. Success check

Every episode is scored with the benchmark package's `judge.py` (`$ROBODOJO220_DIR` is on the simulator server's
`PYTHONPATH`; the server loads `judge:make_judge`). `make_judge(session, case_id)` is called at the intervention and
returns an object with

* `update()`, called after every control (the session exposes `env`, `obs`, `step_id`, `success`, `terminated` and
  `truncated`);
* `status()`, returning `{"status": "running" | "success" | "failure", "complete": bool, ...}`.

The judge checks the case's rule from `cases.json` after every recovery control: the episode succeeds when the rule
holds for the case's `hold` consecutive controls (placement targets must stay within 8 mm / 12 degrees), fails on a
RoboDojo constraint violation, and a native full-task success also counts as success. The judge runs inside the
simulator; the model sees only the original task instruction and the robot's sensors. Episodes end at success, at a
native termination or after 300 recovery controls (`timeout`).

## 6. Grasp service

`propose_grasps` uses PyTorch Contact-GraspNet in a separate worker process. With a CUDA build of PyTorch in the
controller's interpreter (either simulator environment works):

```bash
roboverify-grasp-install $GRASP
```

This fetches PyTorch Contact-GraspNet with its checkpoint and ORA's grasp-service adapter at fixed commits and creates
a virtual environment for the worker. Set `ROBOVERIFY_GRASP_DIR=$GRASP`. Each episode starts its own worker on the
episode's GPU.

## 7. Model

Set `DEEPSEEK_API_KEY`. Images are sent through the DeepSeek Files API and cached per episode. The evaluator removes
the key from the simulator server's environment.

## 8. Configuration

```bash
cp examples/robodojo/config.example.env examples/robodojo/config.env   # then fill it in
set -a; source examples/robodojo/config.env; set +a
```

| Variable | Purpose |
|---|---|
| `ROBODOJO220_DIR` | benchmark package (`cases.json`, `judge.py`, `sources/`) |
| `ROBODOJO_ROOT` | RoboDojo source checkout; the server runs from it |
| `ROBODOJO_PYTHON` | interpreter of the RoboDojo / Isaac Lab environment |
| `ROBODOJO_ASSETS` | optional: merged asset directory (step 4) |
| `ROBODOJO_KIT_ARGS` | optional: extra Isaac Sim Kit arguments (path B, step B.5) |
| `ROBOVERIFY_GRASP_DIR` | grasp service (not needed for `--dry-run`) |
| `DEEPSEEK_API_KEY` | DeepSeek API |

For path B on the machine above:

```bash
ROBODOJO220_DIR=/root/data/robodojo220
ROBODOJO_ROOT=/root/RoboDojo
ROBODOJO_PYTHON=/root/miniconda3/envs/isaac6/bin/python
ROBODOJO_ASSETS=/root/assets220
ROBODOJO_KIT_ARGS="--ext-folder /root/miniconda3/envs/isaac6/lib/python3.12/site-packages/isaacsim/extsDeprecated --enable isaacsim.core.prims --enable isaacsim.core.utils --enable isaacsim.core.api --enable isaacsim.sensors.camera"
ROBOVERIFY_GRASP_DIR=/root/grasp-service
DEEPSEEK_API_KEY=...
```

## 9. Run one episode

Check the offline tests and the first model request first; neither calls the model:

```bash
cd $ROBOVERIFY
python -m unittest tests.test_robodojo
roboverify robodojo run --method roboverify --case stack_blocks-013 --output dry-runs --dry-run
```

Then run a full episode (add `--restore-intervention-state` on path B):

```bash
roboverify robodojo run --method roboverify --case stack_blocks-013 --output results/roboverify --restore-intervention-state
```

The first server start compiles shaders and can take several minutes; later starts are much faster. On a multi-GPU
machine, run episodes in parallel by pinning each to a GPU with `CUDA_VISIBLE_DEVICES=<n>`. The outputs are described
in [examples/robodojo/README.md](../../examples/robodojo/README.md).

## 10. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Segfault in `librtx.scenedb.plugin.so` on startup | Isaac Sim 5.1 on a 590+ driver. Use a 580.x driver or path B. |
| `vkCreateInstance failed ... ERROR_INCOMPATIBLE_DRIVER` | Missing Vulkan/GL packages (step 1). |
| `Simulator server exited during startup; see sim.log` | Read `<output>/<case>/sim.log`. Common: `ROBODOJO_KIT_ARGS` missing on path B, wrong `ROBODOJO_ASSETS`. |
| Import errors for `isaacsim.core.*` or `isaacsim.sensors.camera` (path B) | `ROBODOJO_KIT_ARGS` does not enable the deprecated extensions (step B.5). |
| `Intervention state differs from the recorded one` | The prefix replay drifted. Expected on path B without `--restore-intervention-state`; on path A, check that `ROBODOJO_ASSETS` includes the benchmark overrides. |
| pip reports `isaacsim-core 6.2.0.0 requires packaging<=26.0` | `pip install "packaging==26.0"` in the simulator environment (path B). |
| `judge` cannot be imported | `ROBODOJO220_DIR` must point to the benchmark package, which contains `judge.py`. |

## Simulator server reference

The evaluator starts one simulator server per episode with `ROBODOJO_PYTHON`, from the RoboDojo source root:

```
$ROBODOJO_PYTHON -m roboverify.suites.robodojo.env.server --task <task> --output <output>/<case>/sim --port <port>
```

`src/` of this repository, the RoboDojo root, its `XPolicyLab/` submodule and `ROBODOJO220_DIR` are put on the
server's `PYTHONPATH`, and the server is started with the library search path the controller process started with.
The server needs only numpy, scipy, Pillow, imageio and msgpack on top of RoboDojo. It loads the task with the dual ARX
X5 configuration (`arx_x5.yml`), disables the native policy loop and motion planner, and serves these operations to
the evaluator:

| Operation | Effect |
|---|---|
| `reset(seed)` | reset the recorded layout |
| `chunk_step(actions)` | execute 1-15 native 14-D joint actions (left joints, left jaw, right joints, right jaw) |
| `restore_state(path)` | write a recorded scene state (robots, objects, velocities) into the simulator |
| `observation` | the public observation after the last control |
| `eef_joint_target(targets)` | one bounded IK step from both link6 pose targets to a 14-D joint action |
| `begin_recovery(case_id)` | mark the intervention: extend the native step limit, start the judge |
| `status` | recovery outcome so far |
| `finish(reason)` | close the episode |

The server records `public/states.jsonl` (the public state after every control), `public/observations/` (camera
snapshots every 10 controls), `private/scene/` (object and robot state, used only to verify the replay) and a video.
