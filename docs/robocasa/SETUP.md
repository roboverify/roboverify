# RoboCasa-180 setup

## 1. Simulator and benchmark

Install RoboCasa and robosuite as described by the RoboCasa-180 benchmark package, then install this repository into
the same interpreter:

```bash
pip install -e .
```

Rendering uses EGL (`MUJOCO_GL=egl`, set automatically) on a GPU. Set `ROBOCASA180_DIR` to the RoboCasa-180 package
directory (part of [TakeOver-520](https://huggingface.co/datasets/jackyk02/TakeOver-520); `hf download jackyk02/TakeOver-520 --repo-type dataset --include "RoboCasa-180/*"
--local-dir $TAKEOVER`). RoboVerify uses its

* `cases.json`: the 180 episodes (`id`, `task`, `instruction`, `intervention`, `budget`, `success`, `judge` and the
  episode files);
* `benchmark.py`: the `Recovery` environment, which restores the intervention state, owns the 400-control budget and
  runs the package's `judge.py` after every control;
* `episodes/<id>/prefix.h5`: the public prefix (observations up to the intervention, actions before it).

The success rules are those of the package's `judge.py` (RoboCasa's native task check; NavigateKitchen also accepts a
stopped base facing the target within 30°); its README lists them per task.

## 2. Grasp service

`propose_grasps` uses PyTorch Contact-GraspNet in a separate worker process. With a CUDA build of PyTorch in the
current interpreter:

```bash
roboverify-grasp-install /path/to/grasp-service
```

This fetches PyTorch Contact-GraspNet with its checkpoint and ORA's grasp-service adapter at fixed commits and creates
a virtual environment for the worker. Set `ROBOVERIFY_GRASP_DIR` to that directory. Each episode starts its own worker
on the episode's GPU.

## 3. Model

Set `DEEPSEEK_API_KEY`. Images are sent through the DeepSeek Files API and cached per episode.

## 4. Configuration

```bash
cp examples/robocasa/config.example.env examples/robocasa/config.env   # then fill it in
set -a; source examples/robocasa/config.env; set +a
```

| Variable | Purpose |
|---|---|
| `ROBOCASA180_DIR` | benchmark package |
| `ROBOVERIFY_GRASP_DIR` | grasp service (not needed for `--dry-run`) |
| `DEEPSEEK_API_KEY` | DeepSeek API |
