<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo-dark.svg">
    <img src="docs/assets/logo.svg" width="420" alt="RoboVerify">
  </picture>
</p>

<p align="center"><b>A Self-Verification Harness for Agentic Robotics</b></p>

<p align="center">
<a href="https://yzliu84.github.io/">Yize Liu</a><sup>1,*</sup>&nbsp;
<a href="https://jackyk02.github.io/">Jacky Kwok</a><sup>1,*</sup>&nbsp;
<a href="https://evelinehong.github.io/">Yining Hong</a><sup>1</sup>&nbsp;
<a href="https://luispabon.info/">Luis Pabon</a><sup>1</sup>&nbsp;
<a href="https://jadee-dao.github.io/">Jadelynn Dao</a><sup>1</sup>&nbsp;
<a href="https://excitedbutter.github.io/">Zhi Cao</a><sup>1</sup>&nbsp;
<a href="https://chongkaigao.com/">Chongkai Gao</a><sup>1</sup>
<br>
<a href="https://yejinc.github.io/">Yejin Choi</a><sup>1</sup>&nbsp;
<a href="https://www.azaliamirhoseini.com/">Azalia Mirhoseini</a><sup>1</sup>&nbsp;
<a href="https://profiles.stanford.edu/leonidas-guibas">Leonidas Guibas</a><sup>1</sup>&nbsp;
<a href="https://profiles.stanford.edu/marco-pavone?tab=bio">Marco Pavone</a><sup>2,1</sup>
</p>

<p align="center"><sup>1</sup>Stanford University&nbsp;&nbsp;&nbsp;<sup>2</sup>NVIDIA&nbsp;&nbsp;&nbsp;<sup>*</sup>Equal contribution</p>

<p align="center">
<a href="https://arxiv.org/abs/2611.40769"><img src="https://img.shields.io/badge/arXiv-2611.40769-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
<a href="https://roboverify.github.io/"><img src="https://img.shields.io/badge/Website-roboverify.github.io-1f6feb?logo=googlechrome&logoColor=white" alt="Website"></a>
<a href="https://huggingface.co/datasets/jackyk02/TakeOver-520"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Benchmark-TakeOver--520-ffcc4d" alt="TakeOver-520 on Hugging Face"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2ea44f" alt="MIT License"></a>
<img src="https://img.shields.io/badge/Python-%E2%89%A53.9-3776ab?logo=python&logoColor=white" alt="Python 3.9+">
</p>

<p align="center">
<a href="https://roboverify.github.io/"><img src="docs/assets/overview.png" width="85%" alt="RoboVerify overview: success rate versus cost per episode on RoboDojo"></a>
</p>

<p align="center">
<a href="#overview">Overview</a> ·
<a href="#benchmarks">Benchmarks</a> ·
<a href="#installation">Installation</a> ·
<a href="#quickstart">Quickstart</a> ·
<a href="#how-a-round-works">How a round works</a> ·
<a href="#repository-layout">Repository layout</a> ·
<a href="#citation">Citation</a>
</p>

## Overview

A vision-language-action policy executes a manipulation task; when it fails, an LLM agent takes over and drives the
robot to complete the task. Each round, the agent reads the robot's cameras and proprioception, may call read-only
sensor tools, and returns one bounded action.

**RoboVerify** makes each decision more reliable. It samples K candidate actions from the same state (*candidate
sampling*) and lets the same model, in a fresh context, choose one (*grounded self-verification*). The verifier treats
each candidate's explanation as an unverified claim and judges the candidates against a geometric check table computed
in code and the perception measurements pooled from all candidates. The chosen action is executed unchanged. RoboVerify
is training-free and needs no separate verifier model.

| Method | Candidates per round | Verification |
|---|---|---|
| `roboverify` | 5 (set with `--samples`) | fresh-context verifier of the same model |
| `single` | 1 | — |

Both methods use the same model (DeepSeek), generation prompt, observations, tools, action interface and control
budget. With `roboverify`, the verifier's reading of the task and stage is also passed to the next round's candidates.

## Benchmarks

[TakeOver-520](https://huggingface.co/datasets/jackyk02/TakeOver-520) consists of 520 real π0.5 failures in three simulation suites. Each episode starts at the state where the
policy failed.

| Suite | Episodes | Robot | Budget | Guide |
|---|---|---|---|---|
| `robodojo` | RoboDojo-220 | dual ARX X5 arms (Isaac Sim) | 300 controls | [examples/robodojo](examples/robodojo/README.md) |
| `robocasa` | RoboCasa-180 | PandaOmron mobile manipulator (MuJoCo) | 400 controls | [examples/robocasa](examples/robocasa/README.md) |
| `polaris` | PolaRiS-120 | Franka Panda with Robotiq 2F-85 (Isaac Sim, Gaussian splatting) | 300 controls | [examples/polaris](examples/polaris/README.md) |

Each benchmark package ships its episodes (`cases.json`) and its success check (`judge.py`); RoboVerify runs the
package's judge after every control and ends the episode at the first success.

Download the benchmark from Hugging Face (all three suites, about 37 GB, or one suite with `--include`):

```bash
hf download jackyk02/TakeOver-520 --repo-type dataset --local-dir TakeOver-520
hf download jackyk02/TakeOver-520 --repo-type dataset --include "RoboCasa-180/*" --local-dir TakeOver-520
```

Each suite directory has a `README.md` with its protocol, file layout and success rules, and a `SHA256SUMS`.

## Installation

```bash
pip install -e .
```

Each suite needs its simulator and benchmark package, the Contact-GraspNet grasp service
(`roboverify-grasp-install`) and a DeepSeek API key; see `docs/<suite>/SETUP.md`.

## Quickstart

```bash
cp examples/robocasa/config.example.env examples/robocasa/config.env   # then fill it in
set -a; source examples/robocasa/config.env; set +a
roboverify robocasa run --method roboverify --case CloseFridge-101000 --output results/roboverify
roboverify robocasa run --method single --case CloseFridge-101000 --output results/single
```

`--dry-run` writes the first model request and stops without calling the model.

## How a round works

1. The agent receives the robot's RGB-D camera images, calibration and proprioception, the original task instruction
   and its own history. The first round also includes the pre-failure history.
2. Each candidate may call read-only tools (pixel measurement, gripper pose math, history lookup, learned and
   segmentation-based grasp proposals), then returns one JSON action ([action format](docs/robocasa/ACTION_FORMAT.md)).
3. With `roboverify`, the verifier sees the pre-failure history, one record per executed round, the current
   observation, every candidate's output and tool evidence, and the geometric check table, and chooses one candidate.
   Its reading of the task and stage is passed to the next round's candidates (ROUND CONTEXT).
4. The chosen action is clipped to the per-round motion bounds and executed for 10 controls. All candidates of the next
   round continue the conversation of the executed candidate.

## Repository layout

```
src/roboverify/
  __main__.py              roboverify <suite> run ...
  agent.py                 DeepSeek agent: K candidates per round, verifier when K > 1
  deepseek_api.py          DeepSeek Chat Completions with Files API image uploads
  encoding.py, usage.py    compact model-input encoding, token-usage ledger
  grasp/                   Contact-GraspNet installer (roboverify-grasp-install) and per-episode worker
  suites/<suite>/
    cli.py                 command line
    evaluator.py           episode loop on the benchmark environment
    policy.py              per-round model input, tool dispatch, control generation
    prompts/generation.txt generation prompt shared by both methods
    models/                verifier and geometric check table
    robot/                 sensing, action parsing and bounds, per-round motion schedule
    tools/                 model-facing sensor tools
docs/<suite>/              setup and action format
examples/<suite>/          configuration template, Slurm array script, run instructions
tests/                     offline tests (no simulator, no model calls)
```

Run the offline tests with `python -m unittest discover tests`.

## Citation

```bibtex
@article{liu2026roboverify,
  title   = {RoboVerify: A Self-Verification Harness for Agentic Robotics},
  author  = {Liu, Yize and Kwok, Jacky and Hong, Yining and Pabon, Luis and Dao, Jadelynn
             and Cao, Zhi and Gao, Chongkai and Choi, Yejin and Mirhoseini, Azalia
             and Guibas, Leonidas and Pavone, Marco},
  journal = {arXiv preprint arXiv:2611.40769},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE). Files adapted from ORA keep their Apache-2.0 license (below).

## Third-party code

* `tools/segmentation.py` and `tools/topdown.py` in each suite are adapted from
  [ORA](https://github.com/hao-ai-lab/ORA) (commit `4d7a26f`, Apache-2.0); its license and notice are in
  `third_party/`.
* `roboverify-grasp-install` downloads ORA's `resident.py` (Apache-2.0) and
  [contact_graspnet_pytorch](https://github.com/uynitsuj/contact_graspnet_pytorch) (see its license), a PyTorch
  port of [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet).
