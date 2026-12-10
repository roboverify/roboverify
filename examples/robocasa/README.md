# RoboCasa-180

180 interrupted RoboCasa episodes (18 atomic tasks × 10 cases) on the PandaOmron mobile manipulator. Each episode
starts where the base policy failed; the agent has 400 controls to complete the original task. The benchmark package's
`judge.py` decides success after every control: RoboCasa's native task check, and for NavigateKitchen also a stopped
base within 0.20 m of the target placement and facing it within 30°. The model receives the original task
instruction.

## Run

```bash
cp examples/robocasa/config.example.env examples/robocasa/config.env   # then fill it in
set -a; source examples/robocasa/config.env; set +a

# one episode
roboverify robocasa run --method roboverify --case CloseFridge-101000 --output results/roboverify
roboverify robocasa run --method single --case CloseFridge-101000 --output results/single

# all 180 cases as a Slurm array
sbatch --array=0-179 examples/robocasa/slurm_array.sh roboverify results/roboverify

# write the first model request without calling the model
roboverify robocasa run --method roboverify --index 0 --output dry-runs --dry-run
```

An episode needs one GPU (rendering and the grasp worker) and about 6 GB of host memory.

## Outputs

`<output>/<case>/` contains:

* `result.json`: `status` (`success`, `timeout`, or `error` with a traceback), `used_controls`, timings;
* `execution.mp4`: the three camera views;
* `actions.jsonl`: every executed native action with the benchmark's outcome;
* `public-history.json`: the pre-failure history given to the model;
* `model/`: every round's inputs, images, tool calls, candidate outputs, the verifier's request and reply, and the
  token-usage ledger (`model/candidates/accounting/usage-summary.json`).
