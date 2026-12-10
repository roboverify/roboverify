# RoboDojo-220

220 interrupted RoboDojo episodes on the dual ARX X5 (11 tasks x 20 cases), each a real failure of a pi0.5 policy.
Each episode replays the base policy up to the intervention tick; the agent then has 300 controls to complete the
interrupted subgoal, which the benchmark's judge checks inside the simulator after every control (see
[docs/robodojo/SETUP.md](../../docs/robodojo/SETUP.md#5-success-check)). The model receives the original task
instruction.

## Run

```bash
cp examples/robodojo/config.example.env examples/robodojo/config.env   # then fill it in
set -a; source examples/robodojo/config.env; set +a

# one episode
roboverify robodojo run --method roboverify --case stack_blocks-013 --output results/roboverify
roboverify robodojo run --method single --case stack_blocks-013 --output results/single

# all 220 cases as a Slurm array
sbatch --array=0-219 examples/robodojo/slurm_array.sh roboverify results/roboverify

# write the first model request without calling the model
roboverify robodojo run --method roboverify --index 0 --output dry-runs --dry-run
```

On Isaac Sim 6.2 (setup path B) add `--restore-intervention-state` (with the Slurm script, set
`RESTORE_INTERVENTION_STATE=1`). An episode needs one GPU (simulator rendering and the grasp worker).

## Outputs

`<output>/<case>/` contains:

* `result.json`: `status` (`success`, `failure`, `timeout`, or `error` with a traceback), `used_controls`, timings;
* `prefix-verification.json`: the replayed (and, with `--restore-intervention-state`, restored) scene against the
  recorded one at tick 0 and at the intervention;
* `sim/`: the server's recording (public states, camera snapshots, video `sensors.mp4`, private scene state);
* `sim.log`: the simulator server log;
* `actions.jsonl`: every executed joint action with the judge's outcome after it;
* `decisions/`: the executed action of every round;
* `public-history.json`: the pre-failure history given to the model;
* `model/`: every round's inputs, images, tool calls, candidate outputs, the verifier's request and reply, the
  executed-control feedback and the token-usage ledger (`model/candidates/accounting/usage-summary.json`).
