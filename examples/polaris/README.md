# PolaRiS-120

120 interrupted PolaRiS DROID episodes (6 tasks x 20 natural base-policy failures) on a fixed-base Franka Panda with a
Robotiq 2F-85 gripper, rendered in Isaac Sim with Gaussian-splat backgrounds. Each episode starts from the packaged
intervention state where the base policy failed; the recovery policy has 300 controls (15 Hz, 10 controls per model
round) to complete the original task. The model receives the original task instruction.

The benchmark package's `judge.py` checks success after every control and ends the episode at the first success:

| Task | Instruction | Success |
|---|---|---|
| DROID-BlockStackKitchen | Place and stack the blocks on top of the green tray | the block placement or stacking interrupted at the intervention, released and at rest |
| DROID-FoodBussing | Put all the foods in the bowl | a food item that was not in the bowl at the intervention, released and at rest inside it |
| DROID-MoveLatteCup | put the latte art cup on top of the cutting board | cup released, at rest and upright on the board, in the board's frame |
| DROID-OrganizeTools | put the scissor into the large container | scissors released and at rest inside the large container |
| DROID-PanClean | Use the yellow sponge to scrub the blue handle frying pan | sponge moved at least 5 cm along the pan floor |
| DROID-TapeIntoContainer | put the tape into the container | tape released and at rest inside the container |

The exact rules are in the package's `judge.py` and README; each case's `success` and `judge` entries in `cases.json`
give its subgoal.

## Configure

See `docs/polaris/SETUP.md`, then:

```bash
cp examples/polaris/config.example.env examples/polaris/config.env   # then fill it in
set -a; source examples/polaris/config.env; set +a
export PYTHONPATH=$POLARIS120_DIR/runtime/polaris-src:$PYTHONPATH
source $POLARIS120_DIR/runtime/environment.sh
```

## Run

```bash
# one episode, RoboVerify (5 candidates + grounded self-verification)
roboverify polaris run --method roboverify --case DROID-PanClean-layout-000 --output results/roboverify

# one episode, single sampling (1 candidate, no verifier)
roboverify polaris run --method single --case DROID-PanClean-layout-000 --output results/single

# all 120 cases as a Slurm array (adjust the resources in the script to your cluster)
sbatch --array=0-119 examples/polaris/slurm_array.sh roboverify results/roboverify
```

`--index` selects a case by its position in the package's `cases.json`. An episode needs one RTX GPU (rendering and the
grasp worker) and about 48 GB of host memory; each episode runs in its own process.

## Outputs

`<output>/<case>/` (the directory must not exist yet) contains:

* `result.json`: status `success` or `timeout` (or `error` with a traceback), `used_controls`,
  `first_success_control`, the case's `judge` entry, timings;
* `entry-verification.json`: digest of the restored state and the success check at entry;
* `execution.mp4`: the two camera views at 15 fps, frame 0 is the intervention state;
* `actions.jsonl`: every executed native action with the judge's result and PolaRiS' native rubric (diagnostic);
* `scoring-state.jsonl`: robot joints, every object's root state and the judge's details after each control;
* `public-history.json`, `prefix-actions.npz`: the pre-failure history given to the model;
* `decisions/`: the executed action of every round;
* `model/`: every round's inputs, images, tool calls, candidate outputs, verifier requests and replies, the executed
  feedback and the token-usage ledger (`model/candidates/accounting/`).
