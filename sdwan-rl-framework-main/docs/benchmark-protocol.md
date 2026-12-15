# Experimental workflow

Use the [environment setup](ubuntu24-environment.md) and [smoke test](reference_smoke_v1/README.md) before running formal experiments. Commands below are CLI examples for an authorized, exclusive Linux testbed. They reproduce the experimental configuration, not necessarily the exact stochastic packet arrivals or learned weights of a previous run. Run each replicate with a fresh controller process and network; retain failed attempts and complete trace files separately.

## 1. Reference inputs

The [reference artifact](../benchmarks/reference/README.md) includes the original manifests and complete JSON configurations. All commands below run from the framework directory. Use distinct output directories and do not overwrite existing checkpoints, metadata, or traces.

```bash
REF="$PWD/benchmarks/reference"
mkdir -p runs
.venv-rl/bin/python -m sdwan_rl.runners --help
```

For the exact historical software versions, use a detached worktree at the appropriate [recorded commit](../benchmarks/reference/README.md#source-revisions) and copy the reference inputs from the current checkout into that worktree. The older source revisions do not contain the later public documentation.

## 2. Dual-path evaluation

Start the local controller in a separate terminal:

```bash
.venv-ryu/bin/ryu-manager \
  --ofp-listen-host 127.0.0.1 --ofp-tcp-listen-port 6653 \
  --wsapi-host 127.0.0.1 --wsapi-port 8080 \
  ryu_apps/switch_controller.py
```

Check its readiness at `http://127.0.0.1:8080/ready` before starting a runner. Review the existing OVS and Linux interface inventory; a collision is a stop condition.

### Train one reference DQN

```bash
sudo env PYTHONPATH="$PWD" "$PWD/.venv-rl/bin/python" -m sdwan_rl.runners \
  --agent-type dqn --mode online --split train \
  --manifest "$REF/main/manifest.json" --scenario-id main_train --seed 301 \
  --rl-config "$REF/main/rl.json" --telemetry-config "$REF/main/telemetry.json" \
  --checkpoint runs/train_s301.keras --trace runs/train_s301.jsonl
```

### Evaluate the frozen checkpoint

Restart the controller in a fresh process, then run:

```bash
sudo env PYTHONPATH="$PWD" "$PWD/.venv-rl/bin/python" -m sdwan_rl.runners \
  --agent-type dqn --mode frozen --split held_out_test \
  --manifest "$REF/main/manifest.json" --scenario-id test_lte --seed 301 \
  --rl-config "$REF/main/rl.json" --telemetry-config "$REF/main/telemetry.json" \
  --checkpoint runs/train_s301.keras --trace runs/eval_test_lte_s301_dqn.jsonl
```

The runner validates checkpoint provenance and disables learning and exploration. Repeat for the other held-out scenarios without retraining. The main plan specifies ten seeds, the training order and all 120 evaluation jobs.

### Run a comparator

After restarting the controller, use:

```bash
sudo env PYTHONPATH="$PWD" "$PWD/.venv-rl/bin/python" -m sdwan_rl.runners \
  --agent-type greedy_utility --mode heuristic --split held_out_test \
  --manifest "$REF/main/manifest.json" --scenario-id test_lte --seed 301 \
  --rl-config "$REF/main/rl.json" --telemetry-config "$REF/main/telemetry.json" \
  --ewma-alpha 0.3 --trace runs/eval_test_lte_s301_greedy_utility.jsonl
```

Use `ewma` or `random` instead of `greedy_utility` for the other comparators, with separate trace names. Greedy maximizes the reference utility from the preceding observations; EWMA uses RTT. Neither learns during evaluation. Follow the locked run order for a complete reproduction.

### Complementary learning agents

Use the original manifest and telemetry files under `$REF/complementary/` and the appropriate complete RL configuration:

| Variant | Agent type | RL file | Checkpoint suffix |
| --- | --- | --- | --- |
| Calibrated binary | dqn | rl_binary.json | .keras |
| Cost removal | dqn | rl_no_cost.json | .keras |
| Expected SARSA | expected_sarsa | rl_sarsa.json | .npz |

Train and freeze independently for each seed in `complementary/design.json`. Use `--sarsa-alpha 0.01` for both Expected SARSA modes. The complementary comparison uses the five matched seeds and is exploratory.

## 3. Calibration and observation-age diagnostics

The calibration directory includes the fixed-route manifest, threshold grid, delay candidates, and paired probe-on/off plan. To execute a calibration cell, start a fresh standard controller as above and run:

```bash
sudo env PYTHONPATH="$PWD" "$PWD/.venv-rl/bin/python" -m sdwan_rl.probe_impact run \
  --manifest "$REF/calibration/calibration_manifest.json" \
  --scenario-id cal_low --seed 101 --action 0 --probes on \
  --trace runs/cal_low_s101_a0_on.jsonl
```

Repeat the exact cells and order in `calibration/run_order.tsv` with unique trace names. The off arm is fixed-route, not a learning evaluation. Compare with `sdwan_rl.probe_impact compare --plan ... --traces ...`; consult its help for analysis inputs. The threshold sweep is a snapshot diagnostic rather than a separate training campaign.

For the observation-age experiment, reuse the calibrated-binary checkpoints with `extended/manifest.json`, `extended/rl_binary.json`, and the lag-0/lag-2 telemetry files. For seed 301 the scenario is `fresh_lte_s301`; use the corresponding seed-specific scenario for the other four checkpoints. Both arms carry observations across episode boundaries. Use a source revision containing the additive-manifest provenance validation (the extended reference commit). Retain the same checkpoint and seed across the paired lag arms.

## 4. Configurable path catalogs and packet ordering

The extended directory provides the original explicit graphs and scenarios for four parallel paths and a three-site graph with a shared transit segment. For example, start the scale controller in a separate terminal:

```bash
PYTHONPATH="$PWD" SDWAN_SCALE_SCENARIO="$PWD/benchmarks/reference/extended/parallel4_train.json" \
  .venv-ryu/bin/ryu-manager --ofp-listen-host 127.0.0.1 \
  --ofp-tcp-listen-port 6653 --wsapi-host 127.0.0.1 --wsapi-port 8080 \
  ryu_apps/scale_controller.py
```

Then train one model:

```bash
sudo env PYTHONPATH="$PWD" "$PWD/.venv-rl/bin/python" -m sdwan_rl.scale_runner run \
  --scenario "$REF/extended/parallel4_train.json" --agent dqn --seed 301 \
  --rl-config "$REF/extended/rl_scale.json" \
  --checkpoint runs/parallel4_s301.keras --trace runs/parallel4_train_s301.jsonl
```

For frozen testing, restart the scale controller with `parallel4_held_out_test.json`, then use that scenario with the same seed/checkpoint and a new trace. Run greedy with `--agent greedy` and no checkpoint. Repeat the two catalogs and three seeds specified in `extended/plan.json`. Do not reuse a checkpoint across different ordered path catalogs.

For the ordering diagnostic, use `extended/parallel2_calibration.json`, `--agent fixed --fixed-action 0`, and matched `--secondary pinned` or `--secondary rr`; set `SDWAN_SCALE_SECONDARY` to the corresponding value when starting the scale controller. Restart the controller between arms. The route distribution and controller processing differ as well as packet order; the diagnostic does not isolate a causal QoS effect of reordering.

## 5. Audit and statistical reporting

The original main plan locks scenarios, seeds, agents, evaluation order, windows, and four primary contrasts. Preserve complete JSONL traces and checkpoint metadata. Run the offline report using the learning environment:

```bash
.venv-rl/bin/python -m sdwan_rl.statistical_report report \
  --plan "$REF/main/plan.json" \
  --training runs/train_s*.jsonl \
  --evaluation runs/eval_*.jsonl \
  --output runs/statistical_report.json
```

This command expects a complete main evaluation matrix; an example run alone is insufficient. Use `sdwan_rl.telemetry_audit timing` for timing reports, `sdwan_rl.scale_audit benchmark` for multi-path runs, and `sdwan_rl.scale_audit rr` for the ordering diagnostic. Their CLI help specifies the required inputs.

Compute physical QoS from the primary stream, not from the reward probes. Pool primary sent/received counts within a run and window; weight RTT by received echo counts within a run, and interpret RTT conditional on successful echoes. Give independent run values equal weight across seeds. Retain all seeds. The main primary paired contrasts use exact sign-flip tests and Holm correction; their interpretation depends on the paired-difference assumptions. Other comparisons are descriptive/exploratory. A nonsignificant probe-on/off comparison does not establish equivalence.

The source of the historical batch orchestration is preserved for provenance. Those scripts enforce the original commit and host-specific bridge inventory; they are not portable launchers for arbitrary Linux machines. The general CLI procedures above do not require the historical bridge configuration.
