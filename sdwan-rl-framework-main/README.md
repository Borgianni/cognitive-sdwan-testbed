# Framework implementation

This directory contains the Python/Mininet implementation of the [Cognitive SD-WAN Testbed](../README.md). The public interface supports controlled, packet-level benchmarking of cognitive tunnel-selection policies.

## Start here

| Guide | Purpose |
| --- | --- |
| [Environment setup](docs/ubuntu24-environment.md) | Linux dependencies and separate RL/Ryu environments |
| [Smoke tests](docs/reference_smoke_v1/README.md) | Staged validation before a formal experiment |
| [Benchmark protocol](docs/benchmark-protocol.md) | Training, frozen evaluation, comparators, calibration and multi-path experiments |
| [Reference artifact](benchmarks/reference/README.md) | Original scenario manifests, configurations, locked designs and result extract |

Run commands from this directory. The dual-path runner is `python -m sdwan_rl.runners`; the configurable multi-path/multi-site runner is `python -m sdwan_rl.scale_runner`. Both require an authorized isolated Linux testbed and use guarded network teardown. Use `--help` to inspect available CLI arguments.

## Implementation components

- `sdwan_rl/agents/`: DQN, Expected SARSA, EWMA, greedy utility and random policies.
- `sdwan_rl/env.py`, `config.py`: observation encoding and reward definitions.
- `sdwan_rl/telemetry_core.py`, `telemetry_runtime.py`, `udp_measure.py`: overlapping measurement windows and primary/probe streams.
- `sdwan_rl/experiment_protocol.py`, `policy_audit.py`, `benchmark_audit.py`: split, checkpoint and trace validation.
- `sdwan_rl/scale_cases.py`, `scale_runner.py`: finite path catalogs and competing-flow scenarios.
- `sdwan_rl/statistical_report.py`, `telemetry_audit.py`, `scale_audit.py`: run-level reporting.
- `ryu_apps/`: data-plane actuation and forwarding evidence.

## Offline validation

After installing the learning environment:

```bash
.venv-rl/bin/python scripts/preflight.py --imports
.venv-rl/bin/python -m unittest discover -s tests -v
```

Run the controller import checks separately using the controller environment. These checks complement, rather than replace, the staged Linux integration smoke tests. The historical orchestration scripts have host-specific guards; the [benchmark protocol](docs/benchmark-protocol.md) describes the general CLI workflow.

## Extending the benchmark

Define a new explicit scenario manifest and complete learning/telemetry configurations. Implement the policy using the agent interface, register it in the appropriate runner, and test its action and checkpoint semantics before evaluating it. Reuse the same workload, observations, reward definition, and evaluation split for meaningful comparisons. Changing the path catalog can require reinitializing and retraining the learned policy.
