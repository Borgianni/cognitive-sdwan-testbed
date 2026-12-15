# Cognitive SD-WAN Testbed

**An open-source packet-level framework for reproducible benchmarking of cognitive SD-WAN tunnel selection.**

The framework provides a common experimental environment for comparing learning-based and heuristic routing policies under controlled topologies, workloads, and transport impairments. It integrates Mininet, Linux Traffic Control and NetEm, Ryu, and OpenFlow. The scientific objective is to evaluate and diagnose routing policies, rather than establish the universal superiority of a particular algorithm.

## What the framework provides

- Configurable logical overlay paths, transport profiles, background traffic, and impairment schedules.
- Binary and normalized continuous observations, with a shared configurable QoS/cost reward.
- DQN, Expected SARSA, latency-based EWMA, multi-metric greedy utility, and seeded random selection.
- Concurrent per-path measurements, independently routed primary traffic, forwarding acknowledgements and verification.
- Separate calibration, training, and frozen evaluation, with checkpoint identity and observation-age tracking.
- Run-level statistical analysis, trace audits, and versioned reference experiments.

### Architecture

```mermaid
flowchart LR
    T["Measurement runner"] --> O["Observation encoder"]
    O --> P["Routing policy"]
    P --> C["Ryu / OpenFlow"]
    C --> N["Mininet data plane"]
    N --> T
    T --> R["Reward and trace"]
    R --> P
```

The reward updates learning agents only during training; frozen evaluation disables learning and exploration. Telemetry and forwarding verification operate periodically rather than at production line rate.

## Getting started

Use an isolated Linux test machine or VM. The reference experiments used Ubuntu 24.04, Python 3.12, Mininet, Open vSwitch, and separate Python environments for learning and Ryu.

```bash
git clone https://github.com/Borgianni/cognitive-sdwan-testbed.git
cd cognitive-sdwan-testbed/sdwan-rl-framework-main
```

1. Follow the [environment setup](sdwan-rl-framework-main/docs/ubuntu24-environment.md).
2. Run the [staged smoke tests](sdwan-rl-framework-main/docs/reference_smoke_v1/README.md).
3. Use the [benchmark protocol and commands](sdwan-rl-framework-main/docs/benchmark-protocol.md) for controlled experiments.
4. Consult the [reference configurations and results](sdwan-rl-framework-main/benchmarks/reference/README.md) to reproduce the experimental design.

The runner requires privileged network operations. Keep the controller bound to loopback, use an exclusive test host, and never perform global Mininet/OVS cleanup on a shared or operational network.

## Reference experiments

| Campaign | Completed runs | Decisions | Scope |
| --- | ---: | ---: | --- |
| Main benchmark | 130 | 19,200 | Ten DQN training seeds; frozen evaluation against three baselines in three held-out scenarios |
| Complementary benchmark | 60 | 20,700 | Binary observations, cost ablation, Expected SARSA |
| Extended checks | 34 | 2,904 | Randomized schedules, observation lag, four paths, three sites, packet reordering |
| Total | 224 | 42,804 | Excludes separate calibration and smoke experiments |

These are the completed experiments in the reference study, not a claim that every possible configuration is validated. The corresponding source commits are preserved:

- [Main and complementary experiments — ad858ad](https://github.com/Borgianni/cognitive-sdwan-testbed/tree/ad858adb41de236e9057e21e28eb58f037165538)
- [Extended checks — 2ef040c](https://github.com/Borgianni/cognitive-sdwan-testbed/tree/2ef040ce7eaba5dc842e2e067b09aedb9d623ab4)

The current source on `main` retains the experimental implementation and presents the cleaned public documentation. See the [artifact index](sdwan-rl-framework-main/benchmarks/reference/README.md) for the original locked plans, configuration files, orchestration provenance, and a compact extract of the measured results. Full trace and checkpoint archives are maintained separately by the authors.

## Modeling scope

The testbed studies SD-WAN overlay path selection over preconfigured logical paths. LTE-, LEO-, and terrestrial-like labels denote synthetic transport profiles, not physical radio or orbital models. The implementation does not reproduce commercial tunnel establishment, GRE/IPsec/VXLAN encapsulation, or vendor SLA engines. The larger-topology experiments demonstrate bounded configurability, not arbitrary-size scalability or cross-topology transfer of a trained policy.

## Project layout

| Location | Purpose |
| --- | --- |
| [sdwan_rl](sdwan-rl-framework-main/sdwan_rl/) | Policies, environment, telemetry, runtime, audits, statistics |
| [ryu_apps](sdwan-rl-framework-main/ryu_apps/) | OpenFlow controllers |
| [scripts](sdwan-rl-framework-main/scripts/) | Preflight and experiment entry points |
| [tests](sdwan-rl-framework-main/tests/) | Unit and regression tests |
| [docs](sdwan-rl-framework-main/docs/) | Setup and experimental workflow |
| [benchmarks/reference](sdwan-rl-framework-main/benchmarks/reference/) | Versioned reference inputs and results |

## Citation and license

Please cite this repository as a software artifact using [CITATION.cff](CITATION.cff) and identify the commit used for your experiments. The code is distributed under the [MIT License](LICENSE).
