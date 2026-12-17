# Reference benchmark artifact

This directory contains the reference experimental configurations, reproducibility metadata, and measured result extracts for the Cognitive SD-WAN Testbed.

## Source revisions

| Scope | Exact implementation commit |
| --- | --- |
| Main and complementary campaigns | [ad858adb41de236e9057e21e28eb58f037165538](https://github.com/Borgianni/cognitive-sdwan-testbed/tree/ad858adb41de236e9057e21e28eb58f037165538) |
| Extended campaign | [2ef040ce7eaba5dc842e2e067b09aedb9d623ab4](https://github.com/Borgianni/cognitive-sdwan-testbed/tree/2ef040ce7eaba5dc842e2e067b09aedb9d623ab4) |

Use the [experimental workflow](../../docs/benchmark-protocol.md) to run the reference configurations on an exclusive Linux test host.

## Reference inputs

| Directory | Contents |
| --- | --- |
| [main](main/) | scenario manifest, RL and telemetry configuration, locked statistical plan, SHA-256 lock, source revision and orchestrator |
| [complementary](complementary/) | matched-seed design, three variant configurations, manifest, telemetry and batch script |
| [extended](extended/) | randomized schedule manifest, lag configurations, finite topology graphs, ordering scenario, and locked plan with checkpoint digests |
| [calibration](calibration/) | Fixed-route and load-diagnostic manifests, probe plan, run order, RTT candidates and threshold grid |

The [extended orchestration script](../../scripts/final_revision_batch.py) records the campaign workflow and expects its specified checkpoint inputs and host configuration. The general CLI instructions are in the experimental workflow.

## Completed campaign scope

- Main: 10 trainings and 120 evaluations, 19,200 decisions. Reference continuous DQN; EWMA, greedy utility and random baselines.
- Complementary: 15 trainings and 45 evaluations, 20,700 decisions. Binary representation, removal of cost weight and Expected SARSA on five common seeds.
- Extended: 10 observation-age runs, six ordering diagnostics and 18 finite-topology runs, 2,904 decisions.
- Calibration: 36 fixed-route probe-on/off runs (432 windows), with separate load diagnostics and preliminary smoke runs.

The three main campaigns contain 224 completed runs and 42,804 decisions; calibration and smoke runs are additional.

## Measured result extract

The file [impairment_qos.csv](impairment_qos.csv) contains measured run-level primary packet loss (percent) and echo-conditioned RTT (milliseconds), rounded to eight decimal places, for the 120 main and 45 complementary evaluations during the declared impairment windows. Each row represents one independent seeded evaluation. The five matched reference seeds are selected from the main rows for comparisons with the complementary variants. The file [observation_age.csv](observation_age.csv) contains the five paired observation-age results; an empty first-LEO tick denotes a policy that did not switch.

Reference main means (primary loss %, RTT ms):

| Policy | LTE impairment | LEO impairment | Overlap |
| --- | ---: | ---: | ---: |
| Continuous DQN | 19.45 / 474.11 | 5.26 / 279.52 | 14.18 / 426.75 |
| EWMA | 7.66 / 341.62 | 4.03 / 250.30 | 12.00 / 395.77 |
| Greedy utility | 8.09 / 345.67 | 3.89 / 250.23 | 12.46 / 401.60 |
| Random | 13.30 / 393.66 | 9.28 / 362.49 | 14.99 / 451.12 |

These results do not establish universal RL superiority. The controlled protocol enables observation of fixed path preferences, condition-dependent switching, and cost/QoS trade-offs.

## Archive identifiers

Full experiment archives are retained separately and are not included in this repository.

| Archive | SHA-256 |
| --- | --- |
| benchmark_main_v1.tar.gz | `6d302a88e623952dfca8e2c7fdafe078f8e2cc0a15aee27b35cbc24cd0061e02` |
| benchmark_extra_v1.tar.gz | `0394585417560d1de47eb617581235a7fcc9551ca5ad14be631c87d093a5681c` |
| benchmark_final_checks_v1.tar.gz | `72ff831d3378dc86496fb8c191266ac731cca13d4ad9a86c1929860c65bd063e` |

The public data files are `impairment_qos.csv` and `observation_age.csv`. Additional analysis outputs, raw traces, and model checkpoints are retained separately.

## Interpretation

Loss is computed from unique primary packets received relative to packets sent. RTT is conditional on successful echoes. The main impairment windows are episodes 3–5 (LTE), 4–6 (LEO), and 3–6 (overlap). Each run is the statistical replicate. The complementary, finite-topology and lag experiments are exploratory; no production timing, physical LTE/LEO fidelity, arbitrary-size scalability, or cross-catalog policy transfer is implied.
