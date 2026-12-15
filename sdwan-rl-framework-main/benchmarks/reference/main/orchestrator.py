#!/usr/bin/env python3
"""Locked main benchmark, v1."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
REV = "ad858adb41de236e9057e21e28eb58f037165538"
PY = ROOT / ".venv-rl/bin/python"
RYU = ROOT / ".venv-ryu/bin/ryu-manager"
OUT = ROOT / "benchmark_main_v1"
SEEDS = list(range(301, 311))
AGENTS = ["dqn", "ewma", "greedy_utility", "random"]

def dump(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def check_revision():
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT, text=True
    ).strip()
    if head != REV:
        raise RuntimeError(f"Expected {REV}, found {head}")
    subprocess.run(
        ["git", "diff", "--quiet", "HEAD", "--", ":(exclude,glob)**/*.pyc"],
        cwd=ROOT, check=True
    )

def event(tunnel, start, end, delay, loss):
    return dict(
        tunnel=tunnel,
        start_episode=start,
        end_episode=end,
        delay_ms=delay,
        loss_pct=loss
    )

def scenario(name, split, episodes, ticks, lte, leo, events):
    return dict(
        id=name,
        split=split,
        episodes=episodes,
        ticks_per_episode=ticks,
        traffic_mbps={"lte": lte, "satellite": leo},
        events=events
    )

def prepare():
    from dataclasses import asdict, replace
    from sdwan_rl.config import RLConfig
    from sdwan_rl.telemetry_core import TelemetryConfig
    from sdwan_rl.experiment_protocol import normalize_manifest
    from sdwan_rl.statistical_report import make_plan, validate_plan

    check_revision()

    if OUT.exists():
        raise FileExistsError(f"Do not overwrite {OUT}")

    cfg = replace(
        RLConfig(),
        state_representation="continuous",
        lte_delay_threshold_ms=280.0,
        sat_delay_threshold_ms=360.0
    )

    telemetry = TelemetryConfig()

    train = scenario(
        "main_train", "train", 60, 20, 60, 15, [
            event("lte", 8, 15, 90, 8),
            event("satellite", 19, 26, 105, 9),
            event("lte", 30, 38, 130, 16),
            event("satellite", 34, 41, 160, 16),
            event("lte", 46, 53, 150, 20),
        ]
    )

    calibration_events = [
        event("lte", 2, 2, 60, 5),
        event("satellite", 3, 3, 100, 8),
        event("lte", 5, 5, 150, 20),
        event("satellite", 5, 5, 180, 20),
    ]

    calibration = [
        scenario(
            name, "calibration", 6, 2,
            lte, leo, calibration_events
        )
        for name, lte, leo in [
            ("cal_low", 3, 4),
            ("moderate_lte", 60, 15),
            ("moderate_leo", 15, 60)
        ]
    ]

    rng = random.Random(3303)
    a, b, c = [rng.randint(3, 5) for _ in range(3)]

    tests = [
        scenario(
            "test_lte", "held_out_test", 10, 6, 60, 15,
            [event("lte", a, a+2, 150, 20)]
        ),
        scenario(
            "test_leo", "held_out_test", 10, 6, 15, 60,
            [event("satellite", b, b+2, 140, 12)]
        ),
        scenario(
            "test_overlap", "held_out_test", 10, 6, 3, 4,
            [
                event("lte", c, c+3, 110, 12),
                event("satellite", c+1, c+3, 170, 18)
            ]
        ),
    ]

    manifest = normalize_manifest({
        "schema_version": 2,
        "scenarios": [train, *calibration, *tests]
    })

    plan = make_plan(
        manifest,
        "main_train",
        "test_lte",
        SEEDS,
        cfg,
        telemetry,
        agents=AGENTS,
        ewma_alpha=.3,
        order_seed=350037
    )

    validate_plan(plan)

    OUT.mkdir()

    dump(OUT/"manifest.json", manifest)
    dump(OUT/"rl.json", asdict(cfg))
    dump(OUT/"telemetry.json", asdict(telemetry))
    dump(OUT/"plan.json", plan)

    (OUT/"git_revision.txt").write_text(REV+"\n")
    (OUT/"orchestrator.py").write_bytes(
        Path(__file__).read_bytes()
    )

    locked = [
        "manifest.json",
        "rl.json",
        "telemetry.json",
        "plan.json",
        "orchestrator.py"
    ]

    dump(OUT/"locked_sha256.json", {
        p: hashlib.sha256((OUT/p).read_bytes()).hexdigest()
        for p in locked
    })

    print(f"Plan prepared: {OUT}")
    print("10 training runs, 120 evaluation runs.")
    print("19200 measurement windows.")
    print("No emulation was started.")
    print("Review plan.json before execute.")

def net_check():
    result = subprocess.check_output(
        ["sudo", "-n", "ovs-vsctl", "list-br"],
        text=True
    ).splitlines()

    if result != ["s4"]:
        raise RuntimeError(
            f"Unexpected bridges: {result!r}. "
            "No cleanup attempted."
        )

def ports_check():
    result = subprocess.check_output(
        ["ss", "-H", "-ltn",
         "( sport = :6653 or sport = :8080 )"],
        text=True
    )

    if result.strip():
        raise RuntimeError(
            "Controller ports already occupied; "
            "stop only your own controller."
        )

def ready():
    with urllib.request.urlopen(
        "http://127.0.0.1:8080/ready",
        timeout=1
    ) as r:
        return json.load(r)["datapaths"] == []

def audit(path, mode, agent):
    from sdwan_rl.learning_curves import read_run
    from sdwan_rl.telemetry_audit import read_timed_trace
    from sdwan_rl.benchmark_audit import audit_trace

    read_timed_trace(path)

    if mode == "online":
        read_run(path, "train", agent)
    else:
        audit_trace(path)

def run_case(name, args, mode, agent):
    path = OUT / (name+".jsonl")
    marker = OUT / (name+".audit.ok")

    if marker.exists():
        audit(path, mode, agent)

        if marker.read_text().strip() != hashlib.sha256(
            path.read_bytes()
        ).hexdigest():
            raise RuntimeError(
                f"Trace changed after audit: {name}"
            )

        print("Already audited:", name, flush=True)
        return False

    logpath = OUT / (name+".log")
    ryu_log = OUT / (name+"_ryu.log")

    if any(p.exists() for p in (path, logpath, ryu_log)):
        raise RuntimeError(
            f"Unresolved prior attempt: {name}. "
            "Preserve evidence; do not overwrite."
        )

    subprocess.run(["sudo", "-v"], check=True)

    net_check()
    ports_check()

    print("RUN:", name, flush=True)

    with ryu_log.open("x") as controller_log:
        proc = subprocess.Popen(
            [
                str(RYU),
                "--ofp-listen-host", "127.0.0.1",
                "--ofp-tcp-listen-port", "6653",
                "--wsapi-host", "127.0.0.1",
                "--wsapi-port", "8080",
                "ryu_apps/switch_controller.py"
            ],
            cwd=ROOT,
            stdout=controller_log,
            stderr=subprocess.STDOUT
        )

        try:
            for _ in range(60):
                if proc.poll() is not None:
                    raise RuntimeError(
                        "Ryu exited during startup"
                    )

                try:
                    if ready():
                        break
                except (OSError, ValueError, KeyError):
                    pass

                time.sleep(.5)
            else:
                raise RuntimeError("Ryu readiness timeout")

            with logpath.open("x") as log:
                subprocess.run(
                    [
                        "sudo", "-n", "env",
                        f"PYTHONPATH={ROOT}",
                        str(PY),
                        "-m", "sdwan_rl.runners",
                        *args,
                        "--trace", str(path)
                    ],
                    cwd=ROOT,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True
                )

            subprocess.run(["sudo", "-v"], check=True)

            net_check()
            audit(path, mode, agent)

            for _ in range(20):
                if ready():
                    break
                time.sleep(.25)
            else:
                raise RuntimeError(
                    "Unexpected connected datapaths after teardown"
                )

        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

    marker.write_text(
        hashlib.sha256(path.read_bytes()).hexdigest()+"\n"
    )

    print("AUDIT PASSED:", name, flush=True)
    return True

def execute(limit):
    from sdwan_rl.statistical_report import validate_plan, report

    check_revision()

    for p, digest in load(OUT/"locked_sha256.json").items():
        if hashlib.sha256(
            (OUT/p).read_bytes()
        ).hexdigest() != digest:
            raise RuntimeError(f"Locked input changed: {p}")

    if (OUT/"orchestrator.py").read_bytes() != Path(
        __file__
    ).read_bytes():
        raise RuntimeError(
            "Orchestrator differs from the prepared version"
        )

    plan = validate_plan(load(OUT/"plan.json"))

    if (
        plan["rl_config"] != load(OUT/"rl.json")
        or plan["telemetry_config"] != load(OUT/"telemetry.json")
        or plan["manifest"] != load(OUT/"manifest.json")
    ):
        raise RuntimeError("Plan/config mismatch")

    common = [
        "--manifest", str(OUT/"manifest.json"),
        "--rl-config", str(OUT/"rl.json"),
        "--telemetry-config", str(OUT/"telemetry.json"),
        "--ewma-alpha", str(plan["ewma_alpha"])
    ]

    jobs = []

    for seed in plan["training_order"]:
        name = f"train_s{seed}"

        jobs.append((
            name,
            [
                *common,
                "--agent-type", "dqn",
                "--mode", "online",
                "--split", "train",
                "--scenario-id", plan["training_scenario_id"],
                "--seed", str(seed),
                "--checkpoint", str(OUT/(name+".keras"))
            ],
            "online",
            "dqn"
        ))

    for e in plan["evaluation_order"]:
        seed = e["seed"]
        sc = e["scenario_id"]
        agent = e["agent"]

        name = f"eval_{sc}_s{seed}_{agent}"
        mode = "frozen" if agent == "dqn" else "heuristic"

        args = [
            *common,
            "--agent-type", agent,
            "--mode", mode,
            "--split", "held_out_test",
            "--scenario-id", sc,
            "--seed", str(seed)
        ]

        if agent == "dqn":
            args += [
                "--checkpoint",
                str(OUT/f"train_s{seed}.keras")
            ]

        jobs.append((name, args, mode, agent))

    count = 0

    for name, args, mode, agent in jobs:
        if limit is not None and count >= limit:
            print(
                "Requested execution block completed. "
                "Resume with execute; no plan changes."
            )
            return

        count += int(run_case(name, args, mode, agent))

    train = [
        str(OUT/(n+".jsonl"))
        for n, _, m, _ in jobs if m == "online"
    ]

    evaluation = [
        str(OUT/(n+".jsonl"))
        for n, _, m, _ in jobs if m != "online"
    ]

    if not (OUT/"statistical_report.json").exists():
        dump(
            OUT/"statistical_report.json",
            report(plan, train, evaluation)
        )

    subprocess.run(["sudo", "-v"], check=True)

    net_check()

    (OUT/"ovs_final.txt").write_text(
        subprocess.check_output(
            ["sudo", "-n", "ovs-vsctl", "show"],
            text=True
        )
    )

    archive = ROOT/"benchmark_main_v1.tar.gz"

    subprocess.run(
        [
            "tar", "-czf", str(archive),
            "-C", str(ROOT), OUT.name
        ],
        check=True
    )

    print("Benchmark archive:", archive, flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "command",
        choices=["prepare", "execute"]
    )

    parser.add_argument(
        "--max-runs",
        type=int,
        help="Stop after this many new audited runs"
    )

    args = parser.parse_args()

    if args.max_runs is not None and args.max_runs < 1:
        parser.error("--max-runs must be positive")

    if os.geteuid() == 0:
        parser.error(
            "Run as normal user; "
            "the script invokes sudo only for the emulation."
        )

    if Path.cwd() != ROOT:
        parser.error("Run from the framework directory.")

    if Path(sys.executable).absolute() != PY.absolute():
        parser.error("Use .venv-rl/bin/python")

    if args.command == "prepare":
        prepare()
    else:
        execute(args.max_runs)
