#!/usr/bin/env python3
"""Bounded follow-up: randomized held-out schedules/age, RR, and finite topology checks."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OLD = 'ad858adb41de236e9057e21e28eb58f037165538'
PROVENANCE_REV = '7831db0e1b01f00f3c0624ff979d485c1801f537'
MAIN = ROOT / 'benchmark_main_v1'
EXTRA = ROOT / 'benchmark_extra_v1'
OUT = ROOT / 'benchmark_final_checks_v1'
PY = ROOT / '.venv-rl/bin/python'
RYU = ROOT / '.venv-ryu/bin/ryu-manager'
SEEDS = [301, 309, 308, 303, 305]
SCALE_SEEDS = SEEDS[:3]
CASES = ['parallel4', 'triangle3']
LAGS = [0, 2]


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lock_json(p, value):
    if p.exists():
        if load(p) != value:
            raise RuntimeError(f'Locked input differs: {p}')
    else:
        with p.open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2, allow_nan=False)
            f.write('\n')


def revision():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    head = git('rev-parse', 'HEAD')
    if git('rev-parse', 'HEAD^') != PROVENANCE_REV or git('rev-parse', 'HEAD^^') != OLD:
        raise RuntimeError('Expected the direct follow-up to the locked benchmark revision')
    subprocess.run(['git', 'diff', '--quiet', 'HEAD', '--', ':(exclude,glob)**/*.pyc'], cwd=ROOT, check=True)
    return head


def verify_inputs():
    from dataclasses import asdict
    from sdwan_rl.policy_audit import checkpoint_config
    from sdwan_rl.experiment_protocol import resolve_run
    locked = load(MAIN / 'locked_sha256.json')
    if locked['orchestrator.py'] != '6c49e46de0c580d3f309805b0a2baa2eb5f7f859e11592f7be24590e2433167a':
        raise RuntimeError('Unexpected original orchestrator')
    for name in ('manifest.json','rl.json','telemetry.json','plan.json','orchestrator.py'):
        if sha(MAIN/name) != locked[name]:
            raise RuntimeError(f'Original input changed: {name}')
    design = load(EXTRA/'design.json')
    if design['seeds'] != SEEDS or load(EXTRA/'manifest.json') != load(MAIN/'manifest.json'):
        raise RuntimeError('Unexpected complementary benchmark provenance')
    binary = load(EXTRA/'rl_binary.json')
    if binary != design['variants']['binary']['config'] or binary != dict(load(MAIN/'rl.json'), state_representation='binary'):
        raise RuntimeError('Unexpected binary learner configuration')
    if load(EXTRA/'telemetry.json') != load(MAIN/'telemetry.json'):
        raise RuntimeError('Original telemetry differs')
    checkpoints = {}
    for s in SEEDS:
        p = EXTRA/f'train_binary_s{s}.keras'
        cfg, meta = checkpoint_config(p)
        t = EXTRA/f'train_binary_s{s}.jsonl'
        if (sha(t) != (EXTRA/f'train_binary_s{s}.audit.ok').read_text().strip()
                or meta['training_seed'] != s or meta['training_protocol'] != resolve_run(load(MAIN/'manifest.json'), 'main_train', 'train', 'online')):
            raise RuntimeError(f'Unmatched binary checkpoint: {s}')
        rows = [json.loads(line) for line in t.read_text().splitlines() if line.strip()]
        if rows[-1]['kind'] != 'complete' or rows[-1]['weights_sha256'] != meta['weights_sha256']:
            raise RuntimeError(f'Checkpoint differs from training trace: {s}')
        if asdict(cfg) != binary:
            raise RuntimeError('Checkpoint/config mismatch')
        checkpoints[str(s)] = {'model': sha(p), 'metadata': sha(Path(str(p)+'.json')), 'training_trace': sha(t)}
    return locked, binary, checkpoints


def randomized_manifest(original):
    from sdwan_rl.experiment_protocol import normalize_manifest
    rng = random.Random(20261129)
    pairs = [(onset, duration) for onset in range(2, 7) for duration in range(2, 5)
             if onset+duration-1 <= 9 and (onset, duration) != (3, 3)]
    draws = rng.sample(pairs, len(SEEDS))
    assert len({a for a,b in draws}) > 1 and len({b for a,b in draws}) > 1
    new = []
    for s,(onset,duration) in zip(SEEDS,draws):
        new.append({'id': f'fresh_lte_s{s}', 'split':'held_out_test', 'episodes':10,
                    'ticks_per_episode':6, 'traffic_mbps':{'lte':60,'satellite':15},
                    'events':[{'tunnel':'lte','start_episode':onset,'end_episode':onset+duration-1,
                               'delay_ms':125,'loss_pct':16}]})
    return normalize_manifest({'schema_version':original['schema_version'], 'scenarios':original['scenarios']+new})


def prepare():
    from sdwan_rl.experiment_protocol import resolve_run, validate_training_provenance
    from sdwan_rl.scale_cases import make_scenario
    from sdwan_rl.telemetry_core import TelemetryConfig
    head = revision()
    locked,binary,checkpoints = verify_inputs()
    manifest = randomized_manifest(load(MAIN/'manifest.json'))
    telemetry = load(MAIN/'telemetry.json')
    if telemetry != vars(TelemetryConfig()):
        raise RuntimeError('Scale runner uses the default telemetry configuration; original differs')
    original_train = resolve_run(load(MAIN/'manifest.json'),'main_train','train','online')
    for s in SEEDS:
        validate_training_provenance(original_train,resolve_run(manifest,f'fresh_lte_s{s}','held_out_test','frozen'))
    OUT.mkdir(exist_ok=True)
    lock_json(OUT/'manifest.json',manifest)
    lock_json(OUT/'rl_binary.json',binary)
    lock_json(OUT/'rl_scale.json',load(MAIN/'rl.json'))
    for lag in LAGS:
        lock_json(OUT/f'telemetry_lag{lag}.json',dict(telemetry,observation_lag_ticks=lag,carry_observations_across_episodes=True))
    for case in CASES:
        for split in ('train','held_out_test'):
            lock_json(OUT/f'{case}_{split}.json',make_scenario(case,split,12,10))
    lock_json(OUT/'parallel2_calibration.json',make_scenario('parallel2','calibration',6,4))
    rng = random.Random(290037)
    age = [(s,lag) for s in SEEDS for lag in LAGS]
    rr = [(s,mode) for s in SCALE_SEEDS for mode in ('pinned','rr')]
    rng.shuffle(age); rng.shuffle(rr)
    scale = [(case,s) for case in CASES for s in SCALE_SEEDS]
    input_names = ['manifest.json','rl_binary.json','rl_scale.json','parallel2_calibration.json'] + [f'telemetry_lag{lag}.json' for lag in LAGS] + [f'{case}_{split}.json' for case in CASES for split in ('train','held_out_test')]
    plan = {'revision':head,'script_sha256':sha(Path(__file__)), 'reference_hashes':locked,
            'extra_design_sha256':sha(EXTRA/'design.json'),'checkpoints':checkpoints,
            'age_jobs':[list(j) for j in age],'rr_jobs':[list(j) for j in rr],
            'scale_jobs':[list(j) for j in scale],
            'scope':'exploratory follow-up; same original training checkpoints for randomized age study; short finite-size checks, not convergence',
            'input_hashes':{name:sha(OUT/name) for name in input_names}}
    lock_json(OUT/'plan.json',plan)
    print('PLAN: 10 frozen age/randomized tests, 6 RR runs (3 pairs), 18 scale runs; 2904 measurement windows.',flush=True)
    for row in manifest['scenarios']:
        if row['id'].startswith('fresh_lte_'):
            print(row['id'],row['events'],flush=True)
    return plan


def base_module(head):
    spec = importlib.util.spec_from_file_location('locked_main', MAIN/'orchestrator.py')
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    base.ROOT,base.PY,base.RYU,base.OUT,base.REV = ROOT,PY,RYU,OUT,head
    base.check_revision()
    return base


def scale_training_audit(path, scenario, seed, checkpoint):
    from sdwan_rl.scale_audit import validate_measurement
    from sdwan_rl.scale_cases import digest
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    h,f = rows[0],rows[-1]
    n = len(scenario['graph']['paths'])
    meta = load(Path(str(checkpoint)+'.json'))
    if (h['kind'] != 'scale_run' or h['agent'] != 'dqn' or h['seed'] != seed or h['scenario'] != scenario
            or h['scenario_sha256'] != digest(scenario) or f['kind'] != 'complete'
            or len(rows) != scenario['episodes']*scenario['ticks_per_episode']+2
            or meta['checkpoint_sha256'] != sha(checkpoint) or meta['training_seed'] != seed
            or meta['signature'] != h['signature'] or meta['training_scenario'] != scenario
            or meta['weights_sha256'] != f['weights_sha256'] or meta['training_state'] != f['training_state']
            or f['training_state']['optimizer_updates'] <= 0):
        raise RuntimeError('Scale training/checkpoint audit failed')
    for i,r in enumerate(rows[1:-1]):
        ep,tick = divmod(i,scenario['ticks_per_episode']); ep += 1
        ack = r['controller_ack']; action = r['action']
        if (r['kind'] != 'scale_decision' or (r['episode'],r['tick']) != (ep,tick)
                or not 0 <= action < n or len(r['state']) != 3*n or len(r['next_state']) != 3*n
                or ack['action'] != action or ack['barrier_acknowledged'] is not True
                or ack['scenario_sha256'] != digest(scenario) or ack['decision_id'] != f"{h['run_id']}:{ep}:{tick}"):
            raise RuntimeError('Invalid scale training decision')
        validate_measurement(scenario,action,'off',r['measurement'])


def scale_run(base,name,scenario_file,seed,agent,checkpoint=None,secondary='off'):
    from sdwan_rl.scale_audit import audit
    from sdwan_rl.scale_cases import digest
    scenario = load(scenario_file)
    path,marker = OUT/f'{name}.jsonl',OUT/f'{name}.audit.ok'
    log,clog = OUT/f'{name}.log',OUT/f'{name}_ryu.log'
    def verify():
        if scenario['split'] == 'train':
            scale_training_audit(path,scenario,seed,checkpoint)
        else:
            r = audit(path)
            if r['scenario'] != scenario or r['seed'] != seed or r['agent'] != agent or r['secondary'] != secondary:
                raise RuntimeError('Unexpected scale run identity')
    if marker.exists():
        if marker.read_text().strip() != sha(path):
            raise RuntimeError(f'Trace changed after audit: {name}')
        verify(); print('Already audited:',name,flush=True); return path
    if any(p.exists() for p in (path,log,clog)):
        raise RuntimeError(f'Unresolved prior attempt: {name}; do not overwrite')
    if scenario['split']=='train' and (checkpoint.exists() or Path(str(checkpoint)+'.json').exists()):
        raise RuntimeError('Existing unmatched scale checkpoint')
    subprocess.run(['sudo','-v'],check=True)
    base.net_check(); base.ports_check()
    print('RUN:',name,flush=True)
    env = dict(os.environ,PYTHONPATH=str(ROOT),SDWAN_SCALE_SCENARIO=str(scenario_file),SDWAN_SCALE_SECONDARY=secondary)
    def ready():
        with urllib.request.urlopen('http://127.0.0.1:8080/ready',timeout=1) as r:
            return json.load(r)=={'scenario_sha256':digest(scenario),'secondary':secondary,'datapaths':[]}
    with clog.open('x') as ctrl:
        proc = subprocess.Popen([str(RYU),'--ofp-listen-host','127.0.0.1','--ofp-tcp-listen-port','6653',
                                 '--wsapi-host','127.0.0.1','--wsapi-port','8080','ryu_apps/scale_controller.py'],
                                cwd=ROOT,env=env,stdout=ctrl,stderr=subprocess.STDOUT)
        try:
            for _ in range(60):
                if proc.poll() is not None:
                    raise RuntimeError('Scale Ryu exited during startup')
                try:
                    if ready(): break
                except (OSError,ValueError,KeyError): pass
                time.sleep(.5)
            else: raise RuntimeError('Scale Ryu readiness timeout')
            args = ['--scenario',str(scenario_file),'--agent',agent,'--seed',str(seed),'--trace',str(path),
                    '--rl-config',str(OUT/'rl_scale.json'),'--secondary',secondary]
            if checkpoint is not None: args += ['--checkpoint',str(checkpoint)]
            if agent=='fixed': args += ['--fixed-action','0']
            with log.open('x') as output:
                subprocess.run(['sudo','-n','env',f'PYTHONPATH={ROOT}',str(PY),'-m','sdwan_rl.scale_runner','run',*args],
                               cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['sudo','-v'],check=True)
            base.net_check(); verify()
            for _ in range(20):
                if ready(): break
                time.sleep(.25)
            else: raise RuntimeError('Scale datapaths still connected')
        finally:
            if proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=10)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    marker.write_text(sha(path)+'\n')
    print('AUDIT PASSED:',name,flush=True)
    return path


def execute(plan):
    from sdwan_rl.scale_audit import audit, benchmark, rr_compare
    base = base_module(plan['revision'])
    subprocess.run(['sudo','-v'],check=True)
    base.net_check(); base.ports_check()
    for s,lag in plan['age_jobs']:
        args = ['--manifest',str(OUT/'manifest.json'),'--rl-config',str(OUT/'rl_binary.json'),
                '--telemetry-config',str(OUT/f'telemetry_lag{lag}.json'),'--agent-type','dqn','--mode','frozen',
                '--split','held_out_test','--scenario-id',f'fresh_lte_s{s}','--seed',str(s),
                '--checkpoint',str(EXTRA/f'train_binary_s{s}.keras')]
        base.run_case(f'age_s{s}_lag{lag}',args,'frozen','dqn')
    rr_paths=[]
    for s,mode in plan['rr_jobs']:
        rr_paths.append(scale_run(base,f'rr_s{s}_{mode}',OUT/'parallel2_calibration.json',s,'fixed',secondary=mode))
    lock_json(OUT/'rr_report.json',rr_compare([audit(p) for p in rr_paths],'parallel2',SCALE_SEEDS,[0]))
    scale_paths=[]
    for case,s in plan['scale_jobs']:
        ck = OUT/f'{case}_train_s{s}.keras'
        scale_run(base,f'{case}_train_s{s}',OUT/f'{case}_train.json',s,'dqn',ck)
        scale_paths.append(scale_run(base,f'{case}_test_dqn_s{s}',OUT/f'{case}_held_out_test.json',s,'dqn',ck))
        scale_paths.append(scale_run(base,f'{case}_test_greedy_s{s}',OUT/f'{case}_held_out_test.json',s,'greedy'))
    lock_json(OUT/'scale_report.json',benchmark([audit(p) for p in scale_paths],CASES,SCALE_SEEDS,['dqn','greedy']))
    base.net_check(); base.ports_check()
    archive=ROOT/'benchmark_final_checks_v1.tar.gz'
    subprocess.run(['tar','-czf',str(archive),'-C',str(ROOT),OUT.name,'scripts/final_revision_batch.py'],check=True)
    print('FINAL ARCHIVE:',archive,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','execute'])
    args=parser.parse_args()
    if os.geteuid()==0 or Path.cwd()!=ROOT or Path(sys.executable).absolute()!=PY:
        raise RuntimeError('Use the unprivileged framework directory and .venv-rl/bin/python')
    if args.command=='execute' and not os.environ.get('TMUX'):
        raise RuntimeError('Execute inside tmux')
    with (ROOT/'benchmark_final_checks_v1.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=prepare()
        if args.command=='execute': execute(plan)

if __name__=='__main__': main()
