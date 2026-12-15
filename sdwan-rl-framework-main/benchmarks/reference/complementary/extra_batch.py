import fcntl, hashlib, importlib.util, json, os, random, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MAIN = ROOT / 'benchmark_main_v1'
OUT = ROOT / 'benchmark_extra_v1'
PY = ROOT / '.venv-rl/bin/python'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def load(p):
    return json.loads(p.read_text())

def lock_json(p, obj):
    if p.exists():
        if load(p) != obj:
            raise RuntimeError(f'Locked input differs: {p}')
    else:
        with p.open('x') as f:
            json.dump(obj, f, indent=2, allow_nan=False)
            f.write('\n')

def design(plan, cfg):
    seeds = plan['training_order'][:5]
    variants = {
        'binary': ('dqn', dict(cfg, state_representation='binary')),
        'no_cost': ('dqn', dict(cfg, w_d=0.0)),
        'sarsa': ('expected_sarsa', dict(cfg)),
    }
    scenarios = sorted(s['id'] for s in plan['manifest']['scenarios']
                       if s['split'] == 'held_out_test')
    train = [(v,s) for s in seeds for v in variants]
    evals = [(v,s,c) for s in seeds for c in scenarios for v in variants]
    rng = random.Random(271126)
    rng.shuffle(train)
    rng.shuffle(evals)
    return seeds, variants, train, evals

def main():
    if os.geteuid() == 0 or not os.environ.get('TMUX'):
        raise RuntimeError('Run unprivileged inside tmux')

    if Path.cwd() != ROOT or Path(sys.executable).absolute() != PY:
        raise RuntimeError('Use framework directory and .venv-rl/bin/python')

    lock = (ROOT / 'benchmark_extra_v1.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

    locked = load(MAIN/'locked_sha256.json')

    if sha(MAIN/'orchestrator.py') != '6c49e46de0c580d3f309805b0a2baa2eb5f7f859e11592f7be24590e2433167a':
        raise RuntimeError('Unexpected original orchestrator')

    for name in ('manifest.json','rl.json','telemetry.json','plan.json','orchestrator.py'):
        if sha(MAIN/name) != locked[name]:
            raise RuntimeError(f'Original input changed: {name}')

    spec = importlib.util.spec_from_file_location(
        'locked_main', MAIN/'orchestrator.py'
    )
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    base.ROOT = ROOT
    base.PY = PY
    base.RYU = ROOT/'.venv-ryu/bin/ryu-manager'
    base.OUT = OUT
    base.check_revision()

    plan = load(MAIN/'plan.json')
    cfg = load(MAIN/'rl.json')

    from sdwan_rl.statistical_report import validate_plan
    from sdwan_rl.config import RLConfig
    validate_plan(plan)

    seeds, variants, train, evals = design(plan, cfg)

    OUT.mkdir(exist_ok=True)

    lock_json(OUT/'design.json', {
        'seeds': seeds,
        'variants': {
            k: {'agent':a,'config':c}
            for k,(a,c) in variants.items()
        },
        'training_order': [list(x) for x in train],
        'evaluation_order': [list(x) for x in evals],
        'reference_hashes': locked,
        'script_sha256': sha(Path(__file__)),
        'sarsa_alpha': 0.01,
        'scope': 'exploratory; original scenarios and matched reference seeds'
    })

    lock_json(OUT/'manifest.json', load(MAIN/'manifest.json'))
    lock_json(OUT/'telemetry.json', load(MAIN/'telemetry.json'))

    for v,(agent,c) in variants.items():
        RLConfig(**c)
        lock_json(OUT/f'rl_{v}.json', c)

    def run(v,s,scenario=None):
        agent,_ = variants[v]
        training = scenario is None

        name = (
            f'train_{v}_s{s}' if training
            else f'eval_{v}_{scenario}_s{s}'
        )

        mode = 'online' if training else 'frozen'
        suffix = '.npz' if agent == 'expected_sarsa' else '.keras'
        checkpoint = OUT/f'train_{v}_s{s}{suffix}'

        args = [
            '--manifest', str(OUT/'manifest.json'),
            '--rl-config', str(OUT/f'rl_{v}.json'),
            '--telemetry-config', str(OUT/'telemetry.json'),
            '--agent-type', agent,
            '--mode', mode,
            '--split', 'train' if training else 'held_out_test',
            '--scenario-id',
            plan['training_scenario_id'] if training else scenario,
            '--seed', str(s),
            '--checkpoint', str(checkpoint)
        ]

        if agent == 'expected_sarsa':
            args += ['--sarsa-alpha','0.01']

        base.run_case(name,args,mode,agent)

        if not checkpoint.is_file() or not Path(str(checkpoint)+'.json').is_file():
            raise RuntimeError(f'Missing checkpoint: {checkpoint}')

    subprocess.run(['sudo','-v'],check=True)
    base.net_check()
    base.ports_check()

    print(
        f'BATCH: {len(train)} training, {len(evals)} evaluations. Seeds: {seeds}',
        flush=True
    )

    for v,s in train:
        run(v,s)

    for v,s,scenario in evals:
        run(v,s,scenario)

    subprocess.run(['sudo','-v'],check=True)
    base.net_check()
    base.ports_check()

    archive = ROOT/'benchmark_extra_v1.tar.gz'

    subprocess.run([
        'tar','-czf',str(archive),
        '-C',str(ROOT),OUT.name,'extra_batch.py'
    ],check=True)

    print('Benchmark archive:',archive,flush=True)

if __name__ == '__main__':
    main()
