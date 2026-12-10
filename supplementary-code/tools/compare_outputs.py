"""Compare the outputs of tools/run_all.py with expected/ or with another run.

Usage:
    python tools/compare_outputs.py RUN_DIR expected      # numbers against the paper's outputs
    python tools/compare_outputs.py RUN_DIR OTHER_RUN_DIR  # two runs, file by file

Run time fields (wall_s) are ignored. Against expected/ every number of the
expected file is compared and the largest absolute and relative differences are
reported (relative differences of values near zero can look large: read the
absolute one); a rerun on
another platform should agree to the printed precision of the paper's tables.
Between two runs, JSON files must hold identical values and all other files
(figures, printed output) identical bytes, apart from run times.
"""
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_all import cases  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
TIME = re.compile(r"""(["']wall_s["']:\s*)[-+0-9.eE]+""")
NUM = re.compile(r'[-+]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?')


def expected_name(case, out_file):
    """Path in expected/ that holds the paper's output of a case (None if there is none)."""
    if case.startswith('scan_'):
        return 'scan/' + case[5:] + '.json'
    if case.startswith(('one_sided_', 'pixel_coupling_')) or case in ('pupil_contrast', 'zero_order'):
        return 's16/' + Path(out_file).name
    if case == 'phase_sensitivity':
        return 'phase_sensitivity.txt'
    if case in ('fig_optics', 'fig_geometry'):
        return None
    return case + '.json'


def leaves(x, path=''):
    """Yield (path, value) for every leaf of a JSON value, skipping run times."""
    if isinstance(x, dict):
        for k, v in x.items():
            if k != 'wall_s':
                yield from leaves(v, f'{path}/{k}')
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f'{path}[{i}]')
    else:
        yield path, x


def numbers(path):
    if path.suffix == '.json':
        data = json.loads(path.read_text())
        if path.name.startswith('onaxis') and isinstance(data, list):
            # expected/onaxis.json lists the same cases in another order
            data = sorted(data, key=lambda r: (r['strip_carrier'], r['dir']))
        return dict(leaves(data))
    vals = NUM.findall(TIME.sub(r'\1', path.read_text()))
    return {f'#{i}': float(v) for i, v in enumerate(vals)}


def against_expected(run):
    worst = 0.0
    for case, (_, _, _, out_file) in sorted(cases(HERE / 'expected').items()):
        name = expected_name(case, out_file)
        got = run / case / out_file
        if name is None or not (run / case).exists():
            continue
        if not got.exists():
            print(f'MISSING  {case}')
            continue
        a, b = numbers(got), numbers(HERE / 'expected' / name)
        if set(b) - set(a):
            print(f'MISSING KEYS {case}: {sorted(set(b) - set(a))[:5]}')
            continue
        extra = sorted(set(a) - set(b))  # fields added after the paper's run (e.g. one_sided *_m3)
        dabs = drel = 0.0
        for k in b:
            x, y = a[k], b[k]
            if isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
                if x != y:
                    d = abs(x - y)
                    dabs = max(dabs, d)
                    drel = max(drel, d / max(abs(y), 1e-300))
            elif x != y:
                print(f'VALUE    {case}{k}: {x!r} != {y!r}')
        worst = max(worst, drel)
        note = f' (rerun also has {", ".join(e.strip("/") for e in extra)})' if extra else ''
        print(f'{"SAME" if dabs == 0 else "CLOSE":8} {case}: max |diff| {dabs:.3g}, max rel {drel:.3g}{note}')
    print(f'largest relative difference: {worst:.3g}')


def between_runs(a, b):
    bad = n = 0
    for fa in sorted(p for p in a.rglob('*') if p.is_file()):
        rel = fa.relative_to(a)
        fb = b / rel
        n += 1
        if not fb.exists():
            print(f'ONLY IN {a.name}: {rel}')
            bad += 1
            continue
        if fa.suffix == '.json':
            same = dict(leaves(json.loads(fa.read_text()))) == dict(leaves(json.loads(fb.read_text())))
        elif fa.suffix in ('.txt', '.log'):
            same = TIME.sub(r'\1', fa.read_text()) == TIME.sub(r'\1', fb.read_text())
        else:
            same = fa.read_bytes() == fb.read_bytes()
        if not same:
            print(f'DIFFERS: {rel}')
            bad += 1
    extra = [p for p in b.rglob('*') if p.is_file() and not (a / p.relative_to(b)).exists()]
    for p in extra:
        print(f'ONLY IN {b.name}: {p.relative_to(b)}')
    print(f'{n - bad} of {n} files identical; {len(extra)} files only in {b.name}')
    return bad + len(extra)


if __name__ == '__main__':
    run, other = Path(sys.argv[1]), Path(sys.argv[2])
    if other.resolve() == (HERE / 'expected').resolve() or other.name == 'expected':
        against_expected(run)
    else:
        sys.exit(1 if between_runs(run, other) else 0)
