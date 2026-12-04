#!/usr/bin/env python3
"""Extract the last Python code block from each `batch-paged` sample and score it with the
SwarmEvolve circle-packing evaluator."""
import json, os, re, subprocess, sys, tempfile
from pathlib import Path

BENCH = Path.home()/'.local/src/ai/SwarmEvolve/benchmarks'
PROB = BENCH/'problems'/'circle_packing_26'

def blocks(text):
    return re.findall(r'```(?:python)?\n(.*?)```', text, re.S)

def extract(text):
    bs = blocks(text)
    if bs: return bs[-1]
    i = text.rfind('def construct_packing')
    if i < 0: i = text.rfind('import numpy')
    return text[i:] if i >= 0 else ''

def score(code):
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)/'prog.py'
        p.write_text(code)
        r = subprocess.run([sys.executable, str(BENCH/'evaluation.py'), 'circle_packing_26', str(p)],
                           capture_output=True, text=True, timeout=120)
        try: return json.loads(r.stdout)
        except Exception: return {'combined_score': 0.0, 'error': r.stdout[-300:]+r.stderr[-300:]}

path = sys.argv[1]
text = open(path).read()
parts = re.split(r'^=== \[\d+\].*===$', text, flags=re.M)[1:]
print(f'{len(parts)} samples in {path}')
for i, part in enumerate(parts):
    code = extract(part)
    m = score(code) if code.strip() else {'combined_score': 0.0, 'error': 'no code block'}
    print(f'sample {i}: score {m.get("combined_score", 0):.4f}  sum={m.get("sum_radii")}  valid={m.get("valid")} '
          f'code_chars={len(code)}  {str(m.get("error",""))[:80]}')
