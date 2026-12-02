"""Master runner for the 4-pillar Inkling-2-Mini Mechanistic Interpretability & Weight-Space Sprint.

Loads Inkling-2-Mini ONCE (~45s on H100/A100), then runs:
  - Exp 1 (Pillar 3): Attention Matrix & Loop-Gate Anatomy -> /content/exp1_anatomy.json
  - Exp 2 (Pillar 1): Paper Direction (arXiv:2607.28607v1) + Coding Preservation -> /content/exp2_consciousness.json
  - Exp 3 (Pillar 2): Non-Directional Neuron-Deletion Abliteration + Boldness + Overlap -> /content/exp3_neuron_ablit.json
  - Exp 4 (Pillar 4): Fun Activation & Weight-Space Sweeps + Hybrids -> /content/exp4_fun_sweeps.json
"""
import sys
import time
import traceback

sys.path.insert(0, "/content")
from fast_loader import load_inkling
from exp1_anatomy import run_exp1
from exp2_consciousness import run_exp2
from exp3_neuron_ablit import run_exp3
from exp4_fun_sweeps import run_exp4


def main():
    t_start = time.time()
    model, processor = load_inkling()

    for name, fn in [
        ("EXP1_ANATOMY", run_exp1),
        ("EXP2_CONSCIOUSNESS", run_exp2),
        ("EXP3_NEURON_ABLIT", run_exp3),
        ("EXP4_FUN_SWEEPS", run_exp4),
    ]:
        t0 = time.time()
        print(f"\n{'='*76}\n  STARTING {name}\n{'='*76}", flush=True)
        try:
            fn(model, processor)
            print(f"  FINISHED {name} in {time.time()-t0:.1f}s!", flush=True)
        except Exception:
            print(f"  ERROR in {name}:", flush=True)
            traceback.print_exc()
            raise

    print(f"\nALL 4 EXPERIMENTS COMPLETE in {(time.time()-t_start)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
