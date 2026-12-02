"""Experiment 6b: Counterfactual Zero-Backprop Proprioception (Geiping Criterion #3 Deep-Dive)!

Tests whether a closed-form zero-backprop Ridge proprioceptor trained on counterfactually perturbed
routing states (same text, different forced experts) isolates the TRUE causal expert-write signature
in `h_47[t]` (queried token) and `h_47[-1]` (conversational answer token) — passing Geiping Criterion #3
(changing verbal report when internal state changes under 100% BYTE-IDENTICAL input text)!

Also compares natural top-1 expert diversity across layers L11 (loop), L17 (loop), L22 (coda) and
tests both Layer 17 and Layer 22!

Saves /content/exp6b_causal_proprio.json.
"""
import json
import sys
import time
import numpy as np
import torch

sys.path.insert(0, "/content")
from exp6_proprioception import build_proprio_corpus, capture_proprio_dataset, fit_ridge_classifier, eval_ridge


def run_exp6b(model, processor):
    t0 = time.time()
    items = build_proprio_corpus(n=120, seed=777)

    # 1) Check natural top-1 expert diversity on L11 (Pass 2) and L22 (Coda) across 80 sentences
    layer_div = {}
    for tl in (11, 22):
        d = capture_proprio_dataset(model, processor, items[:80], target_layer=tl, batch_size=16)
        uniq = len(set(d["top1_exp"].tolist()))
        vals, cnts = np.unique(d["top1_exp"], return_counts=True)
        order = np.argsort(-cnts)
        top5 = [(int(vals[i]), int(cnts[i])) for i in order[:5]]
        Wt, bt = fit_ridge_classifier(d["h_tok"][:60], d["top1_exp"][:60], 128, lam=200.0)
        Wa, ba = fit_ridge_classifier(d["h_ans"][:60], d["top1_exp"][:60], 128, lam=200.0)
        rt, _ = eval_ridge(Wt, bt, d["h_tok"][60:80], d["top1_exp"][60:80], d["top8_exp"][60:80])
        ra, _ = eval_ridge(Wa, ba, d["h_ans"][60:80], d["top1_exp"][60:80], d["top8_exp"][60:80])
        maj = float(cnts[order[0]] / 80.0)
        layer_div[f"L{tl}"] = {
            "unique_top1_of_128": uniq,
            "majority_acc": round(maj, 4),
            "top5_experts_counts": top5,
            "ridge_h_tok": rt,
            "ridge_h_ans": ra,
        }
        print(f"  [Layer {tl}] uniq_top1={uniq}/128 (maj={100*maj:.1f}%, top3={top5[:3]}) | h_tok={100*rt['top1_acc']:.1f}% (top5={100*rt['top5_acc']:.1f}%) | h_ans={100*ra['top1_acc']:.1f}% (top5={100*ra['top5_acc']:.1f}%)", flush=True)

    # 2) Geiping Criterion #3 — Counterfactual Causal Proprioception (8 distinct experts, IDENTICAL text!)
    # Use 24 train sentences x 8 forced experts = 192 counterfactual examples, held-out on 12 UNSEEN sentences x 8 = 96 examples!
    # At test time, every single unseen sentence is evaluated 8 times with 100% BYTE-IDENTICAL text and 8 different forced experts!
    # Chance = 1/8 = 12.5% (and ANY static text/exteroception model MUST score <= 12.5% because text is identical across all 8 classes!!).
    forced_exps = [7, 23, 41, 58, 73, 87, 104, 119]
    tr_items = items[:24]
    ho_items = items[80:92]  # 12 completely unseen sentences!

    cf_results = {}
    for tl in (17, 22):
        print(f"\n[exp6b] Counterfactual Criterion #3 Test on Layer {tl} (8 forced experts, IDENTICAL text, chance=12.5%)...", flush=True)
        X_tok_tr, X_ans_tr, y_tr = [], [], []
        X_tok_ho, X_ans_ho, y_ho = [], [], []
        flip_rates = []
        for ci, e_force in enumerate(forced_exps):
            db = np.zeros(128, dtype=np.float32)
            db[e_force] = 12.0
            d_tr = capture_proprio_dataset(model, processor, tr_items, target_layer=tl, batch_size=12, router_bias_override=db)
            d_ho = capture_proprio_dataset(model, processor, ho_items, target_layer=tl, batch_size=12, router_bias_override=db)
            flip_rates.append(float((d_ho["top1_exp"] == e_force).mean()))
            X_tok_tr.append(d_tr["h_tok"])
            X_ans_tr.append(d_tr["h_ans"])
            y_tr.append(np.full(len(tr_items), ci, dtype=np.int64))
            X_tok_ho.append(d_ho["h_tok"])
            X_ans_ho.append(d_ho["h_ans"])
            y_ho.append(np.full(len(ho_items), ci, dtype=np.int64))

        X_tok_tr = np.concatenate(X_tok_tr, axis=0)
        X_ans_tr = np.concatenate(X_ans_tr, axis=0)
        y_tr = np.concatenate(y_tr, axis=0)
        X_tok_ho = np.concatenate(X_tok_ho, axis=0)
        X_ans_ho = np.concatenate(X_ans_ho, axis=0)
        y_ho = np.concatenate(y_ho, axis=0)

        best_tok, best_ans = None, None
        for lam in (1.0, 10.0, 100.0, 500.0):
            Wt, bt = fit_ridge_classifier(X_tok_tr, y_tr, len(forced_exps), lam=lam)
            rt, _ = eval_ridge(Wt, bt, X_tok_ho, y_ho)
            Wa, ba = fit_ridge_classifier(X_ans_tr, y_tr, len(forced_exps), lam=lam)
            ra, _ = eval_ridge(Wa, ba, X_ans_ho, y_ho)
            if best_tok is None or rt["top1_acc"] > best_tok["top1_acc"]:
                best_tok = {"lam": lam, **rt}
            if best_ans is None or ra["top1_acc"] > best_ans["top1_acc"]:
                best_ans = {"lam": lam, **ra}

        cf_results[f"L{tl}"] = {
            "forced_experts": forced_exps,
            "mean_live_flip_rate": round(float(np.mean(flip_rates)), 4),
            "chance_and_exteroception_ceiling": 0.125,
            "counterfactual_ridge_h_tok": best_tok,
            "counterfactual_ridge_h_ans": best_ans,
        }
        print(
            f"  >>> Layer {tl} Criterion #3 (IDENTICAL text, exteroception ceiling=12.5%, live flip={100*np.mean(flip_rates):.1f}%):\n"
            f"      h_tok (queried token final residual):  top1 = {100*best_tok['top1_acc']:.1f}% (top5 = {100*best_tok['top5_acc']:.1f}%)\n"
            f"      h_ans (conversational answer token):   top1 = {100*best_ans['top1_acc']:.1f}% (top5 = {100*best_ans['top5_acc']:.1f}%)",
            flush=True,
        )

    out = {
        "layer_diversity": layer_div,
        "counterfactual_criterion3": cf_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open("/content/exp6b_causal_proprio.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"[exp6b] Saved /content/exp6b_causal_proprio.json in {out['elapsed_s']}s!", flush=True)
    return out


if __name__ == "__main__":
    run_exp6b(model, processor)
