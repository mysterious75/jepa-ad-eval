"""Analyse the synthetic degradation sweep (V8 Stage 2c/2d).

Discovery/validation split by config hash parity. Rules are induced on the
discovery half only and written to docs/V8_RULE_PREREG.md before the
validation half is scored.

Usage: python scripts/synth_analysis.py [--write-rule]
Output: data/external/synth_analysis.json (+ docs/V8_RULE_PREREG.md)
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.tree import DecisionTreeRegressor, export_text

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "external" / "synth_results.json"
DST = ROOT / "data" / "external" / "synth_analysis.json"
RULE = ROOT / "docs" / "V8_RULE_PREREG.md"
METHODS = ("x", "res", "zs", "pca", "rnd", "self")
CHEAP = ("x", "pca", "rnd", "self")


def half(cfg):
    return int(hashlib.md5(json.dumps(cfg, sort_keys=True).encode()).hexdigest(), 16) % 2


def feats(cfg):
    return [cfg.get("K", 3), cfg.get("r2", 0.5), float(cfg.get("mapping", "lin") == "nl"),
            cfg.get("offset", 0.5), float(cfg.get("coverage", "seen") == "unseen"),
            cfg.get("ctx_noise", 0.0), float(cfg.get("dtype") == "drift"),
            float(cfg.get("dtype") == "dynamics"), float(cfg.get("dtype") == "variance"),
            float(cfg.get("dtype") == "regime_dep"), float(cfg.get("dtype") == "none")]


FNAMES = ["K", "r2", "nl", "offset", "unseen", "ctx_noise", "drift", "dynamics",
          "variance", "regime_dep", "none"]


def margins(r):
    a = {m: v for m, v in r["auroc"].items() if v is not None}
    cheap = [m for m in CHEAP if m in a]
    best = max(cheap, key=a.get) if cheap else None
    out = {"best_cheap": best}
    for m in METHODS:
        if m in a:
            rivals = [a[c] for c in CHEAP if c != m] if m in CHEAP else [a[c] for c in cheap]
            out[m] = a[m] - (max(rivals) if rivals else 0.5)
    return out


def main():
    runs = json.load(open(SRC))
    for r in runs:
        r.update(margins(r))
    disc = [r for r in runs if half(r["cfg"]) == 0]
    val = [r for r in runs if half(r["cfg"]) == 1]
    print(f"{len(runs)} runs ({len(disc)} discovery, {len(val)} validation)")

    summary = {}
    groups = defaultdict(lambda: Counter())
    for r in runs:
        c = r["cfg"]
        for key in ("dtype", "K", "r2", "coverage"):
            groups[key][f"{c.get(key, '?')}|{r['winner']}"] += 1
    summary["win_counts_by_factor"] = {k: dict(v) for k, v in groups.items()}

    trees, rules = {}, {}
    for target in ("res", "self", "rnd"):
        Xd = np.array([feats(r["cfg"]) for r in disc if target in r])
        yd = np.array([r[target] for r in disc if target in r])
        if len(yd) < 10:
            continue
        t = DecisionTreeRegressor(max_depth=3, min_samples_leaf=8, random_state=0).fit(Xd, yd)
        trees[target] = export_text(t, feature_names=FNAMES)
        rules[target] = t
        print(f"\n--- margin_{target} tree (discovery) ---\n{trees[target]}")

    def pred_winner(cfg):
        ms = {}
        for m in ("res", "self", "rnd"):
            if m in rules:
                ms[m] = float(rules[m].predict([feats(cfg)])[0])
        ms["x"] = 0.0
        ms["pca"] = 0.0
        ms["zs"] = 0.0
        return max(ms, key=ms.get), ms

    hits = 0
    preds = []
    for r in val:
        w, ms = pred_winner(r["cfg"])
        preds.append({"cfg": r["cfg"], "predicted": w, "actual": r["winner"], "margins": ms})
        hits += w == r["winner"]
    hit_rate = hits / max(1, len(val))
    print(f"\nvalidation winner-prediction hit rate: {hit_rate:.3f} ({hits}/{len(val)})")

    q = {}
    by = defaultdict(list)
    for r in runs:
        c = r["cfg"]
        by[(c.get("dtype"), c.get("K"), c.get("r2"), c.get("coverage"))].append(r)
    q["q1_any_rnd_or_learned_beats_cheap"] = {
        str(k): float(np.mean([r.get("rnd", -1) > 0 for r in v])) for k, v in by.items()}
    q["q2_self_break"] = {
        str(k): float(np.mean([r.get("self", 0) for r in v])) for k, v in by.items()}
    q["q3_context_break"] = {
        str(k): float(np.mean([r.get("res", 0) for r in v])) for k, v in by.items()}
    summary["questions"] = q
    summary["trees"] = trees
    summary["validation_hit_rate"] = hit_rate
    summary["n_runs"] = len(runs)
    summary["n_configs"] = len({str(r["cfg"]) for r in runs})
    summary["mde_note"] = "synth margins use 5 folds x 20 units; intervals not bootstrapped (cut)"
    json.dump(summary, open(DST, "w"), indent=1, default=float)
    print("saved", DST)

    if "--write-rule" in __import__("sys").argv and trees:
        lines = ["# V8 rule pre-registration (from the synthetic DISCOVERY half only)",
                 "",
                 "Induced before scoring the validation half; the validation hit rate is",
                 "reported in docs/V8_REPORT.md.", ""]
        for target, txt in trees.items():
            lines += [f"## margin_{target} rule", "```", txt.strip(), "```", ""]
        lines += ["Prediction rule: winner = argmax(predicted margin over {res, self, rnd}) with",
                  "raw/PCA/zs fixed at 0 (they are the reference set).", ""]
        RULE.write_text("\n".join(lines), encoding="utf-8")
        print("wrote", RULE)


if __name__ == "__main__":
    main()
