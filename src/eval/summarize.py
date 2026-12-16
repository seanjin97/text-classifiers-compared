"""Collect per-system metrics + speed into results/summary.json and print markdown tables.

python3 -m src.eval.summarize rules tfidf_crf sonnet55_zeroshot
"""
import json, os, sys

systems = sys.argv[1:] or [
    "rules", "tfidf_crf", "tfidf_crf_t05", "distil_tfidf", "distil_tfidf_genlabels",
    "mt5_gold", "distil_mt5", "gpt6_luna_codex", "sonnet55_zeroshot", "nearest",
]
out = {}
for s in systems:
    m = json.load(open(f"results/metrics/{s}.json"))
    sp = f"results/speed/{s}.json"
    speed = json.load(open(sp)) if os.path.exists(sp) else {}
    b = m.get("bootstrap", {})
    sl = m["slices"]
    out[s] = {
        "exact_match": m["exact_match"], "exact_ci": [round(b["ci95"]["exact_match"][k],3) for k in ("lo","hi")],
        "strict_f1": m["event_strict"]["f1"], "strict_ci": [round(b["ci95"]["strict_f1"][k],3) for k in ("lo","hi")],
        "lenient_f1": m["event_lenient"]["f1"], "label_only_f1": m["event_label_only"]["f1"],
        "macro_f1_label_only": m["macro_f1_label_only"], "span_f1": m["location_span"]["f1"],
        "false_event_rate": m["false_event_rate"], "no_show_recall": m["no_show_recall"],
        "invalid_rate": m["invalid_rate"],
        "by_source": {k.split(":", 1)[1]: v["exact_match"] for k, v in sl.items() if k.startswith("source:")},
        "by_phenomenon": {k.split(":", 1)[1]: v["exact_match"] for k, v in sl.items() if k.startswith("phenomenon:")},
        "fer_by_decoy": {k: v["false_event_rate"] for k, v in m["false_event_rate_by_decoy"].items()},
        "per_label_label_only_f1": {k: v["f1"] for k, v in m["per_label_label_only"].items()},
        "speed": speed,
    }
json.dump(out, open("results/summary.json", "w"), indent=2)
f = lambda x: f"{x:.3f}" if isinstance(x, (int, float)) else str(x)
print("| system | exact | strict F1 | lenient F1 | label F1 | span F1 | FER | no-show R | invalid |")
for s, r in out.items():
    print(f"| {s} | {f(r['exact_match'])} {r['exact_ci']} | {f(r['strict_f1'])} | {f(r['lenient_f1'])} | {f(r['label_only_f1'])} | {f(r['span_f1'])} | {f(r['false_event_rate'])} | {f(r['no_show_recall'])} | {f(r['invalid_rate'])} |")
for key in ["by_source", "by_phenomenon", "fer_by_decoy", "per_label_label_only_f1"]:
    print("\n", key)
    ks = list(out[systems[0]][key])
    for k in ks:
        print(f"| {k} | " + " | ".join(f(out[s][key].get(k)) for s in systems) + " |")
