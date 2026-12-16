"""Score complete contrast groups and resample groups together."""
import json
import sys
from collections import defaultdict

import numpy as np

from src.eval.records import read
from src.eval.pairs import outcome


def contrast(rows, a, b):
    groups = defaultdict(list)
    for row in rows:
        group = row["meta"]["template_id"]
        groups[group].append([outcome(row, system.get(row["id"], {})) == "exact"
                              for system in (a, b)])
    totals = np.array([[len(values), *np.sum(values, axis=0)] for values in groups.values()])
    draws = np.random.default_rng(0).integers(len(groups), size=(1000, len(groups)))
    n, x, y = totals[draws].sum(axis=1).T
    return dict(groups=len(groups), complete_a=int(sum(t == x for t, x, _ in totals)),
                complete_b=int(sum(t == y for t, _, y in totals)),
                delta_pp_b_minus_a_ci95=np.percentile(100*(y-x)/n, [2.5, 97.5]).tolist())


if __name__ == "__main__":
    gold, first, second = sys.argv[1:]
    print(json.dumps(contrast(read(gold), *({r["id"]: r for r in read(p)}
                                            for p in (first, second)))))
