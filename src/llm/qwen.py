"""Run from the repository root with the official Q4_K_M GGUF."""
import json
import sys
import time
from pathlib import Path
import numpy as np
from llama_cpp import Llama

PROMPT = """<|im_start|>system
Classify Singapore courier chat. Choose the single best code for what actually happened.
A = PICKED_UP: collected from sender, PO or PU done.
B = DROPPED_OFF: delivered, DO or DP done, left at door.
C = NOT_PICKED_UP_NO_SHOW: tried pickup but sender absent, shop closed or parcel not ready.
D = MISSING_NOT_FOUND: parcel lost, missing or cannot be found.
E = RETURNED_CANCELLED: returned to sender or hub, RTS, job cancelled.
N = none: requests, plans, questions, conditionals, failed delivery, chit-chat and actions not yet done.
Only report actual events. Output one letter.
<|im_end|>
<|im_start|>user
PO liao @ AMK hub<|im_end|>
<|im_start|>assistant
A<|im_end|>
<|im_start|>user
will DO later<|im_end|>
<|im_start|>assistant
N<|im_end|>
<|im_start|>user
已送到 blk 45<|im_end|>
<|im_start|>assistant
B<|im_end|>
<|im_start|>user
shop close, no show<|im_end|>
<|im_start|>assistant
C<|im_end|>
<|im_start|>user
1 parcel tak jumpa in van<|im_end|>
<|im_start|>assistant
D<|im_end|>
<|im_start|>user
RTS liao<|im_end|>
<|im_start|>assistant
E<|im_end|>
<|im_start|>user
pls PO at 3pm<|im_end|>
<|im_start|>assistant
N<|im_end|>
<|im_start|>user
"""
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
FILES = ["dev", "test_programmatic", "test_llm_natural", "test_llm_hard"]


def main():
    model = Llama(model_path=sys.argv[1], n_ctx=1024, n_threads=2,
                  n_threads_batch=2, verbose=False)
    def encode(s, special=False):
        return model.tokenize(s.encode(), add_bos=False, special=special)
    codes = [encode(c) for c in "ABCDEN"]
    assert all(len(c) == 1 for c in codes)
    indices = np.array(codes).ravel()
    prefix, suffix = encode(PROMPT, True), encode(SUFFIX, True)
    model.eval(prefix)
    with open(sys.argv[2], "x") as out:
        for name in FILES:
            for i, line in enumerate(Path(f"data/{name}.jsonl").read_text().splitlines()):
                row = json.loads(line)
                start = time.perf_counter()
                # Rewind to exactly the shared system and examples before every message.
                model.n_tokens = len(prefix)
                model.eval(encode(row["text"]) + suffix)
                scores = np.ctypeslib.as_array(model._ctx.get_logits(), shape=(model.n_vocab(),))
                logits = scores[indices].astype(float)
                if not np.isfinite(logits).all() or np.ptp(logits) == 0:
                    raise ValueError("No usable logits")
                ms = (time.perf_counter() - start)*1000
                record = [row["id"], [round(v, 5) for v in logits], round(ms, 3)]
                print(json.dumps(record, separators=(",", ":")), file=out)
                if i % 100 == 0:
                    out.flush()
                    print(name, i, round(ms, 2), logits.round(1), flush=True)


if __name__ == "__main__":
    main()
