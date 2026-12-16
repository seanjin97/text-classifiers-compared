"""ADR 0008 seq2seq student: google/mt5-small with a pruned vocabulary, greedy decoding.

Target string: events in order as `LABEL @ <verbatim location quote>` (or `LABEL @ -` for a null location),
joined by ` ; `; `NONE` for no events.  Predictions are parsed back and quotes resolved to offsets with the
teacher resolver (`src.llm.resolve.resolve_events`, left-to-right cursor).  Unparseable output / unknown label
-> valid=false.  Confidence = mean token log-probability of the generated sequence (incl. EOS).

Vocabulary pruning (speed): keep ids of pieces seen in tokenised train/dev texts+targets, special tokens,
all 256 byte-fallback pieces, every single-character piece in the mT5 vocab; rebuild the shared embedding and
lm_head with only those rows, remap ids (saved as keep_ids.json; unseen pieces map to unk at inference).

    python3 -m src.distill.mt5_student train --train data/train.jsonl --dev data/dev.jsonl --model-dir models/mt5_gold
    python3 -m src.distill.mt5_student predict --test data/test_*.jsonl --model-dir models/mt5_gold --out results/predictions/mt5_gold.jsonl
    python3 -m src.distill.mt5_student bench --train data/train.jsonl [--no-prune]   # seconds per training step
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, ".")
from datagen.records import LABELS  # noqa: E402
from src.classical.common import read_many  # noqa: E402
from src.eval.score import message_stats  # noqa: E402
from src.llm.resolve import resolve_events  # noqa: E402

BASE = "google/mt5-small"
MAX_SRC, MAX_TGT, MAX_NEW = 128, 96, 64
PAD, EOS, UNK = 0, 1, 2
SEP = " ; "
TIME_CAP_S = 50 * 60


# ------------------------------------------------------------------ target strings
def target_string(rec: dict) -> str:
    if not rec["events"]:
        return "NONE"
    text = rec["text"]
    parts = []
    for e in rec["events"]:
        loc = e["location"]
        parts.append(f"{e['label']} @ {text[loc[0]:loc[1]] if loc else '-'}")
    return SEP.join(parts)


def parse_target(s: str):
    """-> raw record {"events":[{"label","location_text"}]} or None if unparseable."""
    s = s.strip()
    if s == "NONE":
        return {"events": []}
    events = []
    for part in s.split(SEP):
        label, sep, quote = part.strip().partition(" @ ")
        if not sep:
            label, sep, quote = part.strip().partition(" @")
        label, quote = label.strip(), quote.strip()
        if not sep or label not in LABELS or not quote:
            return None
        events.append({"label": label, "location_text": None if quote == "-" else quote})
    return {"events": events}


def decode_events(text: str, out: str):
    """Model output string -> (events, valid)."""
    raw = parse_target(out)
    rec = resolve_events(text, raw)
    return rec["events"], rec["valid"]


# ------------------------------------------------------------------ vocabulary pruning
def single_char_ids(tok) -> set[int]:
    keep = set()
    for piece, i in tok.get_vocab().items():
        core = piece.lstrip("▁")
        if len(core) == 1 or piece == "▁" or re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", piece) or piece.startswith("<extra_id_"):
            keep.add(i)
    return keep


def build_keep_ids(tok, texts, targets) -> list[int]:
    keep = {PAD, EOS, UNK} | set(tok.all_special_ids) | single_char_ids(tok)
    for ids in tok(list(texts) + list(targets), add_special_tokens=True)["input_ids"]:
        keep.update(ids)
    return sorted(keep)


class IdMap:
    def __init__(self, keep_ids: list[int], full_size: int):
        self.keep = list(keep_ids)
        self.old2new = np.full(full_size, UNK, dtype=np.int64)
        for new, old in enumerate(self.keep):
            self.old2new[old] = new
        self.new2old = np.array(self.keep, dtype=np.int64)

    def enc(self, ids):
        return self.old2new[np.asarray(ids)].tolist()

    def dec(self, ids):
        return self.new2old[np.asarray(ids)].tolist()


def prune_model(model, keep_ids):
    keep = torch.tensor(keep_ids)
    d = model.config.d_model
    emb = nn.Embedding(len(keep_ids), d)
    emb.weight.data = model.get_input_embeddings().weight.data[keep].clone()
    head = nn.Linear(d, len(keep_ids), bias=False)
    head.weight.data = model.lm_head.weight.data[keep].clone()
    model.config.tie_word_embeddings = False
    model.set_input_embeddings(emb)
    model.lm_head = head
    model.config.vocab_size = len(keep_ids)
    return model


def load_base(tok_name=BASE):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tok_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE)
    return tok, model


# ------------------------------------------------------------------ batching / decoding
def pad(seqs, value):
    L = max(len(s) for s in seqs)
    return torch.tensor([s + [value] * (L - len(s)) for s in seqs])


def make_batches(examples, bs, rng, chunk_mult=50):
    """Length-bucketed batches: shuffle, sort inside chunks of bs*chunk_mult, cut, shuffle batches."""
    idx = list(range(len(examples)))
    rng.shuffle(idx)
    batches = []
    for c in range(0, len(idx), bs * chunk_mult):
        chunk = sorted(idx[c:c + bs * chunk_mult], key=lambda i: len(examples[i][0]) + len(examples[i][1]))
        batches += [chunk[b:b + bs] for b in range(0, len(chunk), bs)]
    rng.shuffle(batches)
    return batches


def collate(examples, ids):
    src = pad([examples[i][0] for i in ids], PAD)
    labels = pad([examples[i][1] for i in ids], -100)
    return src, (src != PAD).long(), labels


@torch.inference_mode()
def generate(model, idmap, tok, texts, batch_size=32):
    """Greedy decode. Returns list of (output_string, mean_logprob) in input order."""
    enc = [idmap.enc(x[:MAX_SRC]) for x in tok(list(texts), add_special_tokens=True)["input_ids"]]
    order = sorted(range(len(texts)), key=lambda i: len(enc[i]))
    res = [None] * len(texts)
    for b in range(0, len(order), batch_size):
        ids = order[b:b + batch_size]
        src = pad([enc[i] for i in ids], PAD)
        out = model.generate(input_ids=src, attention_mask=(src != PAD).long(), max_new_tokens=MAX_NEW,
                             do_sample=False, num_beams=1, output_scores=True, return_dict_in_generate=True)
        seqs = out.sequences[:, 1:]  # drop decoder start
        lp = torch.stack([torch.log_softmax(s.float(), -1) for s in out.scores], 1)  # B,T,V
        tok_lp = lp.gather(-1, seqs[:, :lp.shape[1]].unsqueeze(-1)).squeeze(-1)
        for k, i in enumerate(ids):
            row = seqs[k].tolist()
            n = row.index(EOS) + 1 if EOS in row else len(row)
            body = [t for t in row[:n] if t not in (PAD, EOS)]
            s = tok.decode(idmap.dec(body), skip_special_tokens=True) if body else ""
            res[i] = (s, float(tok_lp[k, :n].mean()) if n else -99.0)
    return res


def predict_records(model, idmap, tok, recs, batch_size=32):
    outs = generate(model, idmap, tok, [r["text"] for r in recs], batch_size)
    preds = []
    for r, (s, conf) in zip(recs, outs):
        events, valid = decode_events(r["text"], s)
        preds.append({"id": r["id"], "events": events, "valid": valid, "confidence": conf})
    return preds


def exact_match(model, idmap, tok, recs, batch_size=64):
    preds = predict_records(model, idmap, tok, recs, batch_size)
    return float(np.mean([message_stats(r, p)["exact"] for r, p in zip(recs, preds)])), \
        float(np.mean([not p["valid"] for p in preds]))


# ------------------------------------------------------------------ train
def log_to(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:  # reopen each time: robust to the file being replaced
            f.write(line + "\n")
    return log


def prepare(tok, recs, idmap):
    srcs = [idmap.enc(x[:MAX_SRC]) for x in tok([r["text"] for r in recs])["input_ids"]]
    tgts = [idmap.enc(x[:MAX_TGT]) for x in tok([target_string(r) for r in recs])["input_ids"]]
    return list(zip(srcs, tgts))


def train(train_paths, dev_paths, model_dir, epochs=4, bs=16, lr=5e-4, seed=0, time_cap=TIME_CAP_S,
          prune=True, max_steps=None, log_dir="results/distill/logs"):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    system = os.path.basename(os.path.normpath(model_dir))
    log = log_to(os.path.join(log_dir, f"{system}.log"))
    t_start = time.perf_counter()
    tr, dv = read_many(train_paths), read_many(dev_paths)
    tok, model = load_base()
    full = len(tok)
    full_size = model.config.vocab_size
    keep = build_keep_ids(tok, [r["text"] for r in tr + dv], [target_string(r) for r in tr + dv]) if prune \
        else list(range(full_size))
    idmap = IdMap(keep, max(full_size, full))
    if prune:
        model = prune_model(model, keep)
    log(f"train={len(tr)} dev={len(dv)} vocab {full_size} -> {len(keep)}; params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    data = prepare(tok, tr, idmap)
    steps_per_epoch = math.ceil(len(data) / bs)
    total = steps_per_epoch * epochs if max_steps is None else max_steps
    warm = max(1, int(0.05 * total))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=True)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    best, best_ep, step, stopped = -1.0, -1, 0, False
    step_times = []
    os.makedirs(model_dir, exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        run_loss, nb = 0.0, 0
        for ids in make_batches(data, bs, rng):
            t0 = time.perf_counter()
            src, att, lab = collate(data, ids)
            loss = model(input_ids=src, attention_mask=att, labels=lab).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step_times.append(time.perf_counter() - t0)
            run_loss += float(loss); nb += 1; step += 1
            if step % 50 == 0:
                log(f"ep {ep} step {step}/{total} loss {run_loss/nb:.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"s/step {np.mean(step_times[-50:]):.3f} elapsed {time.perf_counter()-t_start:.0f}s")
            if time.perf_counter() - t_start > time_cap:
                stopped = True; log("time cap reached"); break
            if max_steps is not None and step >= max_steps:
                stopped = True; break
        model.eval()
        em, inv = exact_match(model, idmap, tok, dv)
        log(f"epoch {ep} done: train loss {run_loss/max(nb,1):.4f} dev exact {em:.4f} dev invalid {inv:.4f} "
            f"elapsed {time.perf_counter()-t_start:.0f}s")
        if em > best:
            best, best_ep = em, ep
            model.save_pretrained(model_dir)
            tok.save_pretrained(model_dir)
            with open(os.path.join(model_dir, "keep_ids.json"), "w") as f:
                json.dump({"keep_ids": keep, "full_size": int(idmap.old2new.shape[0])}, f)
            log(f"saved best (epoch {ep}) -> {model_dir}")
        if stopped:
            break
    secs = time.perf_counter() - t_start
    info = {"training_seconds": secs, "epochs_run": ep, "best_epoch": best_ep, "best_dev_exact": best,
            "steps": step, "mean_s_per_step": float(np.mean(step_times)), "vocab_kept": len(keep),
            "n_train": len(tr), "n_dev": len(dv), "time_cap_hit": stopped and max_steps is None}
    with open(os.path.join(model_dir, "train_log.json"), "w") as f:
        json.dump(info, f, indent=2)
    log(f"done in {secs:.0f}s: {json.dumps(info)}")
    return info


def bench(train_paths, prune=True, steps=12, bs=16):
    torch.set_num_threads(4)
    rng = random.Random(0)
    tr = read_many(train_paths)[:2000]
    tok, model = load_base()
    full_size = model.config.vocab_size
    keep = build_keep_ids(tok, [r["text"] for r in tr], [target_string(r) for r in tr]) if prune else list(range(full_size))
    idmap = IdMap(keep, max(full_size, len(tok)))
    if prune:
        model = prune_model(model, keep)
    data = prepare(tok, tr, idmap)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    model.train()
    ts = []
    for ids in make_batches(data, bs, rng)[:steps]:
        t0 = time.perf_counter()
        src, att, lab = collate(data, ids)
        model(input_ids=src, attention_mask=att, labels=lab).loss.backward()
        opt.step(); opt.zero_grad()
        ts.append(time.perf_counter() - t0)
    print(f"prune={prune} vocab={len(keep)}: s/step mean (excluding first 2) = {np.mean(ts[2:]):.3f}  all={['%.2f' % t for t in ts]}")


# ------------------------------------------------------------------ predictor
class Predictor:
    def __init__(self, model_dir="models/mt5_gold", batch_size=32):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        torch.set_num_threads(4)
        self.model_dir, self.batch_size = model_dir, batch_size
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_dir).eval()
        with open(os.path.join(model_dir, "keep_ids.json")) as f:
            k = json.load(f)
        self.idmap = IdMap(k["keep_ids"], k["full_size"])

    def model_paths(self):
        return [self.model_dir]

    def predict_full(self, texts, batch_size=None):
        recs = [{"id": str(i), "text": t} for i, t in enumerate(texts)]
        return predict_records(self.model, self.idmap, self.tok, recs, batch_size or self.batch_size)

    def predict_batch(self, texts):
        return [p["events"] for p in self.predict_full(texts)]

    def predict(self, text):
        return self.predict_full([text], 1)[0]["events"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--train", nargs="+", required=True)
    t.add_argument("--dev", nargs="+", required=True)
    t.add_argument("--model-dir", required=True)
    t.add_argument("--epochs", type=int, default=4)
    t.add_argument("--max-steps", type=int, default=None)
    t.add_argument("--time-cap-min", type=float, default=50)
    p = sub.add_parser("predict")
    p.add_argument("--test", nargs="+", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch-size", type=int, default=32)
    b = sub.add_parser("bench")
    b.add_argument("--train", nargs="+", required=True)
    b.add_argument("--no-prune", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "train":
        train(a.train, a.dev, a.model_dir, epochs=a.epochs, max_steps=a.max_steps, time_cap=a.time_cap_min * 60)
    elif a.cmd == "bench":
        bench(a.train, prune=not a.no_prune)
    else:
        rows = read_many(a.test)
        pr = Predictor(a.model_dir, a.batch_size)
        preds = predict_records(pr.model, pr.idmap, pr.tok, rows, a.batch_size)
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            for q in preds:
                f.write(json.dumps(q, ensure_ascii=False) + "\n")
        print(f"mt5: wrote {len(preds)} predictions ({sum(not q['valid'] for q in preds)} invalid) -> {a.out}")


if __name__ == "__main__":
    main()
