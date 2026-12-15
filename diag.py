"""Find which batched operations are bit-identical to the single-request oracle.

The stress test showed the padded batched decode flips near-tied tokens in fp16.
This script answers, on the real T4 and model:

  A. Is the hand-written layer walk (everything per row) identical to model()?
  B. For each sub-operation (RMSNorm, MLP GEMMs, LM head), which batching mode
     ("batch" = plain F.linear on N rows, "bmm" = batched GEMM of N M=1 products)
     still gives bit-identical logits AND KV state?
  C. How fast is each safe configuration compared with N single decodes?
  D. Are prefill chunks of 256 / 512 bit-identical to the oracle's 128?
  E. Is the CUDA-graph decode bit-identical, and how fast is it?
  F. Is the CUDA-graph prefill bit-identical for every kind of chunk (full,
     1-token, odd-sized last chunk), and how fast is one chunk?

Usage (Colab T4, inside two-clocks/):   python diag.py
CPU logic check:                        python diag.py --tiny
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

from driver import load_real, load_tiny
from submission import CHUNK, _Req, _graph_slots, _prefill_slots, make_engine


def clone_cache(c: DynamicCache, n_layers: int) -> DynamicCache:
    out = DynamicCache()
    for li in range(n_layers):
        out.update(c.layers[li].keys.clone(), c.layers[li].values.clone(), li)
    return out


def snapshot(reqs, n_layers):
    return [(clone_cache(r.cache, n_layers), r.next_in, r.produced) for r in reqs]


def restore(reqs, snap, n_layers):
    for r, (c, nxt, prod) in zip(reqs, snap):
        r.cache, r.next_in, r.produced, r.done = clone_cache(c, n_layers), nxt, prod, False


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def single_logits(eng, reqs):
    out = []
    for r in reqs:
        ids = torch.tensor([[r.next_in]], device=eng.device)
        pos = torch.tensor([[r.prefilled + r.produced - 1]], device=eng.device)
        o = eng.model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1,
                      **{eng._cache_kw: r.cache})
        out.append(o.logits[:, -1, :])
    return torch.cat(out, 0)


def last_kv(reqs, n_layers):
    return [torch.cat([r.cache.layers[li].keys[..., -1:, :] for li in range(n_layers)]
                      + [r.cache.layers[li].values[..., -1:, :] for li in range(n_layers)]) for r in reqs]


def compare(eng, reqs, snap, fn):
    n_layers = eng.n_layers
    restore(reqs, snap, n_layers)
    ref = single_logits(eng, reqs)
    ref_kv = last_kv(reqs, n_layers)
    restore(reqs, snap, n_layers)
    got = fn(reqs)
    got_kv = last_kv(reqs, n_layers)
    same_logits = torch.equal(ref, got)
    same_kv = all(torch.equal(a, b) for a, b in zip(ref_kv, got_kv))
    max_diff = (ref.float() - got.float()).abs().max().item()
    argmax_same = torch.equal(ref.argmax(-1), got.argmax(-1))
    return dict(bit_identical=same_logits and same_kv, logits_equal=same_logits, kv_equal=same_kv,
                max_logit_diff=max_diff, argmax_same=argmax_same)


def timeit(eng, reqs, snap, fn, reps=5):
    restore(reqs, snap, eng.n_layers)
    fn(reqs)
    sync(eng.device)
    ts = []
    for _ in range(reps):
        restore(reqs, snap, eng.n_layers)
        sync(eng.device)
        t = time.perf_counter()
        fn(reqs)
        sync(eng.device)
        ts.append((time.perf_counter() - t) * 1000)
    return sorted(ts)[len(ts) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--coverage", action="store_true",
                    help="check all decoder counts and prefill tails, fail on fallback or mismatch")
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--out", type=Path, default=Path("results/diag.json"))
    args = ap.parse_args()

    ctx = load_tiny() if args.tiny else load_real()
    vocab = int(ctx.target.config.vocab_size)
    vocab = vocab - 1000 if vocab > 2000 else vocab
    g = torch.Generator().manual_seed(0)
    prompts = []
    if args.inputs.exists() and not args.tiny:
        data = json.loads(args.inputs.read_text())
        pool = [r["prompt_ids"] for k in ("burst", "pressure") for r in data[k]]
        prompts += [pool[0][:300], pool[5][:77], pool[9][:513]]
    prompts += [[int(t) for t in torch.randint(0, vocab, (n,), generator=g)] for n in (1, 2, 3, 5, 129)]
    prompts = prompts[:8]
    while len(prompts) < 8:
        prompts.append([int(t) for t in torch.randint(0, vocab, (40,), generator=g)])

    eng = make_engine(ctx, "baseline")
    report = {}
    with torch.inference_mode():
        # Bring 8 requests into decode state through the exact reference path.
        eng.step([dict(request_id=f"d{i}", arrival_ms=0, prompt_ids=p, output_tokens=64)
                  for i, p in enumerate(prompts)], lambda *a: None)
        while not all(r.produced >= 6 for r in eng.active):
            eng.step([], lambda *a: None)
        reqs = list(eng.active)
        snap8 = snapshot(reqs, eng.n_layers)

        exact = lambda modes: (lambda rs: eng._exact_batched_decode(rs, None, modes))
        padded = lambda rs: (eng._batched_decode(rs, lambda *a: None), None)[1]

        print("\nA/B. bit-identity vs the single-request oracle (N = 2, 4, 8)")
        configs = {"all-row": dict(norm="row", mlp="row", head="row")}
        for norm, mlp, head in itertools.product(("row", "batch"), ("row", "batch", "bmm"), ("row", "batch", "bmm")):
            configs[f"norm={norm} mlp={mlp} head={head}"] = dict(norm=norm, mlp=mlp, head=head)
        results = {}
        for name, modes in configs.items():
            ok = True
            rows = {}
            for n in (2, 4, 8):
                rs, sn = reqs[:n], snap8[:n]
                res = compare(eng, rs, sn, exact(modes))
                rows[n] = res
                ok &= res["bit_identical"]
            results[name] = dict(ok=ok, per_n=rows)
            print(f"  {'OK ' if ok else 'BAD'} {name:34s} max logit diff @8 = {rows[8]['max_logit_diff']:.3g}")
        # The old padded decode, for reference (needs logits: compare argmax via commits).
        restore(reqs, snap8, eng.n_layers)
        ref = single_logits(eng, reqs).argmax(-1).tolist()
        restore(reqs, snap8, eng.n_layers)
        toks = []
        eng._batched_decode(reqs, lambda rid, t: toks.append(t))
        print(f"  padded decode argmax equal on this state: {toks == ref}")
        report["bit_identity"] = results

        print("\nE. CUDA-graph decode (per-request exact kernels, replayed from graphs)")
        graph = lambda rs: eng._graph_decode(rs, None)
        g_ok = True
        g_rows = {}
        for n in (range(1, 9) if args.coverage else (1, 2, 4, 8)):
            res = compare(eng, reqs[:n], snap8[:n], graph)
            g_rows[n] = res
            g_ok &= res["bit_identical"]
            print(f"  N={n}: {'OK ' if res['bit_identical'] else 'BAD'} max logit diff = {res['max_logit_diff']:.3g}")
        # Run it several steps in a row too: KV grows, graphs are replayed again.
        restore(reqs, snap8, eng.n_layers)
        multi_ok = True
        for _ in range(5):
            snap_step = snapshot(reqs, eng.n_layers)
            res = compare(eng, reqs, snap_step, graph)
            multi_ok &= res["bit_identical"]
            restore(reqs, snap_step, eng.n_layers)
            eng._graph_decode(reqs, lambda *a: None)   # advance every request by one real token
        print(f"  5 consecutive steps: {'OK' if multi_ok else 'BAD'}")
        report["graph"] = dict(ok=g_ok and multi_ok, per_n=g_rows, multi_step_ok=multi_ok)

        print("\nC. time per decode step for 8 requests (median ms)")
        t_single = timeit(eng, reqs, snap8, lambda rs: single_logits(eng, rs))
        t_padded = timeit(eng, reqs, snap8, padded)
        print(f"  8 x single forward: {t_single:7.1f} ms")
        print(f"  padded batch      : {t_padded:7.1f} ms  (not exact)")
        timing = dict(single_x8=t_single, padded=t_padded)
        safe = [k for k, v in results.items() if v["ok"]]
        for name in safe:
            t = timeit(eng, reqs, snap8, exact(configs[name]))
            timing[name] = t
            print(f"  {name:34s}: {t:7.1f} ms  ({t_single / t:.2f}x vs single)")
        t_graph = timeit(eng, reqs, snap8, graph)
        timing["graph"] = t_graph
        print(f"  {'CUDA-graph decode':34s}: {t_graph:7.1f} ms  ({t_single / t_graph:.2f}x vs single)")
        for n in (1, 4):
            t1 = timeit(eng, reqs[:n], snap8[:n], lambda rs: single_logits(eng, rs))
            t2 = timeit(eng, reqs[:n], snap8[:n], graph)
            timing[f"single_x{n}"], timing[f"graph_x{n}"] = t1, t2
            print(f"  N={n}: single {t1:6.1f} ms, graph {t2:6.1f} ms ({t1 / t2:.2f}x)")
        report["timing_ms"] = timing

        print("\nD. prefill chunk size vs the oracle's 128")
        chunks = {}
        for p in [pp for pp in prompts if len(pp) > 128][:3]:
            outs = {}
            for chunk in (128, 256, 512):
                c = DynamicCache()
                logits = None
                for s in range(0, len(p), chunk):
                    ids = torch.tensor([p[s:s + chunk]], device=eng.device)
                    pos = torch.arange(s, min(s + chunk, len(p)), device=eng.device).unsqueeze(0)
                    logits = eng.model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1,
                                       **{eng._cache_kw: c}).logits[:, -1, :]
                outs[chunk] = (logits, c)
            for chunk in (256, 512):
                same = torch.equal(outs[chunk][0], outs[128][0]) and all(
                    torch.equal(outs[chunk][1].layers[li].keys, outs[128][1].layers[li].keys)
                    for li in range(eng.n_layers))
                chunks[f"len{len(p)}_chunk{chunk}"] = same
                print(f"  prompt {len(p):4d}, chunk {chunk}: {'bit-identical' if same else 'DIFFERENT'}")
        report["chunks"] = chunks

        print("\nF. CUDA-graph prefill vs the model's forward (every chunk: logits + KV)")
        t = time.perf_counter()
        slots = _prefill_slots(eng)
        report["prefill_graph_build_s"] = time.perf_counter() - t
        if slots is None:
            raise RuntimeError("prefill capture failed, no graphs to compare")
        report["captured"] = dict(decode=sum(s.use_graphs for s in _graph_slots(eng)),
                                  prefill=sum(s.use_graphs for s in slots.values()))
        g2 = torch.Generator().manual_seed(1)
        f_ok, f_rows = True, {}
        lengths = (1, 2, 3, 5, 77, 127, 128, 129, 300, 513, 640, 767, 768)
        if args.coverage:
            lengths = sorted(set(lengths) | {4} | set(range(CHUNK + 1, 2 * CHUNK + 1)))
        for n in lengths:
            p = [int(x) for x in torch.randint(0, vocab, (n,), generator=g2)]
            a, b = _Req("a", p, 1), _Req("b", p, 1)
            same = True
            for s0 in range(0, n, 128):
                e = min(s0 + 128, n)
                ids = torch.tensor([p[s0:e]], device=eng.device)
                pos = torch.arange(s0, e, device=eng.device).unsqueeze(0)
                ref = eng.model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1,
                                **{eng._cache_kw: a.cache}).logits[:, -1, :]
                eng._graph_prefill(b, s0, e, lambda *x: None)
                got = _prefill_slots(eng)[e - s0].logits[:, -1, :]
                same &= torch.equal(ref, got)
            same &= all(torch.equal(a.cache.layers[li].keys, b.cache.layers[li].keys) and
                        torch.equal(a.cache.layers[li].values, b.cache.layers[li].values)
                        for li in range(eng.n_layers))
            f_rows[n] = same
            f_ok &= same
            print(f"  prompt {n:4d}: {'OK ' if same else 'BAD'}")
        print("  timing of one chunk (median ms):")
        f_time = {}
        for n, start in ((128, 0), (128, 640), (64, 256), (5, 0)):
            p = [int(x) for x in torch.randint(0, vocab, (start + n,), generator=g2)]
            def fill():
                r = _Req("t", p, 1)
                for s0 in range(0, start, 128):
                    eng._prefill_chunk(r, s0, min(s0 + 128, start), None)
                return r
            def model_chunk():
                r = fill(); sync(eng.device); t0 = time.perf_counter()
                eng._prefill_chunk(r, start, start + n, lambda *x: None); sync(eng.device)
                return (time.perf_counter() - t0) * 1000
            def graph_chunk():
                r = fill(); sync(eng.device); t0 = time.perf_counter()
                eng._graph_prefill(r, start, start + n, lambda *x: None); sync(eng.device)
                return (time.perf_counter() - t0) * 1000
            tm = sorted(model_chunk() for _ in range(5))[2]
            tg = sorted(graph_chunk() for _ in range(5))[2]
            f_time[f"n{n}_start{start}"] = dict(model=tm, graph=tg)
            print(f"    {n:3d} tokens after {start:3d}: model {tm:6.1f} ms, graph {tg:6.1f} ms ({tm / tg:.2f}x)")
        report["prefill_graph"] = dict(ok=f_ok, per_length=f_rows, timing_ms=f_time)

    best = min((k for k in safe if k != "all-row"), key=lambda k: timing[k], default=None)
    report["recommendation"] = best
    print(f"\nFastest bit-identical hybrid config: {best}")
    print(f"CUDA-graph decode bit-identical: {report['graph']['ok']}  "
          f"({timing['single_x8'] / timing['graph']:.2f}x faster than single for 8 requests)")
    print(f"CUDA-graph prefill bit-identical: {report['prefill_graph']['ok']}  "
          f"(prefill graphs built in {report['prefill_graph_build_s']:.1f} s)")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(f"wrote {args.out}")
    if args.coverage:
        if not args.tiny and report["captured"] != dict(decode=8, prefill=CHUNK):
            raise SystemExit(f"Incomplete graph capture: {report['captured']}")
        if not report["graph"]["ok"] or not report["prefill_graph"]["ok"]:
            raise SystemExit("Graph logits or KV state differed from the reference")


if __name__ == "__main__":
    main()
