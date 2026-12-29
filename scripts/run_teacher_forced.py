#!/usr/bin/env python3
"""
Teacher-Forced Network-Streamed 4-Pillar MoE Roofline Runner (GitHub Actions CI — V6).
Fixes:
  1. csv.field_size_limit(sys.maxsize) -> fixes _csv.Error on Qwen4's 57+ MB batched trace CSV.
  2. Removed invalid --no-mmap flag rejected by llama.cpp b13801; auto-detects -no-cnv from --help.
  3. -b 128 -ub 128 -> lighter batches so both models flush routed expert IDs rapidly.
  4. Saves gzipped trace CSV backup into out/ so we never lose a trace.
"""
import argparse, csv, gzip, io, json, os, random, re, shutil, struct, sys, time
from collections import defaultdict
import numpy as np

csv.field_size_limit(sys.maxsize)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moe_4pillar_bench import (
    T0, log, run_cmd, GGML_TYPES,
    compute_pillar1, evaluate_4pillars_maxed, parse_mtp_log
)

LLAMA_TAG = "b13801"
LLAMA_URL = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_TAG}/llama-{LLAMA_TAG}-bin-ubuntu-x64.tar.gz"

def parse_gguf_stream(path):
    """Streaming/seek-based GGUF header parser (handles arbitrarily large headers cleanly)."""
    with open(path, "rb") as raw:
        f = io.BufferedReader(raw, buffer_size=1024 * 1024)
        def rd(n):
            b = f.read(n)
            if len(b) != n:
                raise EOFError(f"Short GGUF read: wanted {n}, got {len(b)}")
            return b
        def u32(): return struct.unpack("<I", rd(4))[0]
        def u64(): return struct.unpack("<Q", rd(8))[0]
        def rstr():
            n = u64()
            return rd(n).decode("utf-8", "replace")
        def skip_val(vt):
            if vt in (0, 1, 7): f.seek(1, 1)
            elif vt in (2, 3): f.seek(2, 1)
            elif vt in (4, 5, 6): f.seek(4, 1)
            elif vt in (10, 11, 12): f.seek(8, 1)
            elif vt == 8: f.seek(u64(), 1)
            elif vt == 9:
                at, al = u32(), u64()
                fsz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
                if at in fsz:
                    f.seek(al * fsz[at], 1)
                else:
                    for _ in range(al):
                        skip_val(at)
            else:
                raise ValueError(f"Unknown GGUF value type: {vt}")

        magic = rd(4)
        assert magic == b"GGUF", f"Bad magic: {magic!r}"
        ver, nt, nkv = u32(), u64(), u64()
        meta = {}
        for _ in range(nkv):
            k = rstr()
            vt = u32()
            if vt == 4 or vt == 5:
                meta[k] = u32()
            elif vt == 8:
                n = u64()
                if n <= 256:
                    meta[k] = rd(n).decode("utf-8", "replace")
                else:
                    f.seek(n, 1)
            else:
                skip_val(vt)
        tensors = []
        for _ in range(nt):
            name = rstr()
            nd = u32()
            dims = [u64() for _ in range(nd)]
            tt = u32()
            _off = u64()
            ne = 1
            for d in dims:
                ne *= d
            if tt in GGML_TYPES:
                tn, bs, ts = GGML_TYPES[tt]
                eb = (ne // bs) * ts
            else:
                tn, eb = f"T{tt}", 0
            tensors.append({"name": name, "dims": dims, "type": tn, "bytes": eb})
        return meta, tensors

def setup_llama_cpu_direct():
    log(f"Downloading llama.cpp CPU {LLAMA_TAG} directly: {LLAMA_URL}")
    lroot = "/tmp/llama_bin"
    os.makedirs(lroot, exist_ok=True)
    assert run_cmd(["curl", "-fsSL", "-o", "/tmp/ll.tar.gz", LLAMA_URL], timeout=180)["rc"] == 0
    run_cmd(["tar", "-xzf", "/tmp/ll.tar.gz", "-C", lroot], timeout=120)
    os.remove("/tmp/ll.tar.gz")

    ldir = None
    for root, _, files in os.walk(lroot):
        if "llama-completion" in files:
            ldir = root
            break
    assert ldir, "llama-completion not found"
    log(f"llama.cpp {LLAMA_TAG} ready at {ldir}")

    tracer_c = r'''
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef void* ggml_cgraph_t;
typedef void* ggml_tensor_t;
typedef void* ggml_backend_sched_t;

static int (*p_graph_n_nodes)(ggml_cgraph_t) = NULL;
static ggml_tensor_t (*p_graph_node)(ggml_cgraph_t, int) = NULL;
static const char* (*p_get_name)(ggml_tensor_t) = NULL;
static size_t (*p_nbytes)(ggml_tensor_t) = NULL;
static int64_t (*p_nelements)(ggml_tensor_t) = NULL;
static void (*p_tensor_get)(ggml_tensor_t, void*, size_t, size_t) = NULL;

static int (*orig_compute)(ggml_backend_sched_t, ggml_cgraph_t) = NULL;
static int (*orig_compute_async)(ggml_backend_sched_t, ggml_cgraph_t) = NULL;

static FILE *g_out = NULL;
static int g_step = 0;

static void init_syms() {
    if (orig_compute || orig_compute_async) return;
    orig_compute       = dlsym(RTLD_NEXT, "ggml_backend_sched_graph_compute");
    orig_compute_async = dlsym(RTLD_NEXT, "ggml_backend_sched_graph_compute_async");
    p_graph_n_nodes    = dlsym(RTLD_DEFAULT, "ggml_graph_n_nodes");
    p_graph_node       = dlsym(RTLD_DEFAULT, "ggml_graph_node");
    p_get_name         = dlsym(RTLD_DEFAULT, "ggml_get_name");
    p_nbytes           = dlsym(RTLD_DEFAULT, "ggml_nbytes");
    p_nelements        = dlsym(RTLD_DEFAULT, "ggml_nelements");
    p_tensor_get       = dlsym(RTLD_DEFAULT, "ggml_backend_tensor_get");
    const char *path = getenv("MOE_TRACE_CSV");
    if (path && path[0]) {
        g_out = fopen(path, "w");
        if (g_out) fprintf(g_out, "step,tensor,n_elem,ids\n");
    }
}

static void dump_graph_experts(ggml_cgraph_t graph) {
    if (!g_out || !p_graph_n_nodes || !p_graph_node || !p_get_name || !p_tensor_get) return;
    int n = p_graph_n_nodes(graph);
    for (int i = 0; i < n; i++) {
        ggml_tensor_t t = p_graph_node(graph, i);
        const char *nm = p_get_name(t);
        if (!nm || !nm[0]) continue;
        size_t nb = p_nbytes(t);
        int64_t ne = p_nelements(t);
        if (ne <= 0 || nb != (size_t)ne * 4) continue;
        int match = (strstr(nm, "topk") != NULL || strstr(nm, "moe_ids") != NULL ||
                     strstr(nm, "selected_experts") != NULL || strstr(nm, "ffn_moe_argsort") != NULL ||
                     strstr(nm, "ffn_moe_ids") != NULL || strstr(nm, "gate_ids") != NULL);
        if (match && ne <= 524288) {
            int32_t *buf = (int32_t*)malloc(nb);
            if (buf) {
                p_tensor_get(t, buf, 0, nb);
                fprintf(g_out, "%d,%s,%lld,", g_step, nm, (long long)ne);
                for (int64_t j = 0; j < ne; j++) fprintf(g_out, "%s%d", j ? " " : "", buf[j]);
                fprintf(g_out, "\n");
                free(buf);
            }
        }
    }
    fflush(g_out);
    g_step++;
}

int ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, ggml_cgraph_t graph) {
    init_syms();
    int rc = orig_compute(sched, graph);
    dump_graph_experts(graph);
    return rc;
}

int ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, ggml_cgraph_t graph) {
    init_syms();
    int rc = orig_compute_async(sched, graph);
    dump_graph_experts(graph);
    return rc;
}
'''
    with open("/tmp/moe_trace.c", "w") as f:
        f.write(tracer_c)
    assert run_cmd(["gcc", "-O2", "-shared", "-fPIC", "/tmp/moe_trace.c", "-o", "/tmp/libmoe_trace.so", "-ldl"], timeout=30)["rc"] == 0
    env_ll = os.environ.copy()
    env_ll["LD_LIBRARY_PATH"] = ldir + ":" + env_ll.get("LD_LIBRARY_PATH", "")
    env_ll["LLAMA_BACKEND_DIR"] = ldir
    return LLAMA_TAG, ldir, env_ll

def parse_trace_csv_teacher_forced(csv_path, n_active, valid_layers, n_prefill_tok):
    by_step = defaultdict(dict)
    prio_seen = defaultdict(dict)
    with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            try:
                step = int(row["step"])
            except Exception:
                continue
            nm = row["tensor"]
            m = re.search(r"-(\d+)$", nm) or re.search(r"blk\.(\d+)", nm) or re.search(r"(\d+)$", nm)
            if not m:
                continue
            layer = int(m.group(1))
            if layer not in valid_layers:
                continue
            prio = 2 if any(k in nm for k in ("topk", "moe_ids", "selected_experts")) else 1
            if prio < prio_seen[step].get(layer, 0):
                continue
            vals = [int(x) for x in row["ids"].split()]
            if len(vals) == 0 or len(vals) % n_active != 0:
                continue
            prio_seen[step][layer] = prio
            by_step[step][layer] = vals
    all_steps = []
    for step in sorted(by_step.keys()):
        ld = by_step[step]
        if len(ld) < len(valid_layers) // 2:
            continue
        ntok = min(len(v) for v in ld.values()) // n_active
        if ntok <= 0:
            continue
        for t in range(ntok):
            exps = []
            for l in sorted(ld.keys()):
                ids = ld[l]
                for eid in ids[t * n_active : (t + 1) * n_active]:
                    exps.append((l, eid))
            all_steps.append(exps)
    if len(all_steps) > n_prefill_tok + 10:
        all_steps = all_steps[:-1]
    if len(all_steps) < 2:
        return [], []
    split = max(1, min(n_prefill_tok, len(all_steps) - 1))
    return all_steps[:split], all_steps[split:]

def pick_random_story_cuts(resp_text, n_spots=3, seed=42):
    rng = random.Random(seed)
    n = len(resp_text)
    bands = [(0.15, 0.33), (0.45, 0.65), (0.75, 0.90)]
    if n_spots != 3:
        step = 0.75 / max(1, n_spots)
        bands = [(0.12 + i * step, 0.12 + (i + 0.8) * step) for i in range(n_spots)]
    cuts = []
    for lo, hi in bands:
        raw = int(n * rng.uniform(lo, hi))
        snap = resp_text.find(" ", raw)
        if snap == -1 or snap - raw > 40:
            snap = raw
        cuts.append(snap)
    return cuts

def count_prompt_tokens(ldir, env_ll, main_gguf, prompt_path):
    tok_bin = os.path.join(ldir, "llama-tokenize")
    if os.path.exists(tok_bin):
        r = run_cmd([tok_bin, "-m", main_gguf, "-f", prompt_path, "--ids"], env=env_ll, timeout=120)
        if r["rc"] == 0:
            m = re.search(r"\[([0-9,\s]+)\]", r["stdout"])
            if m:
                ids = [x.strip() for x in m.group(1).split(",") if x.strip()]
                if len(ids) > 10:
                    return len(ids)
            lines = [ln for ln in r["stdout"].splitlines() if re.match(r"^\s*\d+\s*->", ln)]
            if len(lines) > 10:
                return len(lines)
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen4_35b_iq2s", "nemochonk_95b_iq2xxs"])
    ap.add_argument("--mnt", default="/mnt/gguf")
    ap.add_argument("--prompt-file", default="scripts/story_prompt.txt")
    ap.add_argument("--response-file", default="scripts/story_response.txt")
    ap.add_argument("--mtp-tokens", type=int, default=24)
    ap.add_argument("--mtp-spots", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="out")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.prompt_file, "r", encoding="utf-8") as f:
        prompt_text = f.read().strip()
    with open(args.response_file, "r", encoding="utf-8") as f:
        response_text = f.read().strip()
    log(f"Loaded verbatim story: prompt={len(prompt_text)} chars, response={len(response_text)} chars ({len(response_text.split())} words)")

    tag, ldir, env_ll = setup_llama_cpu_direct()
    n_threads = str(os.cpu_count() or 4)

    # Probe supported non-interactive flags cleanly
    help_txt = run_cmd([f"{ldir}/llama-completion", "--help"], env=env_ll, timeout=30)
    help_all = (help_txt["stdout"] or "") + "\n" + (help_txt["stderr"] or "")
    extra_non_int = []
    if "-no-cnv" in help_all or "--no-conversation" in help_all:
        extra_non_int.append("-no-cnv")
    log(f"Detected non-interactive flags: {extra_non_int}")

    if args.model == "qwen4_35b_iq2s":
        main_gguf = os.path.join(args.mnt, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
        draft_gguf = None
        n_active, kv_b_tok, ssm_b, mtp_extra_pinned, default_alpha = 8, 11 * (576 + 136), 64 * 1024 * 1024, 0, 0.76
        run_flags = ["-ctk", "q4_0", "-ctv", "q4_0", "--lazy-mode", "on", "--no-warmup"] + extra_non_int
    else:
        main_gguf = os.path.join(args.mnt, "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf")
        draft_gguf = os.path.join(args.mnt, "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
        n_active, kv_b_tok, ssm_b, mtp_extra_pinned, default_alpha = 10, 9 * (544 + 544), 28 * 1024 * 1024, int(84.64 * 1024 * 1024), 0.52
        run_flags = ["-ctk", "q8_0", "-ctv", "q8_0", "--no-warmup"] + extra_non_int

    log(f"Streaming GGUF header from FUSE mount: {main_gguf}")
    meta, tensors = parse_gguf_stream(main_gguf)
    p1 = compute_pillar1(args.model, tensors, kv_b_tok, ssm_b, ctx_len=2560, mtp_extra_pinned=mtp_extra_pinned)
    if args.model == "nemochonk_95b_iq2xxs":
        p1["mtp_exp_bytes_each"] = 3264 * 1024
    log(f"[{args.model}] Pillar 1: pinned={p1['pinned_bytes']/(1024**2):.1f} MiB, cache={p1['cache_mib']:.1f} MiB ({p1['cache_pct_experts']}% experts), draft_step_ram={p1['draft_step_ram_mb']} MB")

    # 1) Teacher-Forced Batched Expert Trace over exact verbatim prompt + 1,874-word story
    full_story = prompt_text + "\n\n" + response_text
    with open("/tmp/prompt_only.txt", "w", encoding="utf-8") as f:
        f.write(prompt_text + "\n\n")
    with open("/tmp/full_story.txt", "w", encoding="utf-8") as f:
        f.write(full_story)

    n_pre_exact = count_prompt_tokens(ldir, env_ll, main_gguf, "/tmp/prompt_only.txt")
    log(f"[{args.model}] Exact prompt token count: {n_pre_exact}")

    trace_csv = f"/tmp/{args.model}_trace.csv"
    env_tr = env_ll.copy()
    env_tr["LD_PRELOAD"] = "/tmp/libmoe_trace.so"
    env_tr["MOE_TRACE_CSV"] = trace_csv

    cmd_tf = [
        f"{ldir}/llama-completion", "-m", main_gguf, "-f", "/tmp/full_story.txt",
        "-n", "1", "-b", "128", "-ub", "128", "-c", "4096", "-ngl", "0", "-t", n_threads,
        "--no-display-prompt",
    ] + run_flags
    log(f"[{args.model}] Running TEACHER-FORCED batched pass (-b 128 -ub 128)...")
    r_tf = run_cmd(cmd_tf, env=env_tr, timeout=4200)
    tr_sz = os.path.getsize(trace_csv) if os.path.exists(trace_csv) else 0
    log(f"[{args.model}] Teacher-forced rc={r_tf['rc']} in {r_tf['elapsed_s']}s, trace_bytes={tr_sz}")
    if r_tf["rc"] != 0:
        log(f"[{args.model}] Teacher-forced stderr tail: {r_tf['stderr'][-1200:]}")

    # Always preserve compressed trace as an artifact immediately so we never lose it!
    if tr_sz > 0:
        gz_path = os.path.join(args.out_dir, f"{args.model}_trace.csv.gz")
        with open(trace_csv, "rb") as fin, gzip.open(gz_path, "wb", compresslevel=6) as fout:
            shutil.copyfileobj(fin, fout)
        log(f"[{args.model}] Saved raw trace backup: {gz_path} ({os.path.getsize(gz_path)} bytes)")

    n_pre_est = n_pre_exact if n_pre_exact is not None else int(round(len(prompt_text) / 4.2))
    pre_tr, dec_tr = parse_trace_csv_teacher_forced(trace_csv, n_active, set(p1["per_exp_by_layer"].keys()), n_pre_est) if tr_sz > 0 else ([], [])
    log(f"[{args.model}] Parsed teacher-forced trace: prefill={len(pre_tr)} tok, story_decode={len(dec_tr)} tok")

    # 2) Live MTP Sweeps (16-32 tok) at random locations in the story
    cuts = pick_random_story_cuts(response_text, n_spots=args.mtp_spots, seed=args.seed)
    spot_files, spot_meta = [], []
    for idx_s, cut in enumerate(cuts):
        sp_path = f"/tmp/mtp_spot_{idx_s}.txt"
        with open(sp_path, "w", encoding="utf-8") as f:
            f.write(prompt_text + "\n\n" + response_text[:cut])
        spot_files.append(sp_path)
        tail_snip = response_text[max(0, cut - 60) : cut].replace("\n", " ")
        spot_meta.append({"spot": idx_s, "char_offset": cut, "pct_story": round(100.0 * cut / len(response_text), 1), "tail": tail_snip})
    log(f"[{args.model}] Selected {len(cuts)} random story MTP spots ({args.mtp_tokens} tok each): {spot_meta}")

    mtp_live = {}
    for k in (1, 2, 4, 8, 16, 32):
        tot_acc, tot_drf, tot_el = 0, 0, 0.0
        spot_runs = []
        for idx_s, sp_path in enumerate(spot_files):
            cmd_mtp = [
                f"{ldir}/llama-completion", "-m", main_gguf, "-f", sp_path,
                "-n", str(args.mtp_tokens), "-b", "128", "-ub", "128", "-c", "4096",
                "-ngl", "0", "-t", n_threads,
                "--spec-type", "draft-mtp", "--spec-draft-n-max", str(k),
                "--no-display-prompt", "--verbose",
            ] + run_flags
            if draft_gguf:
                cmd_mtp += ["--model-draft", draft_gguf, "-ngld", "0"]
            r_m = run_cmd(cmd_mtp, env=env_ll, timeout=900)
            parsed = parse_mtp_log(r_m["stderr"] + "\n" + r_m["stdout"])
            parsed["spot"] = idx_s
            parsed["rc"] = r_m["rc"]
            parsed["elapsed_s"] = r_m["elapsed_s"]
            if r_m["rc"] != 0:
                parsed["err_tail"] = r_m["stderr"][-300:]
            spot_runs.append(parsed)
            tot_el += r_m["elapsed_s"]
            if parsed.get("accepted") is not None and parsed.get("drafted") is not None:
                tot_acc += parsed["accepted"]
                tot_drf += parsed["drafted"]
        agg_rate = (tot_acc / tot_drf) if tot_drf > 0 else None
        if agg_rate is None:
            rates = [sr["rate"] for sr in spot_runs if sr.get("rate") is not None]
            agg_rate = float(np.mean(rates)) if rates else None
        mtp_live[f"K={k}"] = {
            "accepted": tot_acc, "drafted": tot_drf,
            "rate": round(agg_rate, 4) if agg_rate is not None else None,
            "elapsed_s": round(tot_el, 1),
            "spots": spot_runs,
        }
        log(f"[{args.model}] Live MTP K={k} ({len(cuts)} spots x {args.mtp_tokens} tok): acc={tot_acc}/{tot_drf}, rate={agg_rate}, el={tot_el:.1f}s")

    analysis = evaluate_4pillars_maxed(p1, pre_tr, dec_tr, n_active, mtp_live, default_alpha) if len(dec_tr) >= 50 else None
    result = {
        "version": "v6_ci_teacher_forced",
        "llama_cpp_tag": tag,
        "model": args.model,
        "teacher_forced_rc": r_tf["rc"],
        "teacher_forced_elapsed_s": r_tf["elapsed_s"],
        "trace_bytes": tr_sz,
        "prefill_trace_toks": len(pre_tr),
        "decode_trace_toks": len(dec_tr),
        "mtp_tokens_per_spot": args.mtp_tokens,
        "mtp_spots": spot_meta,
        "mtp_live": mtp_live,
        "analysis": analysis,
        "elapsed_s": round(time.time() - T0, 1),
    }

    out_json = os.path.join(args.out_dir, f"4pillar_v5_{args.model}.json")
    out_txt = os.path.join(args.out_dir, f"4pillar_v5_{args.model}.txt")
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    lines = [f"=== {args.model} | Teacher-Forced Network-Streamed 4-Pillar Roofline V6 (3.5 GiB UMA, 600 MB/s SSD, 15 GB/s RAM, Compute=Inf) ==="]
    lines.append(f"llama.cpp={tag} | tf_rc={r_tf['rc']} | trace_bytes={tr_sz} | prefill_toks={len(pre_tr)} | story_decode_toks={len(dec_tr)} | tf_elapsed={r_tf['elapsed_s']}s")
    lines.append(f"MTP spots ({args.mtp_tokens} tok each): {[(s['pct_story'], s['char_offset']) for s in spot_meta]}")
    lines.append("Live MTP K-sweep (aggregated across random story spots): " + ", ".join(
        f"{k}: {v['accepted']}/{v['drafted']} ({100*v['rate']:.1f}%)" if v["rate"] is not None else f"{k}: N/A"
        for k, v in mtp_live.items()
    ))
    if analysis:
        lines.append(f"Union saturation (MB/pass, 0% cache): {analysis['union_curve']}")
        lines.append("Pillar 2 (Single-Token Cache — MEASURED HIT RATES):")
        for pol, v in analysis["pillar2"].items():
            lines.append(f"  {pol:26s}: hit={100*v['hit_rate']:5.2f}%, SSD={v['miss_mb_per_tok']:6.2f} MB/tok")
        lines.append("Pillar 3C: Dynamic Cumulative Confidence-Gated Linear MTP (tau_cum + RouterFilter + Oracle Zero-Rej):")
        for row in analysis["pillar3_dynamic_tau_cum"]:
            lines.append(
                f"  {row['regime']:48s} D={row['avg_drafted_D']:4.2f} E={row['E_acc_total']:4.2f} "
                f"rej/dAcc={row['rej_to_draft_acc_ratio']:5.3f} "
                f"SSD(acc={row['ssd_mb_tok_acc']:5.1f},rej={row['ssd_mb_tok_rej']:4.1f},tot={row['ssd_mb_tok_tot']:5.1f}) "
                f"tpsFree(100%={row['tps_free_draft_100ov']:5.2f},80%={row['tps_free_draft_80ov']:5.2f}) "
                f"tpsSeqLM(100%={row['tps_seq_lmhead_100ov']:5.2f},80%={row['tps_seq_lmhead_80ov']:5.2f})"
            )
        lines.append("Top Pillar 3A/3B+4 Configs (Fixed Linear K=1..32 + Sequoia Branched Trees W=8..256):")
        top = sorted(analysis["pillar3_4_configs"], key=lambda x: -x["tps_100pct_ov"])[:12]
        for row in top:
            lines.append(
                f"  {row['mode']:12s} K={row['max_K']:2d} W={row['W_nodes']:3d} | {row['policy']:34s} "
                f"E={row['E_acc']:5.2f} hit={row['hit_rate_pct']:5.1f}% "
                f"SSD(acc={row['ssd_mb_tok_accepted']:5.1f},rej={row['ssd_mb_tok_rejected']:5.1f},mtp={row['ssd_mb_tok_mtp_head']:4.1f},tot={row['ssd_mb_tok_total']:5.1f}) "
                f"tps(0%={row['tps_0pct_ov']:5.2f}, 80%={row['tps_80pct_ov']:5.2f}, 100%={row['tps_100pct_ov']:5.2f}) [{row['bottleneck']}]"
            )
    txt = "\n".join(lines)
    with open(out_txt, "w") as f:
        f.write(txt)
    print(txt, flush=True)
    log("DONE!")

if __name__ == "__main__":
    main()
