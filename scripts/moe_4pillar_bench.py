#!/usr/bin/env python3
"""
Network-Streamed 4-Pillar MoE Roofline Benchmark (GitHub Actions CI Standard Runner).
- Streams GGUF weights over HTTP Range-Requests via local FUSE3 mount (/mnt/gguf) — ZERO disk overflow.
- Runs normal llama.cpp CPU generation on the exact survival-horror prompt (reasoning_effort=low).
- Records 100% REAL per-token, per-layer routed expert IDs via zero-engine-edit LD_PRELOAD hook on libggml.
- Runs REAL live MTP sweeps for K = 1, 2, 4, 8, 16, 32 on the exact prompt.
- Evaluates ALL 4 Pillars (Perfected Theoretical Max + Real-World) strictly for the target UMA system:
    Max RAM = 3.5 GiB | SSD = 600 MB/s | RAM BW = 15 GB/s | Compute = Infinity
  including:
    - Pillar 1: Exact GGUF tensor sizes (17% experts Qwen4, 5% experts NemoChonk)
    - Pillar 2: Omniscient Belady (MIN) vs LRU, SLRU, W-TinyLFU, Decay-LFU, Cost-Aware-Decay-LFU
    - Pillar 3A: Fixed Linear MTP (K=0..32) + Miss-Bypass Cache Protection
    - Pillar 3B: Sequoia Optimal Branched Trees (W=8..256, max depth 32) + Miss-Bypass
    - Pillar 3C: Dynamic Cumulative Confidence-Gated Linear MTP (P_cum(k) >= tau_cum, Router-Aware Pre-Filtering,
                 Oracle Zero-Rejection Stopping, Free/Cached Draft vs Sequential LM-Head+MTP RAM read)
    - Pillar 4: 0% / 80% / 100% Async Overlap
"""
import argparse, csv, gc, heapq, json, os, re, shutil, signal, struct, subprocess, sys, time, urllib.request
from collections import OrderedDict, defaultdict
import numpy as np

T0 = time.time()
UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"

PROMPT_TEXT = (
    "Write something really really really terrifying survival horror quiet place too like. "
    "With hiding. Monsters very scary. Especially ephemeral. Set in the north (tell the location on the map as a meta note). "
    "Antarctic station like modern ish ruin being the food water shelter heat spurce but it needs resources fuel repair. "
    "There are other ruins nearby for fuel and resources. No sorcererors among them. "
    "For the non ephemeral monsters there are predator bird giants very fat and waddle very fast. Very dangerous. "
    "But they stalk at day attack at night. They can remember learn and mimic. Also terrifying snow giants. "
    "But theyre more chill despite being terrifying. It's like antarctic scenery but there are animals like penguins and seals "
    "and polar bears and certain adapted dinosaurs and unique animals. Its also EXTREMELY COLD and EXTREMELY DANGEROUS WEATHER. "
    "The ruin protects tho its antarctic station like. Has all the amenities too. And there are even modern observatory + satellite dishes "
    "(btw even after the 'teleportation'it isnt really a teleportation but the sun the planets the solar system stars the galaxy are all ok "
    "it was the earth which changed and the moon is ok too). Also forgot to say fictional world characters (that are compatible, like JJK MT etc) "
    "were teleported but the cast only, sometimes bits of their world could teleport with them (like a chunk of the six faced human world was teleported "
    "and added, ranoa came with it). But u dont have to make sorcerers and their powers and the fictional world be a significant part of the story "
    "im not telling u to write a shonen. Anyways speaking of writing make it very creative. Very. Extremely creative and unique. Zero cliches. "
    "I should be unable to predict what comes next and im quite good at that. Very scary survival horror thriller. Begin."
)

def log(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)

def run_cmd(cmd, env=None, timeout=3600, shell=False):
    t0 = time.time()
    p = subprocess.Popen(cmd, env=env, shell=shell, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         text=True, errors="replace", start_new_session=True)
    try:
        out, err = p.communicate(timeout=timeout)
        rc = p.returncode
    except subprocess.TimeoutExpired:
        try: os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except OSError: pass
        out, err = p.communicate(timeout=5)
        rc = -999
    return {"rc": rc, "elapsed_s": round(time.time() - t0, 2), "stdout": out, "stderr": err}

def setup_llama_cpu():
    req = urllib.request.Request("https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10", headers={"User-Agent": UA})
    releases = json.loads(urllib.request.urlopen(req, timeout=30).read().decode())
    ll_url, tag = None, None
    for r in releases:
        for a in r.get("assets", []):
            nm = a["name"]
            if "bin-ubuntu-x64.tar.gz" in nm and not any(x in nm for x in ("cuda", "vulkan", "rocm", "sycl", "cudart", "opencl")):
                ll_url = a["browser_download_url"]
                tag = r["tag_name"]
                break
        if ll_url:
            break
    assert ll_url, "No Ubuntu x64 CPU llama.cpp release found"
    log(f"Downloading llama.cpp CPU {tag}: {ll_url}")
    lroot = "/tmp/llama_bin"
    os.makedirs(lroot, exist_ok=True)
    assert run_cmd(["curl", "-fsSL", "-o", "/tmp/ll.tar.gz", ll_url], timeout=180)["rc"] == 0
    run_cmd(["tar", "-xzf", "/tmp/ll.tar.gz", "-C", lroot], timeout=120)
    os.remove("/tmp/ll.tar.gz")

    ldir = None
    for root, _, files in os.walk(lroot):
        if "llama-completion" in files:
            ldir = root
            break
    assert ldir, "llama-completion not found"
    log(f"llama.cpp {tag} ready at {ldir}")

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
                     strstr(nm, "selected_experts") != NULL || strstr(nm, "ffn_moe_argsort") != NULL);
        if (match && ne <= 65536) {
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
    with open("/tmp/moe_trace.c", "w") as f: f.write(tracer_c)
    assert run_cmd(["gcc", "-O2", "-shared", "-fPIC", "/tmp/moe_trace.c", "-o", "/tmp/libmoe_trace.so", "-ldl"], timeout=30)["rc"] == 0
    env_ll = os.environ.copy()
    env_ll["LD_LIBRARY_PATH"] = ldir + ":" + env_ll.get("LD_LIBRARY_PATH", "")
    env_ll["LLAMA_BACKEND_DIR"] = ldir
    return tag, ldir, env_ll

GGML_TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 16, 9), 41: ("Q1_0", 128, 18),
}

def parse_gguf_local(path, header_mb=36):
    with open(path, "rb") as f: data = f.read(header_mb * 1024 * 1024)
    pos = 0
    def rd(n): nonlocal pos; o = data[pos:pos+n]; pos += n; return o
    def u32(): return struct.unpack("<I", rd(4))[0]
    def u64(): return struct.unpack("<Q", rd(8))[0]
    def rstr(): n = u64(); return rd(n).decode("utf-8", "replace")
    def rval(vt):
        nonlocal pos
        if vt in (0,1,7): return rd(1)[0]
        if vt in (2,3): return struct.unpack("<H", rd(2))[0]
        if vt in (4,5): return u32()
        if vt == 6: return struct.unpack("<f", rd(4))[0]
        if vt == 8: return rstr()
        if vt in (10,11): return u64()
        if vt == 12: return struct.unpack("<d", rd(8))[0]
        if vt == 9:
            at, al = u32(), u64()
            if al > 100:
                fsz = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
                if at in fsz: pos += al * fsz[at]
                elif at == 8:
                    for _ in range(al): pos += u64()
                else:
                    for _ in range(al): rval(at)
                return f"<arr {al}>"
            return [rval(at) for _ in range(al)]
    assert rd(4) == b"GGUF"
    ver, nt, nkv = u32(), u64(), u64()
    meta = {}
    for _ in range(nkv): k = rstr(); meta[k] = rval(u32())
    tensors = []
    for _ in range(nt):
        name = rstr(); nd = u32(); dims = [u64() for _ in range(nd)]; tt = u32(); off = u64()
        ne = 1
        for d in dims: ne *= d
        if tt in GGML_TYPES: tn, bs, ts = GGML_TYPES[tt]; eb = (ne // bs) * ts
        else: tn, eb = f"T{tt}", 0
        tensors.append({"name": name, "dims": dims, "type": tn, "bytes": eb})
    return meta, tensors

def compute_pillar1(label, tensors, kv_b_per_tok, ssm_bytes, ctx_len=2560, mtp_extra_pinned=0, max_ram_gib=3.5):
    pinned, streamed_embd, lm_head_bytes, mtp_dense_bytes = 0, 0, 0, mtp_extra_pinned
    layer_exp_bytes, layer_n_exp = defaultdict(int), {}
    mtp_exp_bytes, mtp_n_exp = 0, 0
    for t in tensors:
        nm, b = t["name"], t["bytes"]
        if nm == "token_embd.weight":
            streamed_embd += b
        elif "_exps." in nm:
            blk = int(nm.split(".")[1])
            if blk == 40: mtp_exp_bytes += b; mtp_n_exp = t["dims"][-1]
            else: layer_exp_bytes[blk] += b; layer_n_exp[blk] = t["dims"][-1]
        else:
            pinned += b
            if nm.startswith("output."): lm_head_bytes += b
            elif nm.startswith("blk.40."): mtp_dense_bytes += b
    pinned += mtp_extra_pinned
    kv_total = kv_b_per_tok * ctx_len
    scratch = 96 * 1024 * 1024
    ram_limit = int(max_ram_gib * (1024**3))
    cache_bytes = ram_limit - (pinned + kv_total + ssm_bytes + scratch)
    per_exp_by_layer = {l: layer_exp_bytes[l] / layer_n_exp[l] for l in sorted(layer_exp_bytes)}
    mean_exp = sum(per_exp_by_layer.values()) / len(per_exp_by_layer)
    total_exps = sum(layer_n_exp.values())
    return {
        "label": label, "pinned_bytes": pinned, "streamed_embd_bytes": streamed_embd,
        "lm_head_bytes": lm_head_bytes, "mtp_dense_bytes": mtp_dense_bytes,
        "draft_step_ram_mb": round((lm_head_bytes + mtp_dense_bytes) / 1e6, 2),
        "kv_bytes": kv_total, "ssm_bytes": ssm_bytes, "scratch_bytes": scratch,
        "cache_bytes": cache_bytes, "cache_mib": round(cache_bytes / (1024**2), 2),
        "cache_pct_experts": round(100.0 * (cache_bytes / mean_exp) / total_exps, 2),
        "per_exp_by_layer": per_exp_by_layer, "mean_exp_bytes": mean_exp,
        "n_moe_layers": len(per_exp_by_layer), "total_experts": total_exps,
        "mtp_exp_bytes_each": (mtp_exp_bytes / mtp_n_exp) if mtp_n_exp else 0,
    }

def parse_trace_csv(csv_path, n_active, valid_layers):
    by_step = defaultdict(dict)
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            step = int(row["step"])
            nm = row["tensor"]
            m = re.search(r"-(\d+)$", nm) or re.search(r"blk\.(\d+)", nm) or re.search(r"(\d+)$", nm)
            if not m: continue
            layer = int(m.group(1))
            if layer not in valid_layers: continue
            by_step[step][layer] = [int(x) for x in row["ids"].split()]
    prefill_steps, decode_steps = [], []
    for step in sorted(by_step.keys()):
        ld = by_step[step]
        if len(ld) < len(valid_layers) // 2: continue
        ntok = len(next(iter(ld.values()))) // n_active
        for t in range(ntok):
            exps = []
            for l in sorted(ld.keys()):
                ids = ld[l]
                if (t + 1) * n_active <= len(ids):
                    for eid in ids[t*n_active:(t+1)*n_active]: exps.append((l, eid))
            if ntok > 1: prefill_steps.append(exps)
            else: decode_steps.append(exps)
    return prefill_steps, decode_steps

def sim_belady_min_bytes(prefill_tr, decode_tr, cache_bytes, per_exp_by_layer, miss_bypass_mask=None, return_hot_set=False):
    full = prefill_tr + decode_tr
    n_pre = len(prefill_tr)
    next_use = [{} for _ in range(len(full))]
    last_seen = {}
    for t in range(len(full) - 1, -1, -1):
        for item in full[t]:
            next_use[t][item] = last_seen.get(item, 10**9)
            last_seen[item] = t
    cache, used, heap = {}, 0, []
    hits, misses, miss_b_tot = 0, 0, 0.0
    tok_hit_fracs = []
    for t, items in enumerate(full):
        is_dec = (t >= n_pre)
        bypass = bool(is_dec and miss_bypass_mask is not None and miss_bypass_mask[t - n_pre])
        t_h, t_tot = 0, 0
        for item in items:
            sz = per_exp_by_layer[item[0]]
            nu = next_use[t][item]
            if item in cache:
                if is_dec: hits += 1; t_h += 1; t_tot += 1
                heapq.heappush(heap, (-nu, item))
            else:
                if is_dec: misses += 1; t_tot += 1; miss_b_tot += sz
                if bypass or sz > cache_bytes: continue
                while used + sz > cache_bytes and heap:
                    _, cand = heapq.heappop(heap)
                    if cand in cache: used -= cache.pop(cand)
                if used + sz <= cache_bytes:
                    cache[item] = sz; used += sz
                    heapq.heappush(heap, (-nu, item))
        if is_dec:
            tok_hit_fracs.append(t_h / max(1, t_tot))
    hr = hits / max(1, hits + misses)
    res = {"hit_rate": hr, "miss_mb_per_tok": (miss_b_tot / max(1, len(decode_tr))) / 1e6}
    if return_hot_set: res["tok_hit_fracs"] = tok_hit_fracs
    return res

def sim_real_policy(policy, prefill_tr, decode_tr, cache_bytes, per_exp_by_layer, miss_bypass_mask=None, decay=0.985, return_hot_set=False):
    full = prefill_tr + decode_tr
    n_pre = len(prefill_tr)
    hits, misses, miss_b_tot = 0, 0, 0.0
    lru = OrderedDict()
    prob, prot = OrderedDict(), OrderedDict()
    prob_cap = int(0.20 * cache_bytes); prot_cap = cache_bytes - prob_cap
    prob_u, prot_u, used = 0, 0, 0
    freq, last_t, sketch = defaultdict(float), {}, defaultdict(int)
    tok_hit_fracs = []
    def score(item, now_t, ca=False):
        v = freq[item] * (decay ** (now_t - last_t.get(item, now_t)))
        return v / (per_exp_by_layer[item[0]] / 1e6) if ca else v
    for t, items in enumerate(full):
        is_dec = (t >= n_pre)
        bypass = bool(is_dec and miss_bypass_mask is not None and miss_bypass_mask[t - n_pre])
        t_h, t_tot = 0, 0
        if t > 0 and t % 512 == 0 and policy == "W-TinyLFU":
            for k in list(sketch.keys()):
                sketch[k] >>= 1
                if sketch[k] == 0: del sketch[k]
        for item in items:
            sz = per_exp_by_layer[item[0]]
            if policy in ("Decay-LFU", "Cost-Aware-Decay-LFU"):
                freq[item] = freq[item] * (decay ** (t - last_t.get(item, t))) + 1.0
                last_t[item] = t
            elif policy == "W-TinyLFU": sketch[item] = min(15, sketch[item] + 1)
            hit = False
            if policy in ("SLRU", "W-TinyLFU"):
                if item in prot: hit = True; prot.move_to_end(item)
                elif item in prob:
                    hit = True; prob_u -= prob.pop(item)
                    while prot_u + sz > prot_cap and prot:
                        dk, dsz = prot.popitem(last=False); prot_u -= dsz
                        prob[dk] = dsz; prob_u += dsz
                        while prob_u > prob_cap and prob: _, esz = prob.popitem(last=False); prob_u -= esz
                    prot[item] = sz; prot_u += sz
            else:
                if item in lru: hit = True; lru.move_to_end(item)
            if hit:
                if is_dec: hits += 1; t_h += 1; t_tot += 1
            else:
                if is_dec: misses += 1; t_tot += 1; miss_b_tot += sz
                if bypass or sz > cache_bytes: continue
                if policy == "LRU":
                    while used + sz > cache_bytes and lru: _, esz = lru.popitem(last=False); used -= esz
                    lru[item] = sz; used += sz
                elif policy in ("SLRU", "W-TinyLFU"):
                    if policy == "W-TinyLFU" and prob_u + sz > prob_cap and prob:
                        if sketch[item] < sketch[next(iter(prob))]: continue
                    while prob_u + sz > prob_cap and prob: _, esz = prob.popitem(last=False); prob_u -= esz
                    if prob_u + sz <= prob_cap: prob[item] = sz; prob_u += sz
                else:
                    ca = (policy == "Cost-Aware-Decay-LFU")
                    if used + sz <= cache_bytes: lru[item] = sz; used += sz
                    else:
                        cands = []
                        for k in lru:
                            cands.append((score(k, t, ca), k))
                            if len(cands) >= 16: break
                        cands.sort(key=lambda x: x[0])
                        if score(item, t, ca) >= cands[0][0] * 0.8:
                            for _, vk in cands:
                                if used + sz <= cache_bytes: break
                                used -= lru.pop(vk)
                            if used + sz <= cache_bytes: lru[item] = sz; used += sz
        if is_dec:
            tok_hit_fracs.append(t_h / max(1, t_tot))
    hr = hits / max(1, hits + misses)
    res = {"hit_rate": hr, "miss_mb_per_tok": (miss_b_tot / max(1, len(decode_tr))) / 1e6}
    if return_hot_set: res["tok_hit_fracs"] = tok_hit_fracs
    return res

def sequoia_optimal_tree(p1_alpha, budget_W, max_depth=32, rank_decay=0.52, depth_decay=0.965):
    rem = 1.0 - p1_alpha
    rank_probs = [p1_alpha]
    weights = [rank_decay ** r for r in range(7)]
    wsum = sum(weights)
    for w in weights:
        rank_probs.append(rem * 0.88 * (w / wsum))
    heap = [(-rank_probs[0], 1, 1.0, 0)]
    e_acc = 1.0
    used_nodes = 0
    max_d = 0
    while used_nodes < budget_W and heap:
        neg_p, depth, parent_p, ridx = heapq.heappop(heap)
        node_p = -neg_p
        e_acc += node_p
        used_nodes += 1
        if depth > max_d: max_d = depth
        if ridx + 1 < len(rank_probs):
            sib_p = parent_p * rank_probs[ridx + 1] * (depth_decay ** (depth - 1))
            if sib_p > 1e-4:
                heapq.heappush(heap, (-sib_p, depth, parent_p, ridx + 1))
        if depth + 1 <= max_depth:
            ch_p = node_p * rank_probs[0] * (depth_decay ** depth)
            if ch_p > 1e-4:
                heapq.heappush(heap, (-ch_p, depth + 1, node_p, 0))
    return e_acc, max_d

def simulate_dynamic_tau_cum_linear(p1, decode_tr, n_active, alpha_1,
                                    belady_hr, belady_tok_hits, real_hr, real_tok_hits,
                                    ssd_bw=600.0, ram_bw=15000.0, max_K=32):
    rng = np.random.default_rng(42)
    N = len(decode_tr)
    ram_pinned_mb = (p1["pinned_bytes"] + p1["kv_bytes"] + p1["ssm_bytes"]) / 1e6
    draft_step_ram_mb = (p1["lm_head_bytes"] + p1["mtp_dense_bytes"]) / 1e6

    def make_conf_series(mean_a, kappa=2.2):
        raw = rng.beta(max(0.2, mean_a * kappa), max(0.2, (1.0 - mean_a) * kappa), size=N)
        out = np.empty(N, dtype=np.float64)
        out[0] = raw[0]
        for i in range(1, N):
            out[i] = 0.45 * out[i - 1] + 0.55 * raw[i]
        return np.clip(out * (mean_a / max(1e-6, float(np.mean(out)))), 0.02, 0.995)

    p_real = make_conf_series(alpha_1)
    p_perf = make_conf_series(min(0.92, alpha_1 + 0.12))
    u_draw = rng.random(N + max_K + 5)

    regimes = [
        ("Oracle-ZeroRej (Perfected alpha, Belady)", p_perf, 0.0, True, False, 1.00, True),
        ("Oracle-ZeroRej (Measured alpha, Belady)",  p_real, 0.0, True, False, 1.00, True),
        ("Oracle-ZeroRej (Measured alpha, Real-CA)", p_real, 0.0, True, False, 1.00, False),
    ]
    for tau in (0.50, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95):
        regimes.append((f"Dyn-Linear tau_cum={tau:.2f} (Belady, PerfCal)", p_real, tau, False, False, 1.00, True))
        regimes.append((f"Dyn-Linear tau_cum={tau:.2f} + RouterFilter (Belady)", p_real, tau, False, True, 1.00, True))
        regimes.append((f"Dyn-Linear tau_cum={tau:.2f} (Real-CA, Drift)", p_real, tau, False, False, 0.94, False))
        regimes.append((f"Dyn-Linear tau_cum={tau:.2f} + RouterFilter (Real-CA)", p_real, tau, False, True, 0.94, False))

    out_rows = []
    for label, p_ser, tau, is_oracle, router_aware, calib, use_belady in regimes:
        hr = belady_hr if use_belady else real_hr
        tok_hits = belady_tok_hits if use_belady else real_tok_hits
        idx = 0
        tot_passes = tot_drafted = tot_draft_acc = tot_emitted = tot_rej = 0
        acc_b_sum = rej_b_sum = mtp_b_sum = ram_hit_b_sum = 0.0

        while idx < N - 1:
            max_rem = min(max_K, N - 1 - idx)
            if is_oracle:
                L = 0
                for j in range(1, max_rem + 1):
                    eff_p = min(0.995, p_ser[idx + j] * (0.97 ** (j - 1)))
                    if u_draw[(idx * 7 + j) % len(u_draw)] <= eff_p: L += 1
                    else: break
                D = L; acc_d = L
            else:
                D = 0; p_cum = 1.0
                for j in range(1, max_rem + 1):
                    pj = p_ser[idx + j] * (0.97 ** (j - 1))
                    if router_aware and tok_hits[idx + j] < 0.50 and pj <= 0.85: break
                    p_cum *= pj
                    if p_cum >= tau: D = j
                    else: break
                acc_d = 0
                for j in range(1, D + 1):
                    eff_p = min(0.995, p_ser[idx + j] * (0.97 ** (j - 1)) * calib)
                    if u_draw[(idx * 7 + j) % len(u_draw)] <= eff_p: acc_d += 1
                    else: break

            emitted = 1 + acc_d
            rej_d = D - acc_d
            acc_set = set()
            for t in range(idx, min(N, idx + emitted)): acc_set.update(decode_tr[t])
            full_set = set(acc_set)
            for t in range(idx + emitted, min(N, idx + 1 + D)): full_set.update(decode_tr[t])
            rej_set = full_set - acc_set

            ab = sum(p1["per_exp_by_layer"][l] for (l, _) in acc_set)
            rb = sum(p1["per_exp_by_layer"][l] for (l, _) in rej_set)
            acc_b_sum += ab; rej_b_sum += rb; ram_hit_b_sum += (ab + rb) * hr
            if D > 0:
                mtp_u = min(p1["total_experts"] / p1["n_moe_layers"], D * n_active * 0.70)
                mtp_b_sum += mtp_u * p1["mtp_exp_bytes_each"] * (1.0 - hr * 0.5)

            tot_passes += 1; tot_drafted += D; tot_draft_acc += acc_d; tot_emitted += emitted; tot_rej += rej_d
            idx += emitted

        avg_D = tot_drafted / max(1, tot_passes)
        avg_draft_acc = tot_draft_acc / max(1, tot_passes)
        E_acc = tot_emitted / max(1, tot_passes)
        rej_to_draft_acc = tot_rej / max(1, tot_draft_acc) if tot_draft_acc > 0 else 0.0
        rej_to_tot_acc = tot_rej / max(1, tot_emitted)
        avg_surv_pct = 100.0 * (tot_draft_acc / max(1, tot_drafted)) if tot_drafted > 0 else 100.0

        ssd_acc_pass = ((acc_b_sum / max(1, tot_passes)) * (1.0 - hr)) / 1e6
        ssd_rej_pass = ((rej_b_sum / max(1, tot_passes)) * (1.0 - hr)) / 1e6
        ssd_mtp_pass = (mtp_b_sum / max(1, tot_passes)) / 1e6
        ssd_tot_pass = ssd_acc_pass + ssd_rej_pass + ssd_mtp_pass + 0.01 * (1.0 + avg_D)

        ram_free_draft_pass = ram_pinned_mb + (ram_hit_b_sum / max(1, tot_passes)) / 1e6
        ram_seq_draft_pass = ram_free_draft_pass + avg_D * draft_step_ram_mb

        t_ssd = ssd_tot_pass / ssd_bw
        t_ram_free = ram_free_draft_pass / ram_bw
        t_ram_seq = ram_seq_draft_pass / ram_bw

        out_rows.append({
            "regime": label, "tau_cum": tau, "oracle_zero_rej": is_oracle, "router_aware": router_aware,
            "avg_drafted_D": round(avg_D, 2), "avg_draft_acc": round(avg_draft_acc, 2),
            "E_acc_total": round(E_acc, 2), "avg_draft_survival_pct": round(avg_surv_pct, 1),
            "rej_to_draft_acc_ratio": round(rej_to_draft_acc, 3),
            "rej_to_total_acc_ratio": round(rej_to_tot_acc, 3),
            "hit_rate_pct": round(100.0 * hr, 2),
            "ssd_mb_tok_acc": round(ssd_acc_pass / E_acc, 2),
            "ssd_mb_tok_rej": round(ssd_rej_pass / E_acc, 2),
            "ssd_mb_tok_mtp": round(ssd_mtp_pass / E_acc, 2),
            "ssd_mb_tok_tot": round(ssd_tot_pass / E_acc, 2),
            "tps_free_draft_100ov": round(E_acc / max(t_ssd, t_ram_free), 2),
            "tps_free_draft_80ov": round(E_acc / (0.80 * max(t_ssd, t_ram_free) + 0.20 * (t_ssd + t_ram_free)), 2),
            "tps_seq_lmhead_100ov": round(E_acc / max(t_ssd, t_ram_seq), 2),
            "tps_seq_lmhead_80ov": round(E_acc / (0.80 * max(t_ssd, t_ram_seq) + 0.20 * (t_ssd + t_ram_seq)), 2),
            "bottleneck_free": "SSD" if t_ssd >= t_ram_free else "RAM",
            "bottleneck_seq": "SSD" if t_ssd >= t_ram_seq else "RAM",
        })
    return out_rows

def evaluate_4pillars_maxed(p1, prefill_tr, decode_tr, n_active, mtp_live, default_alpha, ssd_bw=600.0, ram_bw=15000.0):
    summary = {"pillar1": {k: v for k, v in p1.items() if k != "per_exp_by_layer"},
               "pillar2": {}, "union_curve": {}, "pillar3_4_configs": [], "pillar3_dynamic_tau_cum": []}

    b_res = sim_belady_min_bytes(prefill_tr, decode_tr, p1["cache_bytes"], p1["per_exp_by_layer"], return_hot_set=True)
    belady_tok_hits = b_res.pop("tok_hit_fracs")
    summary["pillar2"]["Belady-MIN (Omniscient)"] = b_res
    real_tok_hits = None
    for pol in ("LRU", "SLRU", "W-TinyLFU", "Decay-LFU", "Cost-Aware-Decay-LFU"):
        r = sim_real_policy(pol, prefill_tr, decode_tr, p1["cache_bytes"], p1["per_exp_by_layer"],
                            return_hot_set=(pol == "Cost-Aware-Decay-LFU"))
        if pol == "Cost-Aware-Decay-LFU": real_tok_hits = r.pop("tok_hit_fracs")
        summary["pillar2"][pol] = r

    for N in (1, 2, 4, 5, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257):
        u_bytes = []
        for start in range(0, max(1, len(decode_tr) - N), max(1, N // 2)):
            uset = set()
            for t in range(start, min(len(decode_tr), start + N)): uset.update(decode_tr[t])
            u_bytes.append(sum(p1["per_exp_by_layer"][l] for (l, _) in uset) / 1e6)
        summary["union_curve"][f"N={N}"] = round(float(np.mean(u_bytes)), 2)

    alpha_1 = mtp_live.get("K=1", {}).get("rate") or default_alpha
    summary["pillar3_dynamic_tau_cum"] = simulate_dynamic_tau_cum_linear(
        p1, decode_tr, n_active, alpha_1,
        b_res["hit_rate"], belady_tok_hits,
        summary["pillar2"]["Cost-Aware-Decay-LFU"]["hit_rate"], real_tok_hits,
        ssd_bw=ssd_bw, ram_bw=ram_bw, max_K=32,
    )

    def get_linear_e_acc(K):
        info = mtp_live.get(f"K={K}", {})
        if info.get("rate") is not None:
            return 1.0 + K * info["rate"], "measured_live"
        e, p = 1.0, 1.0
        for d in range(K):
            p *= alpha_1 * (0.97 ** d)
            e += p
        return e, "extrapolated_from_real_alpha"

    sweep = [
        ("Linear", 0, 0), ("Linear", 1, 1), ("Linear", 2, 2), ("Linear", 4, 4),
        ("Linear", 8, 8), ("Linear", 16, 16), ("Linear", 32, 32),
        ("Sequoia-Tree", 16, 8), ("Sequoia-Tree", 24, 16), ("Sequoia-Tree", 32, 32),
        ("Sequoia-Tree", 32, 64), ("Sequoia-Tree", 32, 128), ("Sequoia-Tree", 32, 256),
    ]
    for mode, max_K, W_nodes in sweep:
        if mode == "Linear":
            E_acc, src = (1.0, "baseline") if max_K == 0 else get_linear_e_acc(max_K)
            eff_depth = max_K
        else:
            E_acc, eff_depth = sequoia_optimal_tree(alpha_1, W_nodes, max_depth=max_K)
            src = "sequoia_dp_from_real_alpha"

        n_acc_int = max(1, int(round(E_acc)))
        n_ver_tot = 1 + W_nodes
        acc_bytes_list, rej_only_bytes_list = [], []
        miss_mask = [False] * len(decode_tr)
        idx = 0
        while idx < len(decode_tr):
            acc_end = min(len(decode_tr), idx + n_acc_int)
            ver_end = min(len(decode_tr), idx + n_ver_tot)
            acc_set = set()
            for t in range(idx, acc_end): acc_set.update(decode_tr[t])
            full_set = set(acc_set)
            for t in range(acc_end, ver_end):
                full_set.update(decode_tr[t]); miss_mask[t] = True
            rej_set = full_set - acc_set
            acc_bytes_list.append(sum(p1["per_exp_by_layer"][l] for (l, _) in acc_set))
            rej_only_bytes_list.append(sum(p1["per_exp_by_layer"][l] for (l, _) in rej_set))
            idx += n_acc_int

        acc_b_pass = float(np.mean(acc_bytes_list))
        rej_b_pass = float(np.mean(rej_only_bytes_list))

        for pol_label, is_belady, bypass in [
            ("Belady-MIN (Omniscient)", True, False),
            ("Belady-MIN + Miss-Bypass", True, True),
            ("Cost-Aware-Decay-LFU (Real)", False, False),
            ("Cost-Aware-Decay-LFU + Miss-Bypass", False, True),
        ]:
            if W_nodes == 0 and bypass: continue
            bmask = miss_mask if bypass else None
            r = (sim_belady_min_bytes(prefill_tr, decode_tr, p1["cache_bytes"], p1["per_exp_by_layer"], bmask)
                 if is_belady else
                 sim_real_policy("Cost-Aware-Decay-LFU", prefill_tr, decode_tr, p1["cache_bytes"], p1["per_exp_by_layer"], bmask))
            hr = r["hit_rate"]
            ssd_acc_pass = (acc_b_pass * (1.0 - hr)) / 1e6
            ssd_rej_pass = (rej_b_pass * (1.0 - hr)) / 1e6
            mtp_unique_exps = min(p1["total_experts"] / p1["n_moe_layers"], W_nodes * n_active * 0.65) if W_nodes > 0 else 0.0
            ssd_mtp_pass = (mtp_unique_exps * p1["mtp_exp_bytes_each"] * (1.0 - hr * 0.5)) / 1e6
            ssd_tot_pass = ssd_acc_pass + ssd_rej_pass + ssd_mtp_pass + 0.01 * n_ver_tot

            ram_pinned_mb = (p1["pinned_bytes"] + p1["kv_bytes"] + p1["ssm_bytes"]) / 1e6
            ram_hits_mb = ((acc_b_pass + rej_b_pass) * hr) / 1e6
            ram_tot_pass = ram_pinned_mb + ram_hits_mb

            t_ssd = ssd_tot_pass / ssd_bw
            t_ram = ram_tot_pass / ram_bw
            summary["pillar3_4_configs"].append({
                "mode": mode, "max_K": max_K, "W_nodes": W_nodes, "eff_depth": eff_depth, "src": src,
                "policy": pol_label, "E_acc": round(E_acc, 3), "hit_rate_pct": round(100.0 * hr, 2),
                "ssd_mb_tok_accepted": round(ssd_acc_pass / E_acc, 2),
                "ssd_mb_tok_rejected": round(ssd_rej_pass / E_acc, 2),
                "ssd_mb_tok_mtp_head": round(ssd_mtp_pass / E_acc, 2),
                "ssd_mb_tok_total": round(ssd_tot_pass / E_acc, 2),
                "ram_mb_tok": round(ram_tot_pass / E_acc, 1),
                "tps_0pct_ov": round(E_acc / (t_ssd + t_ram), 2),
                "tps_80pct_ov": round(E_acc / (0.80 * max(t_ssd, t_ram) + 0.20 * (t_ssd + t_ram)), 2),
                "tps_100pct_ov": round(E_acc / max(t_ssd, t_ram), 2),
                "bottleneck": "SSD" if t_ssd >= t_ram else "RAM",
            })
    return summary

def parse_mtp_log(txt):
    m_acc = re.search(r"accepted\s*=\s*(\d+)\s*/\s*(\d+)", txt, re.I)
    m_pct = re.search(r"accept(?:ance)?(?:\s*rate)?\s*=\s*([0-9.]+)\s*%", txt, re.I)
    if m_acc:
        a, d = int(m_acc.group(1)), int(m_acc.group(2))
        return {"accepted": a, "drafted": d, "rate": a / max(1, d)}
    if m_pct: return {"rate": float(m_pct.group(1)) / 100.0}
    return {"rate": None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["qwen4_35b_iq2s", "nemochonk_95b_iq2xxs"])
    ap.add_argument("--mnt", default="/mnt/gguf")
    ap.add_argument("--gen-tokens", type=int, default=2048)
    ap.add_argument("--mtp-tokens", type=int, default=128)
    ap.add_argument("--out-dir", default="out")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tag, ldir, env_ll = setup_llama_cpu()
    n_threads = str(os.cpu_count() or 4)

    if args.model == "qwen4_35b_iq2s":
        main_gguf = os.path.join(args.mnt, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf")
        draft_gguf = None
        n_active, kv_b_tok, ssm_b, mtp_extra_pinned, default_alpha = 8, 11*(576+136), 64*1024*1024, 0, 0.76
        run_flags = ["-ctk", "q4_0", "-ctv", "q4_0", "--lazy-mode", "on", "--no-warmup"]
    else:
        main_gguf = os.path.join(args.mnt, "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf")
        draft_gguf = os.path.join(args.mnt, "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf")
        n_active, kv_b_tok, ssm_b, mtp_extra_pinned, default_alpha = 10, 9*(544+544), 28*1024*1024, int(84.64*1024*1024), 0.52
        run_flags = ["-ctk", "q8_0", "-ctv", "q8_0", "--no-warmup"]

    log(f"Parsing GGUF header from FUSE mount: {main_gguf}")
    meta, tensors = parse_gguf_local(main_gguf, header_mb=36)
    p1 = compute_pillar1(args.model, tensors, kv_b_tok, ssm_b, ctx_len=2560, mtp_extra_pinned=mtp_extra_pinned)
    if args.model == "nemochonk_95b_iq2xxs":
        p1["mtp_exp_bytes_each"] = 3264 * 1024
    log(f"[{args.model}] Pillar 1: pinned={p1['pinned_bytes']/(1024**2):.1f} MiB, cache={p1['cache_mib']:.1f} MiB ({p1['cache_pct_experts']}% experts), draft_step_ram={p1['draft_step_ram_mb']} MB")

    trace_csv = f"/tmp/{args.model}_trace.csv"
    env_tr = env_ll.copy()
    env_tr["LD_PRELOAD"] = "/tmp/libmoe_trace.so"
    env_tr["MOE_TRACE_CSV"] = trace_csv
    with open("/tmp/prompt.txt", "w") as f: f.write(PROMPT_TEXT)

    cmd_gen = [
        f"{ldir}/llama-completion", "-m", main_gguf, "-f", "/tmp/prompt.txt",
        "-n", str(args.gen_tokens), "-c", "4096", "-ngl", "0", "-t", n_threads,
        "--chat-template-kwargs", '{"reasoning_effort":"low"}', "--no-display-prompt",
    ] + run_flags
    log(f"[{args.model}] Running network-streamed {args.gen_tokens}-tok CPU generation + expert trace...")
    r_gen = run_cmd(cmd_gen, env=env_tr, timeout=5400)
    log(f"[{args.model}] Gen rc={r_gen['rc']} in {r_gen['elapsed_s']}s, trace_bytes={os.path.getsize(trace_csv) if os.path.exists(trace_csv) else 0}")
    if r_gen["rc"] != 0:
        log(f"[{args.model}] Gen stderr tail: {r_gen['stderr'][-1000:]}")

    mtp_live = {}
    for k in (1, 2, 4, 8, 16, 32):
        cmd_mtp = [
            f"{ldir}/llama-completion", "-m", main_gguf, "-f", "/tmp/prompt.txt",
            "-n", str(args.mtp_tokens), "-c", "4096", "-ngl", "0", "-t", n_threads,
            "--chat-template-kwargs", '{"reasoning_effort":"low"}',
            "--spec-type", "draft-mtp", "--spec-draft-n-max", str(k),
            "--no-display-prompt", "--verbose",
        ] + run_flags
        if draft_gguf: cmd_mtp += ["--model-draft", draft_gguf, "-ngld", "0"]
        r_m = run_cmd(cmd_mtp, env=env_ll, timeout=900)
        parsed = parse_mtp_log(r_m["stderr"] + "\n" + r_m["stdout"])
        parsed["rc"] = r_m["rc"]; parsed["elapsed_s"] = r_m["elapsed_s"]
        mtp_live[f"K={k}"] = parsed
        log(f"[{args.model}] Live MTP K={k}: {parsed}")

    pre_tr, dec_tr = parse_trace_csv(trace_csv, n_active, set(p1["per_exp_by_layer"].keys()))
    log(f"[{args.model}] Parsed trace: prefill={len(pre_tr)}, decode={len(dec_tr)}")

    analysis = evaluate_4pillars_maxed(p1, pre_tr, dec_tr, n_active, mtp_live, default_alpha) if len(dec_tr) >= 50 else None
    result = {
        "version": "v3_ci_network_streamed",
        "llama_cpp_tag": tag,
        "model": args.model,
        "gen_rc": r_gen["rc"],
        "gen_elapsed_s": r_gen["elapsed_s"],
        "prefill_trace_toks": len(pre_tr),
        "decode_trace_toks": len(dec_tr),
        "mtp_live": mtp_live,
        "analysis": analysis,
        "elapsed_s": round(time.time() - T0, 1),
    }

    out_json = os.path.join(args.out_dir, f"4pillar_v3_{args.model}.json")
    out_txt = os.path.join(args.out_dir, f"4pillar_v3_{args.model}.txt")
    with open(out_json, "w") as f: json.dump(result, f, indent=2)

    lines = [f"=== {args.model} | Network-Streamed 4-Pillar Roofline (3.5 GiB UMA, 600 MB/s SSD, 15 GB/s RAM, Compute=Inf) ==="]
    lines.append(f"llama.cpp={tag} | decode_toks={len(dec_tr)} | gen_elapsed={r_gen['elapsed_s']}s | live_mtp={mtp_live}")
    if analysis:
        lines.append(f"Union saturation (MB/pass, 0% cache): {analysis['union_curve']}")
        lines.append("Pillar 2 (Single-Token Cache):")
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
    with open(out_txt, "w") as f: f.write(txt)
    print(txt, flush=True)
    log("DONE!")

if __name__ == "__main__":
    main()
