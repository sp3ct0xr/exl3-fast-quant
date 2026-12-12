"""Gate 2: quantize_exl3_batch pipeline - baseline parity, determinism, thread-safety and speed (exllamav3 v1.7.0).

  1. Against the unpatched exllamav3 (always runs the exact configuration):
       python tests/verify_multigpu_determinism.py --mode save_base --ref ref_gate2.pt
  2. Against the patched exllamav3:
       python tests/verify_multigpu_determinism.py --mode verify --ref ref_gate2.pt

Problem: per expert a gate / up pair sharing one Hessian (K_gu) and a down projection (K_dn), codebooks mcg and mul1,
with and without scaled Hessians, plus a CPU-resident Hessian that is swapped onto the device (H_swap_device).

Checks (verify):
  exact mode  (fast_g_scale = False, refit_rounds = 2): mean proxy error equals the baseline's within --exact-tol
              (the batched Hadamard / Cholesky refit change fp32 rounding, not the algorithm)
  fast mode   (explicit fast_g_scale = True, refit_rounds = 1): mean proxy error within --fast-tol (relative) of the
              baseline, and the share of tensors that fell back to the full g_scale search is reported
  2-GPU       (only with >= 2 CUDA devices): two concurrent runs and the 1-GPU run give bit-identical suh / svh / trellis
"""
import argparse
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from exllamav3.modules.quant.exl3_lib import quantize as qmod
from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch
from exllamav3.ext import exllamav3_ext as ext


def make_problem(n_experts, H, I):
    g = torch.Generator(device = "cpu").manual_seed(42)
    gate = [torch.randn((H, I), generator = g, dtype = torch.float32) * 0.05 for _ in range(n_experts)]
    up = [torch.randn((H, I), generator = g, dtype = torch.float32) * 0.05 for _ in range(n_experts)]
    down = [torch.randn((I, H), generator = g, dtype = torch.float32) * 0.05 for _ in range(n_experts)]
    # Per-input-channel scale spread so scaled_ldl has something to do
    spread = torch.exp(torch.randn(H, generator = g) * 0.3)
    H_in, H_dn = [], []
    for _ in range(n_experts):
        a = torch.randn((H, H // 4), generator = g, dtype = torch.float32) * 0.1
        h = a @ a.T + 0.5 * torch.eye(H)
        H_in.append(h * spread[:, None] * spread[None, :])
        b = torch.randn((I, I // 4), generator = g, dtype = torch.float32) * 0.1
        H_dn.append(b @ b.T + 0.5 * torch.eye(I))
    return gate, up, down, H_in, H_dn


def make_hd(Hm, key, dev, swap):
    hd = {
        "H": Hm.clone() if swap else Hm.clone().to(dev),
        "first_key": key,
        "count": 100,
        "finalized": False,
        "num_total": 0,
        "inf_nan": torch.zeros(2, dtype = torch.long, device = dev),
        "device": dev,
    }
    if swap:
        hd["H_swap_device"] = dev
    return hd


def run_experts(problem, devices, cfg, chunk = 4, K_gu = 3, K_dn = 4):
    gate, up, down, H_in, H_dn = problem
    ne = len(gate)
    chunks = [list(range(c0, min(ne, c0 + chunk))) for c0 in range(0, ne, chunk)]
    lock = threading.Lock()
    it = iter(chunks)
    out = {}
    base_qa = {"apply_out_scales": True, "device_ratios": None}
    base_qa.update({k: v for k, v in cfg.items() if k not in ("swap",)})
    swap = cfg.get("swap", False)

    def take():
        with lock:
            return next(it, None)

    def worker(d):
        dev = torch.device(f"cuda:{d}")
        with torch.cuda.device(dev), torch.inference_mode():
            while (es := take()) is not None:
                hd_gu = {e: make_hd(H_in[e], f"e{e}.gu", dev, swap) for e in es}
                hd_dn = {e: make_hd(H_dn[e], f"e{e}.dn", dev, swap) for e in es}
                gu_ws, gu_hds, gu_qas, gu_meta = [], [], [], []
                for e in es:
                    for pj, src in (("gate", gate), ("up", up)):
                        gu_ws.append(src[e].to(dev).contiguous())
                        gu_hds.append(hd_gu[e])
                        gu_qas.append({**base_qa, "seed": 7 + e, "K": K_gu, "devices": [d]})
                        gu_meta.append((e, pj))
                res = quantize_exl3_batch(gu_ws, gu_hds, gu_qas)
                for (e, pj), (perr, t) in zip(gu_meta, res):
                    cpu_t = {k: v.cpu() for k, v in t.items()}
                    with lock:
                        out[(e, pj)] = (perr, cpu_t)
                dn_ws = [down[e].to(dev).contiguous() for e in es]
                dn_hds = [hd_dn[e] for e in es]
                dn_qas = [{**base_qa, "seed": 7 + e, "K": K_dn, "devices": [d]} for e in es]
                res = quantize_exl3_batch(dn_ws, dn_hds, dn_qas)
                for e, (perr, t) in zip(es, res):
                    cpu_t = {k: v.cpu() for k, v in t.items()}
                    with lock:
                        out[(e, "down")] = (perr, cpu_t)

    t0 = time.time()
    if len(devices) == 1:
        worker(devices[0])
    else:
        with ThreadPoolExecutor(len(devices)) as ex:
            for f in [ex.submit(worker, d) for d in devices]:
                f.result()
    for d in devices:
        torch.cuda.synchronize(d)
    return out, time.time() - t0


def compare_exact(a, b, label):
    assert set(a.keys()) == set(b.keys())
    max_perr_diff = 0.0
    tensor_diffs = 0
    for k in sorted(a.keys()):
        pa, ta = a[k]
        pb, tb = b[k]
        max_perr_diff = max(max_perr_diff, abs(pa - pb))
        for tk in ("suh", "svh", "trellis"):
            if not torch.equal(ta[tk], tb[tk]):
                tensor_diffs += 1
    print(f"[{label}] max_perr_diff={max_perr_diff:.2e}, tensor_diffs={tensor_diffs}")
    return max_perr_diff, tensor_diffs


def mean_perr(out):
    return statistics.fmean(v[0] for v in out.values())


def configs():
    # name -> quant_args
    for cbn, cbf in (("mcg", {"mcg": True}), ("mul1", {"mul1": True})):
        for scaled in (False, True):
            yield f"{cbn}_scaled{int(scaled)}", {**cbf, "scaled_hessian": scaled}
    yield "mcg_scaled0_swap", {"mcg": True, "scaled_hessian": False, "swap": True}


EXACT = {"fast_g_scale": False, "refit_rounds": 2}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices = ["save_base", "verify"], required = True)
    ap.add_argument("--ref", required = True)
    ap.add_argument("--experts", type = int, default = 8)
    ap.add_argument("--H", type = int, default = 1024)
    ap.add_argument("--I", type = int, default = 512)
    ap.add_argument("--exact-tol", type = float, default = 1e-5)
    ap.add_argument("--fast-tol", type = float, default = 0.02)
    ap.add_argument("--json", default = None)
    args = ap.parse_args()

    print(f"Using ext from: {ext.__file__}")
    problem = make_problem(args.experts, args.H, args.I)
    report = {"experts": args.experts, "H": args.H, "I": args.I, "configs": {}}

    if args.mode == "save_base":
        saved = {}
        for name, cfg in configs():
            out, secs = run_experts(problem, [0], {**cfg, **EXACT})
            saved[name] = {"out": out, "secs": secs}
            report["configs"][name] = {"secs": secs, "mean_perr": mean_perr(out)}
            print(f"[base {name}] {secs:.1f}s mean proxy_err {mean_perr(out):.8f}")
        torch.save(saved, args.ref)
        print(f"Saved baseline output to {args.ref}")
    else:
        base = torch.load(args.ref, weights_only = False)
        ok = True
        for name, cfg in configs():
            b_out, b_secs = base[name]["out"], base[name]["secs"]
            b_mean = mean_perr(b_out)
            # warm-up so one-time costs (linalg load, kernel selection) are not charged to the first config
            exact, e_secs = run_experts(problem, [0], {**cfg, **EXACT})
            e_mean = mean_perr(exact)
            qmod.G_SCALE_STATS["searches"] = qmod.G_SCALE_STATS["fallbacks"] = 0
            fast, f_secs = run_experts(problem, [0], {**cfg, "fast_g_scale": True, "refit_rounds": 1})
            f_mean = mean_perr(fast)
            searches = qmod.G_SCALE_STATS["searches"]
            fallbacks = qmod.G_SCALE_STATS["fallbacks"]
            same = sum(torch.equal(exact[k][1]["trellis"], b_out[k][1]["trellis"]) for k in b_out)
            print(f"[{name}] base {b_secs:.1f}s ({b_mean:.8f}) | exact {e_secs:.1f}s ({e_mean:.8f}, delta {e_mean - b_mean:+.2e}, "
                  f"{same}/{len(b_out)} trellis identical) | fast {f_secs:.1f}s ({f_mean:.8f}, {100 * (f_mean / b_mean - 1):+.3f}%, "
                  f"x{b_secs / f_secs:.2f}) | g_scale fallbacks {fallbacks}/{searches}")
            report["configs"][name] = {
                "base_secs": b_secs, "base_mean_perr": b_mean,
                "exact_secs": e_secs, "exact_mean_perr": e_mean, "exact_trellis_identical": same, "n": len(b_out),
                "fast_secs": f_secs, "fast_mean_perr": f_mean, "g_scale_fallbacks": fallbacks, "g_scale_searches": searches,
            }
            if abs(e_mean - b_mean) > args.exact_tol:
                print(f"  FAIL: exact mode drifted by {e_mean - b_mean:+.2e} (> {args.exact_tol})")
                ok = False
            if f_mean > b_mean * (1 + args.fast_tol):
                print(f"  FAIL: fast mode proxy error {100 * (f_mean / b_mean - 1):+.2f}% above baseline (> {100 * args.fast_tol}%)")
                ok = False
            if searches and fallbacks / searches > 0.15:
                print(f"  FAIL: {100 * fallbacks / searches:.0f}% of g_scale searches fell back to the full search")
                ok = False

        mgpu_skipped = torch.cuda.device_count() < 2
        if not mgpu_skipped:
            cfg = {"mcg": True, "scaled_hessian": False, **EXACT}
            one, _ = run_experts(problem, [0], cfg)
            two_a, _ = run_experts(problem, [1, 0], cfg)
            two_b, _ = run_experts(problem, [1, 0], cfg)
            p_ab, t_ab = compare_exact(two_a, two_b, "2-GPU run A vs run B")
            p_12, t_12 = compare_exact(one, two_a, "1-GPU vs 2-GPU run A")
            ok = ok and t_ab == 0 and p_ab == 0.0 and t_12 == 0 and p_12 == 0.0
        else:
            print("Only one CUDA device: 2-GPU concurrency determinism check skipped")
        report["multigpu_skipped"] = mgpu_skipped
        report["ok"] = ok
        if args.json:
            with open(args.json, "w") as f:
                json.dump(report, f, indent = 1)
        if ok and mgpu_skipped:
            print("Gate 2 PASSED (single-GPU; 2-GPU determinism check skipped)")
        else:
            print("Gate 2 PASSED!" if ok else "Gate 2 FAILED")
        raise SystemExit(0 if ok else 1)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(report, f, indent = 1)


if __name__ == "__main__":
    main()
