"""Gate 1: bit-exactness and throughput of EXL3 quantize_tiles (exllamav3 v1.7.0).

Usage (run from an exllamav3 checkout with the extension built, so that `exllamav3` and `exllamav3_ext` import):
  1. Against the unpatched extension:
       python tests/verify_bit_exact.py --mode save_ref --ref ref_tiles.pt --json base.json
  2. Against the patched extension (exact: every output bit must match):
       python tests/verify_bit_exact.py --mode verify --ref ref_tiles.pt --json patched.json
  3. Warm-start / tagged-min variants (EXL3_QT_WAVA=n for K = 2..4, EXL3_QT_HMNMX=1 for K = 3, 4; not bit-identical): L = 256 cases are checked for tile MSE
     within --wava-tol (relative, default 0.5%) of the reference instead, everything else must stay exact:
       EXL3_QT_WAVA=128 python tests/verify_bit_exact.py --mode verify --ref ref_tiles.pt --wava-tol 0.005
  4. Benchmark only (2304 / 4608 tiles, mcg and mul1, K = 2..4):
       python tests/verify_bit_exact.py --mode bench --ref unused
"""
import argparse
import json
import os
import statistics
import sys
import time
import torch

from exllamav3.ext import exllamav3_ext as ext
from exllamav3.modules.quant.exl3_lib.quantize import get_temp_buffers


def cb_flags(cb: int):
    # v1.7.0 has three codebooks: 0 = 3INST, 1 = MCG, 2 = mul1
    return {0: (False, False), 1: (True, False), 2: (False, True)}[cb]


def make_test_cases():
    g = torch.Generator(device = "cpu").manual_seed(12345)
    cases = {}
    for bsz in (1, 17, 47, 48, 49, 188, 189, 564):
        cases[f"rand_b{bsz}"] = torch.randn((bsz, 256), generator = g, dtype = torch.float32)
    cases["zeros"] = torch.zeros((16, 256), dtype = torch.float32)
    cases["tied_const"] = torch.full((16, 256), 0.5, dtype = torch.float32)
    t = torch.tensor([0.0, 0.25, -0.25, 0.5, -0.5, 1.0, -1.0, 0.125] * 32, dtype = torch.float32)
    cases["tied_pattern"] = t.unsqueeze(0).repeat(16, 1)
    ext_t = torch.randn((16, 256), generator = g, dtype = torch.float32) * 10.0
    ext_t[0, :32] = 60000.0   # overflows half^2 -> H_INF (overflow safety check)
    ext_t[0, 32:64] = -60000.0
    ext_t[1, :] = 65000.0
    ext_t[2, :] = 10.0
    ext_t[3, :] = -10.0
    cases["extreme"] = ext_t
    return cases


ROW_L = 1024   # embedding rows: mul1 codebook only, one ring per row


def run_one(tiles_gpu, K, cb):
    mcg, mul1 = cb_flags(cb)
    out_w = torch.empty_like(tiles_gpu)
    out_i = torch.empty_like(tiles_gpu, dtype = torch.short)
    tc, te = get_temp_buffers(tiles_gpu.device, K, tiles_gpu.shape[1], cb)
    ext.quantize_tiles(tiles_gpu, out_w, out_i, tc, te, K, mcg, mul1)
    return out_w, out_i


def wava_wp_for_k(K: int) -> int:
    raw = (os.environ.get("EXL3_QT_WAVA") or "").strip()
    if not raw or raw == "0":
        return 0
    auto_map = {1.0: 80, 1.5: 80, 2.0: 96, 2.5: 96, 3.0: 96, 3.5: 96, 4.0: 96, 5.0: 96, 6.0: 96, 8.0: 64}
    if float(K) not in auto_map:
        return 0
    if raw == "auto":
        return auto_map[float(K)]
    try:
        v = int(raw, 10)
    except ValueError:
        return 0
    return min(256, max(16, v)) if v > 0 else 0


def approx_kernel(K):
    """Whether quantize_tiles is allowed to differ from the reference at this K (EXL3_QT_WAVA: K = 1..6, 8)"""
    return wava_wp_for_k(K) > 0


def tile_mse(x, w):
    return float((x - w).double().square().mean().item())


def _ring_ok(idx, K: int) -> bool:
    i = idx.to(torch.int32) & 0xFFFF
    mask = (1 << (16 - K)) - 1
    return bool(torch.equal(i >> K, torch.roll(i, 1, dims = 1) & mask))


def bench(device, results):
    g = torch.Generator(device = "cpu").manual_seed(999)
    print(f"\nBenchmarking quantize_tiles on {torch.cuda.get_device_name(device)} "
          f"(EXL3_QT_HYBRID={os.environ.get('EXL3_QT_HYBRID', '<default>')}, EXL3_QT_WAVA={os.environ.get('EXL3_QT_WAVA', '0')}):")
    for n in (2304, 4608):
        tiles = torch.randn((n, 256), generator = g, dtype = torch.float32).to(device)
        for cb, name in ((1, "mcg"), (2, "mul1")):
            for K in range(1, 9):
                for _ in range(3):
                    run_one(tiles, K, cb)
                torch.cuda.synchronize(device)
                times = []
                for _ in range(10):
                    e0 = torch.cuda.Event(enable_timing = True)
                    e1 = torch.cuda.Event(enable_timing = True)
                    e0.record()
                    w, _ = run_one(tiles, K, cb)
                    e1.record()
                    torch.cuda.synchronize(device)
                    times.append(e0.elapsed_time(e1))
                ms = statistics.median(times)
                mse = tile_mse(tiles, w)
                print(f"  n={n} {name} K={K}: {ms:.2f} ms ({n / (ms / 1000):.0f} tiles/s)  mse={mse:.6f}")
                results["bench"].append({"n": n, "cb": name, "K": K, "ms": ms, "tiles_per_s": n / (ms / 1000), "mse": mse})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices = ["save_ref", "verify", "bench"], required = True)
    ap.add_argument("--ref", required = True)
    ap.add_argument("--json", default = None, help = "write results (cases, timings) to this file")
    ap.add_argument("--wava-tol", type = float, default = 0.005,
                    help = "with EXL3_QT_WAVA set: max relative tile MSE increase vs the reference for K = 2..4")
    args = ap.parse_args()

    device = torch.device("cuda:0")
    print(f"Using ext from: {ext.__file__}")
    print(f"Device: {torch.cuda.get_device_name(device)}")
    results = {"device": torch.cuda.get_device_name(device), "ext": ext.__file__, "mode": args.mode,
               "env": {k: os.environ.get(k) for k in ("EXL3_QT_HYBRID", "EXL3_QT_WAVA", "EXL3_QT_OPTIMIZED")},
               "bench": [], "cases": []}

    if args.mode == "bench":
        bench(device, results)
    else:
        cases = make_test_cases()
        g = torch.Generator(device = "cpu").manual_seed(777)
        rows = torch.randn((16, ROW_L), generator = g, dtype = torch.float32)
        big = {n: torch.randn((n, 256), generator = g, dtype = torch.float32) for n in (2304, 4608)}

        def all_cases():
            for K in range(1, 9):
                for cb in range(3):
                    for name, x in cases.items():
                        yield (K, cb, name), x
            for K in range(1, 5):
                yield (K, 2, f"row{ROW_L}"), rows
            for n, x in big.items():
                for K in (2, 3, 4):
                    for cb in (1, 2):
                        yield (K, cb, f"rand_b{n}"), x

        if args.mode == "save_ref":
            ref = {}
            t0 = time.time()
            for key, x in all_cases():
                w, i = run_one(x.to(device), key[0], key[1])
                ref[key] = (w.cpu(), i.cpu())
            torch.save({"ref": ref}, args.ref)
            print(f"Saved {len(ref)} reference cases to {args.ref} in {time.time() - t0:.1f}s")
        else:
            ref = torch.load(args.ref, weights_only = True)["ref"]
            failures = 0
            checked = 0
            missing = []
            mse_deltas = []
            for key, x_cpu in all_cases():
                K, cb, name = key
                if key not in ref:
                    missing.append(key)
                    continue
                ref_w, ref_i = ref[key]
                w, i = run_one(x_cpu.to(device), K, cb)
                w_cpu, i_cpu = w.cpu(), i.cpu()
                # Rows 0-1 of "extreme" intentionally overflow half^2 to H_INF (checked for no crash only);
                # rows 2..15 (+-10.0 and rand * 10) are compared
                lo = 2 if name == "extreme" else 0
                if approx_kernel(K) and x_cpu.shape[1] == 256:
                    # Not bit-identical by design: finite output, closed tail-biting ring, and MSE within tolerance
                    finite_ok = bool(torch.isfinite(w_cpu[lo:]).all())
                    ring_ok = _ring_ok(i_cpu[lo:], K)
                    ok = finite_ok and ring_ok
                    delta = None
                    if name.startswith("rand_b") and x_cpu.shape[0] >= 188:   # smaller sets are noise
                        delta = tile_mse(x_cpu, w_cpu) / tile_mse(x_cpu, ref_w) - 1.0
                        mse_deltas.append(delta)
                        ok = ok and delta <= args.wava_tol
                    checked += 1
                    if not ok:
                        reason = f"finite={finite_ok} ring={ring_ok}" + (f" delta={delta:+.4f}" if delta is not None else "")
                        print(f"FAIL (wava) K={K} cb={cb} {name}: {reason}")
                        failures += 1
                    continue
                idx_diff = int((i_cpu[lo:] != ref_i[lo:]).sum().item())
                max_w_diff = float((w_cpu[lo:] - ref_w[lo:]).abs().max().item())
                checked += 1
                results["cases"].append({"K": K, "cb": cb, "name": name, "idx_diff": idx_diff, "max_w_diff": max_w_diff})
                if idx_diff != 0 or max_w_diff != 0.0:
                    print(f"FAIL K={K} cb={cb} {name}: idx_diff={idx_diff}, max_w_diff={max_w_diff}")
                    failures += 1
            results["checked"] = checked
            results["missing"] = len(missing)
            if missing:
                print(f"FAIL: {len(missing)} case(s) missing from reference (first: {missing[0]})")
                failures += len(missing)
            if checked == 0:
                print("FAIL: 0 cases checked")
                failures += 1
            print(f"Verified {checked} cases: {failures} failures ({len(missing)} missing)")
            if mse_deltas:
                print(f"WAVA tile MSE delta vs reference: mean {100 * sum(mse_deltas) / len(mse_deltas):+.3f}%, "
                      f"max {100 * max(mse_deltas):+.3f}%")
                results["wava_mse_delta_mean"] = sum(mse_deltas) / len(mse_deltas)
            results["failures"] = failures
            if failures:
                if args.json:
                    with open(args.json, "w") as f:
                        json.dump(results, f, indent = 1)
                sys.exit(1)
            bench(device, results)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(results, f, indent = 1)


if __name__ == "__main__":
    main()
