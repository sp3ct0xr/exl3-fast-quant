"""Consolidated CUDA kernel verification suite (refit_scales, readiness smoke/priors, frac kernels, had_l_128 & pack_trellis_frac).

  PYTHONPATH=<tree> python tests/verify_kernels.py refit    --mode {save_ref,verify} --ref ref_refit.pt
  PYTHONPATH=<tree> python tests/verify_kernels.py smoke    [--json out.json]
  PYTHONPATH=<tree> python tests/verify_kernels.py priors   [--json out.json]
  PYTHONPATH=<tree> python tests/verify_kernels.py frac     [--approx] [--json out.json]
  PYTHONPATH=<tree> python tests/verify_kernels.py pack-had
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time


# ---------------------------------------------------------------------------
# refit_scales parity & speed
# ---------------------------------------------------------------------------

def _refit_make(k: int, n: int, dev):
    import torch

    g = torch.Generator(device="cpu").manual_seed(k * 31 + n)
    W = torch.randn((k, n), generator=g) * 0.05
    Q = W + torch.randn((k, n), generator=g) * 0.05 * 0.3 * (1 + W.abs() * 5)
    a = torch.randn((k, k // 4), generator=g) * 0.1
    spread = torch.exp(torch.randn(k, generator=g) * 0.3)
    H = (a @ a.T + 0.5 * torch.eye(k)) * spread[:, None] * spread[None, :]
    su = torch.where(torch.randn(k, generator=g) > 0, 1.0, -1.0) * torch.exp(torch.randn(k, generator=g) * 0.1)
    sv = torch.where(torch.randn(n, generator=g) > 0, 1.0, -1.0) * torch.exp(torch.randn(n, generator=g) * 0.1)
    return [t.to(dev) for t in (W, Q, H, su, sv)]


def _refit_run(k: int, n: int, rounds: int, dev, reps: int = 3):
    import torch
    from exllamav3.modules.quant.exl3_lib.quantize import refit_scales

    W, Q0, H, su, sv = _refit_make(k, n, dev)
    out = None
    times = []
    for _ in range(reps + 1):
        Q = Q0.clone()
        torch.cuda.synchronize(dev)
        t0 = time.time()
        res = refit_scales(W, Q, H, su, sv, rounds=rounds, damping=0.025 / 1.025, report_before=False)
        torch.cuda.synchronize(dev)
        times.append(time.time() - t0)
        out = res
    _, su_f, sv_f, _, e_after = out
    return {
        "su": su_f.flatten().cpu(),
        "sv": sv_f.flatten().cpu(),
        "e_after": float(e_after),
        "ms": 1000 * min(times[1:]),
    }


def cmd_refit(args) -> None:
    import torch

    dev = torch.device("cuda:0")
    shapes = [(1024, 512), (2048, 1024), (4096, 2048)]
    results = {}
    for k, n in shapes:
        for rounds in (2, 1):
            results[(k, n, rounds)] = _refit_run(k, n, rounds, dev)
    if args.mode == "save_ref":
        torch.save(results, args.ref)
        for key, r in results.items():
            print(f"[base] k={key[0]} n={key[1]} rounds={key[2]}: {r['ms']:.1f} ms e_after={r['e_after']:.6f}")
        return
    ref = torch.load(args.ref, weights_only=False)
    for key, r in results.items():
        b = ref[key]
        d_su = float(((r["su"] - b["su"]).abs() / b["su"].abs()).max())
        d_sv = float(((r["sv"] - b["sv"]).abs() / b["sv"].abs()).max())
        d_e = abs(r["e_after"] - b["e_after"]) / b["e_after"]
        print(
            f"k={key[0]} n={key[1]} rounds={key[2]}: base {b['ms']:.1f} ms -> {r['ms']:.1f} ms "
            f"(x{b['ms'] / r['ms']:.2f}) | max rel diff su {d_su:.2e} sv {d_sv:.2e} "
            f"e_after {d_e:.2e} (e_after {b['e_after']:.6f} -> {r['e_after']:.6f})"
        )


# ---------------------------------------------------------------------------
# Pre-conversion readiness checks (smoke & priors)
# ---------------------------------------------------------------------------

_READINESS_KS = [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 6.0]


def _qa_for(K, cb=2, **kw):
    K = int(K) if float(K).is_integer() else K
    return {
        "apply_out_scales": True,
        "device_ratios": None,
        "mul1": cb == 2,
        "mcg": cb == 1,
        "scaled_hessian": True,
        "devices": [0],
        "K": K,
        "refit_rounds": 2,
        **kw,
    }


def _finite(t) -> bool:
    return bool(t.float().isfinite().all().item())


def _check_tensors(t, K, shape):
    tr = t["trellis"]
    ok = _finite(t["suh"]) and _finite(t["svh"]) and tr.shape == (shape[0] // 16, shape[1] // 16, int(16 * K))
    return ok, tuple(tr.shape)


def _import_moe_helpers():
    tests_dir = os.path.dirname(os.path.abspath(__file__))
    if tests_dir not in sys.path:
        sys.path.insert(0, tests_dir)
    from bench_moe import problem_expert, make_hd  # noqa: WPS433

    return problem_expert, make_hd


def cmd_smoke(args) -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import quantize as Q
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3, quantize_exl3_batch

    problem_expert, make_hd = _import_moe_helpers()
    dev = torch.device("cuda:0")
    H, I = 1024, 512
    data = {e: problem_expert(e, H, I) for e in range(4)}
    out = []
    for K in _READINESS_KS:
        qa = _qa_for(K)
        s0 = dict(Q.G_SCALE_STATS)
        row = {"K": K}
        with torch.inference_mode():
            w = data[0][0].to(dev)
            wq, perr, t = quantize_exl3(w, make_hd(data[0][3], "s.in", dev), {**qa, "seed": 3}, True)
            ok, shp = _check_tensors(t, K, tuple(w.shape))
            row["single"] = {"ok": ok and _finite(wq) and perr == perr and perr < 1.0, "perr": float(perr), "trellis": shp}

            es = [0, 1]
            hd_in = {e: make_hd(data[e][3], f"b{e}.in", dev) for e in es}
            hd_dn = {e: make_hd(data[e][4], f"b{e}.dn", dev) for e in es}
            ws = [data[e][i].to(dev) for e in es for i in (0, 1)]
            res = quantize_exl3_batch(ws, [hd_in[e] for e in es for _ in (0, 1)], [{**qa, "seed": 7 + e} for e in es for _ in (0, 1)])
            ok_b = all(_check_tensors(t_, K, (H, I))[0] and p == p and p < 1.0 for p, t_ in res)
            res2 = quantize_exl3_batch([data[e][2].to(dev) for e in es], [hd_dn[e] for e in es], [{**qa, "seed": 7 + e} for e in es])
            ok_b &= all(_check_tensors(t_, K, (I, H))[0] and p == p and p < 1.0 for p, t_ in res2)
            row["batch"] = {"ok": bool(ok_b), "perr": [float(p) for p, _ in res + res2]}
        row["g_scale"] = {
            "fallbacks": Q.G_SCALE_STATS["fallbacks"] - s0["fallbacks"],
            "searches": Q.G_SCALE_STATS["searches"] - s0["searches"],
        }
        row["ok"] = row["single"]["ok"] and row["batch"]["ok"]
        print(json.dumps(row), flush=True)
        out.append(row)

    payload = {
        "env": {k: os.environ.get(k) for k in ("EXL3_QT_WAVA", "EXL3_QT_HMNMX", "EXL3_QT_HYBRID")},
        "rows": out,
        "ok": all(r["ok"] for r in out),
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump(payload, f, indent=1)
    if not payload["ok"]:
        raise SystemExit(1)


def cmd_priors(args) -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import quantize as Q
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch

    problem_expert, make_hd = _import_moe_helpers()
    dev = torch.device("cuda:0")
    H, I = 1024, 512
    data = {e: problem_expert(e, H, I) for e in range(6)}
    cfgs = [
        (2, 1.5), (2, 2.5), (2, 3.5), (2, 6), (2, 7), (2, 8),
        (0, 6), (0, 7), (0, 8), (1, 6), (1, 7), (1, 8),
        (2, 2), (2, 3), (2, 4),
    ]
    out = []
    for variant in ("gaussian", "jitter"):
        g = torch.Generator(device="cpu").manual_seed(5)
        for cb, K in cfgs:
            row = {"variant": variant, "cb": cb, "K": K}
            for fast in (True, False):
                s0 = dict(Q.G_SCALE_STATS)
                perrs = []
                with torch.inference_mode():
                    for c0 in (0, 3):
                        es = [c0, c0 + 1, c0 + 2]
                        jit = (
                            [1.0 + 0.3 * (torch.rand(1, generator=g).item() - 0.5) for _ in range(9)]
                            if variant == "jitter"
                            else [1.0] * 9
                        )

                        def wt(e, i, j):
                            w = data[e][i].clone()
                            if variant == "jitter":
                                w = w * jit[j]
                                w = w + 0.02 * torch.randn(w.shape, generator=g) * (torch.rand(w.shape, generator=g) < 0.02)
                            return w.to(dev)

                        qa = _qa_for(K, cb, fast_g_scale=fast)
                        hd_in = {e: make_hd(data[e][3], f"p{e}.in", dev) for e in es}
                        hd_dn = {e: make_hd(data[e][4], f"p{e}.dn", dev) for e in es}
                        ws = [wt(e, i, 3 * k + i) for k, e in enumerate(es) for i in (0, 1)]
                        r = quantize_exl3_batch(ws, [hd_in[e] for e in es for _ in (0, 1)], [{**qa, "seed": 7 + e} for e in es for _ in (0, 1)])
                        perrs += [p for p, _ in r]
                        r = quantize_exl3_batch([wt(e, 2, 3 * k + 2) for k, e in enumerate(es)], [hd_dn[e] for e in es], [{**qa, "seed": 7 + e} for e in es])
                        perrs += [p for p, _ in r]
                key = "fast" if fast else "full"
                row[key] = {"mean_perr": sum(perrs) / len(perrs)}
                if fast:
                    row["fallbacks"] = Q.G_SCALE_STATS["fallbacks"] - s0["fallbacks"]
                    row["searches"] = Q.G_SCALE_STATS["searches"] - s0["searches"]
            row["delta_pct"] = 100 * (row["fast"]["mean_perr"] / row["full"]["mean_perr"] - 1)
            print(json.dumps(row), flush=True)
            out.append(row)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"rows": out}, f, indent=1)


# ---------------------------------------------------------------------------
# Half-integer-rate quantize_tiles_frac checks
# ---------------------------------------------------------------------------

def _frac_q(x, K):
    from exllamav3.modules.quant.exl3_lib import quantize as Q

    return Q.quantize_tiles(x, {"K": K, "mul1": True})


def _frac_upstream(x, K):
    old = os.environ.get("EXL3_QT_HYBRID")
    os.environ["EXL3_QT_HYBRID"] = "0"
    try:
        return _frac_q(x, K)
    finally:
        if old is None:
            del os.environ["EXL3_QT_HYBRID"]
        else:
            os.environ["EXL3_QT_HYBRID"] = old


def _frac_ring_ok(idx, K) -> bool:
    import torch

    ka = int(K)
    i = idx.to(torch.int32) & 0xFFFF
    for pos in range(256):
        d = ka + (pos & 1)
        a = i[:, pos] >> d
        p = i[:, (pos - 1) % 256] & ((1 << (16 - d)) - 1)
        if not torch.equal(a, p):
            return False
    return True


def cmd_frac(args) -> None:
    import torch
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib import quantize as Q

    dev = torch.device("cuda:0")
    res = {"env": {k: os.environ.get(k) for k in ("EXL3_QT_HYBRID", "EXL3_QT_WAVA", "EXL3_QT_HMNMX")}, "checks": []}
    fails = 0

    def rec(name, ok, info=""):
        nonlocal fails
        res["checks"].append({"name": name, "ok": bool(ok), "info": info})
        if not ok:
            fails += 1
            print("FAIL", name, info)

    with torch.inference_mode():
        for K in (1.5, 2.5, 3.5):
            g = torch.Generator(device="cpu").manual_seed(int(K * 10))
            for n in (1, 17, 48, 49, 128, 131, 260, 2304):
                x = (torch.randn((n, 256), generator=g) * 1.1).to(dev)
                y1, i1 = _frac_q(x, K)
                y0, i0 = _frac_upstream(x, K)
                if not args.approx:
                    rec(
                        f"exact K={K} n={n}",
                        torch.equal(i0, i1) and torch.equal(y0, y1),
                        f"idx_diff={(i0 != i1).sum().item()}",
                    )
                else:
                    rec(f"ring K={K} n={n}", _frac_ring_ok(i1, K) and torch.isfinite(y1).all().item())
            x = torch.zeros((6, 256), device=dev)
            x[1] = 0.5
            x[2] = torch.linspace(-4, 4, 256, device=dev)
            x[3, ::2] = 1.0
            x[3, 1::2] = -1.0
            x[4] = torch.randn(256, device=dev) * 10
            x[5] = 2
            y1, i1 = _frac_q(x, K)
            y0, i0 = _frac_upstream(x, K)
            if not args.approx:
                rec(f"exact adversarial K={K}", torch.equal(i0, i1) and torch.equal(y0, y1))
            else:
                rec(f"ring adversarial K={K}", _frac_ring_ok(i1, K))
            x = torch.randn((512, 256), device=dev)
            y1, i1 = _frac_q(x, K)
            y0, i0 = _frac_upstream(x, K)
            m1, m0 = (y1 - x).square().mean().item(), (y0 - x).square().mean().item()
            res[f"mse_K{K}"] = {"hybrid": m1, "upstream": m0, "delta_pct": 100 * (m1 / m0 - 1)}
            if args.approx:
                rec(f"mse K={K}", m1 < 1.01 * m0, f"{100 * (m1 / m0 - 1):+.3f}%")
                continue
            rec(f"ring K={K}", _frac_ring_ok(i1, K))
            ideal_y, ideal_i = y0[:64].contiguous(), i0[:64]
            y2, i2 = _frac_q(ideal_y, K)
            rec(f"ideal codewords K={K}", torch.equal(y2, ideal_y), f"idx_equal={torch.equal(i2, ideal_i)}")
            xb = (torch.randn((260, 256), generator=g) * 1.2).to(dev)
            xb[0] = 0
            xb[1] = 2
            yb, ib = _frac_q(xb, K)
            ok = True
            for lo, hi in ((0, 3), (127, 130), (255, 260)):
                ys, is_ = _frac_q(xb[lo:hi], K)
                ok &= torch.equal(is_, ib[lo:hi]) and torch.equal(ys, yb[lo:hi])
            rec(f"batch independence K={K}", ok)

        if not args.approx:
            x = torch.randn((2, 256), device=dev)
            y = torch.empty_like(x)
            i = torch.empty_like(x, dtype=torch.short)
            costs, edges = Q.get_temp_buffers_frac(dev, 2)

            def raises(fn, match=None):
                try:
                    fn()
                except RuntimeError as e:
                    return match is None or match in str(e)
                return False

            rec("reject mask", raises(lambda: ext.quantize_tiles_frac(x, y, i, costs, edges, 2, 0x5555), "no instance"))
            rec("reject KA=4", raises(lambda: ext.quantize_tiles_frac(x, y, i, costs, edges, 4, 0xAAAA), "no instance"))
            x160 = torch.randn((2, 160), device=dev)
            rec(
                "reject length",
                raises(
                    lambda: ext.quantize_tiles_frac(
                        x160, torch.empty_like(x160), torch.empty_like(x160, dtype=torch.short), costs, edges, 2, 0xAAAA
                    ),
                    "tile length",
                ),
            )
            rec("reject fp16 input", raises(lambda: ext.quantize_tiles_frac(x.half(), y, i, costs, edges, 2, 0xAAAA)))
            rec("reject int32 idx", raises(lambda: ext.quantize_tiles_frac(x, y, i.int(), costs, edges, 2, 0xAAAA)))
            rec(
                "reject cpu input",
                raises(
                    lambda: ext.quantize_tiles_frac(x.cpu(), y.cpu(), i.cpu(), costs.cpu(), edges.cpu(), 2, 0xAAAA),
                    "CUDA",
                ),
            )
            xe = torch.empty((0, 256), device=dev)
            ext.quantize_tiles_frac(xe, torch.empty_like(xe), torch.empty_like(xe, dtype=torch.short), costs, edges, 1, 0xAAAA)
            rec("empty batch", True)
            xs = torch.randn((50, 256), device=dev)
            ys, is_ = _frac_q(xs, 2.5)
            c2 = torch.zeros((128, 2, 65536 >> 2), dtype=torch.half, device=dev)
            e2 = torch.zeros((128, 256, 65536 >> 2), dtype=torch.short, device=dev)
            y3, i3 = torch.empty_like(xs), torch.empty_like(xs, dtype=torch.short)
            ext.quantize_tiles_frac(xs, y3, i3, c2, e2, 2, 0xAAAA)
            rec("upstream-layout scratch", torch.equal(i3, is_) and torch.equal(y3, ys))
            x6 = torch.randn((200, 256), device=dev)
            y_ref, i_ref = Q.quantize_tiles(x6, {"K": 6, "mul1": True})
            optimized, wave = ext.quantize_tiles_scratch(0, 6, False, True, 256)
            if optimized:
                small = max(1, min(int(wave), 7))
                hist = torch.empty((small, 256, 65536 >> 6), dtype=torch.uint8, device=dev)
                y6, i6 = torch.empty_like(x6), torch.empty_like(x6, dtype=torch.short)
                ext.quantize_tiles(x6, y6, i6, torch.empty((1,), dtype=torch.half, device=dev), hist, 6, False, True)
                rec("K=6 exact-size history", torch.equal(i6, i_ref) and torch.equal(y6, y_ref), f"wave={wave} used={small}")
            else:
                rec("K=6 exact-size history", True, "skipped (optimized=False)")

    res["failures"] = fails
    print(f"{len(res['checks'])} checks, {fails} failures")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(res, f, indent=1)
    raise SystemExit(1 if fails else 0)


# ---------------------------------------------------------------------------
# had_l_128, pack_trellis_frac, buffer cache & WAVA env checks
# ---------------------------------------------------------------------------

def _ref_pack_frac_cpu(unpacked, ka: int, mask: int):
    import numpy as np
    import torch

    rows, tiles_col, _ = unpacked.shape
    num_tiles = rows * tiles_col
    flat = unpacked.cpu().reshape(num_tiles, 256).to(torch.int64)
    extra = bin(mask & 0xFFFF).count("1")
    bpb = 16 * ka + extra
    nw = bpb // 2
    out = torch.zeros((num_tiles, nw), dtype=torch.int64)
    pos = 0
    for i in range(256):
        d = ka + ((mask >> (i & 15)) & 1)
        v = flat[:, i] & ((1 << d) - 1)
        for b in range(d - 1, -1, -1):
            bit = (v >> b) & 1
            out[:, pos >> 5] |= bit << (31 - (pos & 31))
            pos += 1
    out_u32 = out.numpy().astype(np.uint32)
    out_i16 = out_u32.view(np.int16)
    return torch.from_numpy(out_i16.copy()).reshape(rows, tiles_col, bpb)


def _test_had_l_128() -> None:
    import torch
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib import quantize as Q
    from exllamav3.util.hadamard import get_hadamard_dt

    dev = torch.device("cuda:0")
    had = get_hadamard_dt(128, dev, torch.float32, 1.0 / (128.0 ** 0.5))
    g = torch.Generator(device="cpu").manual_seed(111)

    for rows, cols in ((128, 128), (4096, 2048), (2048, 4096), (256, 131), (4096, 154880)):
        x = (torch.randn((rows, cols), generator=g, dtype=torch.float32) * 0.1).to(dev)
        if cols <= 4096:
            ref = torch.matmul(had, x.view(rows // 128, 128, cols)).view(rows, cols)
        else:
            ref = torch.cat(
                [
                    torch.matmul(had, x[:, c0 : c0 + 8192].view(rows // 128, 128, -1)).view(rows, -1)
                    for c0 in range(0, cols, 8192)
                ],
                dim=1,
            )
        y = x.clone()
        Q.blockwise_preapply_had_l_(y, 128)
        diff = (y - ref).abs().max().item()
        assert diff < 2e-6, f"blockwise_preapply_had_l_ shape={(rows, cols)} max_diff={diff}"

        if rows <= 2048:
            z = x.clone()
            Q.preapply_had_l_(z, 128)
            diff_p = (z - ref).abs().max().item()
            assert diff_p < 2e-6, f"preapply_had_l_ shape={(rows, cols)} max_diff={diff_p}"
        del x, ref, y

    empty = torch.empty((0, 512), dtype=torch.float32, device=dev)
    Q.blockwise_preapply_had_l_(empty, 128)
    ext.had_l_128(empty)

    base = torch.randn((256, 256), dtype=torch.float32, device=dev)
    non_contig = base[:, ::2]
    assert not non_contig.is_contiguous()
    nc_ref = torch.matmul(had, non_contig.contiguous().view(2, 128, 128)).view(256, 128)
    Q.blockwise_preapply_had_l_(non_contig, 128)
    assert (non_contig - nc_ref).abs().max().item() < 2e-6

    prev = os.environ.get("EXL3_HAD_TORCH")
    os.environ["EXL3_HAD_TORCH"] = "1"
    try:
        x_fb = torch.randn((256, 131), dtype=torch.float32, device=dev)
        ref_fb = torch.matmul(had, x_fb.view(2, 128, 131)).view(256, 131)
        assert Q._had_l_128_cuda(x_fb, 128) is False
        Q.blockwise_preapply_had_l_(x_fb, 128)
        assert (x_fb - ref_fb).abs().max().item() < 2e-6
    finally:
        if prev is None:
            os.environ.pop("EXL3_HAD_TORCH", None)
        else:
            os.environ["EXL3_HAD_TORCH"] = prev

    for r, c in ((4096, 4096), (4096, 2048)):
        x = torch.randn((r, c), dtype=torch.float32, device=dev)
        for _ in range(5):
            Q.blockwise_preapply_had_l_(x, 128)
        torch.cuda.synchronize()
        ts = []
        for _ in range(15):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            Q.blockwise_preapply_had_l_(x, 128)
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        ts.sort()
        print(f"  had_l_128 ({r}, {c}): {ts[len(ts) // 2]:.4f} ms")
        del x
    try:
        from exllamav3.ext import exllamav3_ext as ext
        ext.had_l_128(torch.randn((128, 128)))
        raise AssertionError("had_l_128 accepted CPU tensor")
    except RuntimeError as e:
        assert "CUDA" in str(e), str(e)
    print("PASS had_l_128")


def _test_pack_trellis_frac() -> None:
    import torch
    from exllamav3.ext import exllamav3_ext as ext

    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(222)
    cases = [
        (1, 0xAAAA, 1), (1, 0xAAAA, 33), (1, 0xAAAA, 4096),
        (2, 0xAAAA, 1), (2, 0xAAAA, 33), (2, 0xAAAA, 4096),
        (3, 0xAAAA, 1), (3, 0xAAAA, 33), (3, 0xAAAA, 4096),
        (2, 0x00FF, 33), (3, 0x5555, 33), (7, 0xFFFF, 17),
        (2, 0xAAAA, 0),
    ]
    for ka, mask, nt in cases:
        extra = bin(mask & 0xFFFF).count("1")
        bpb = 16 * ka + extra
        unp = (
            torch.randint(0, 65536, (nt, 1, 256), generator=g, dtype=torch.int32).to(torch.int16).to(dev)
            if nt > 0
            else torch.empty((0, 1, 256), dtype=torch.int16, device=dev)
        )
        packed = torch.empty((nt, 1, bpb), dtype=torch.int16, device=dev)
        ext.pack_trellis_frac(packed, unp, ka, mask)
        ref = _ref_pack_frac_cpu(unp, ka, mask).to(dev)
        assert torch.equal(packed, ref), f"pack_trellis_frac mismatch ka={ka}, mask=0x{mask:04x}, nt={nt}"
        if nt > 0 and ka <= 3 and mask == 0xAAAA:
            rt = torch.empty_like(unp)
            ext.unpack_trellis_frac(rt, packed, ka, mask)
            flat_in = unp.cpu().view(nt, 256).to(torch.int32)
            flat_rt = rt.cpu().view(nt, 256).to(torch.int32)
            for i in range(256):
                d = ka + ((mask >> (i & 15)) & 1)
                bitm = (1 << d) - 1
                assert torch.equal(flat_in[:, i] & bitm, flat_rt[:, i] & bitm), f"roundtrip mismatch pos={i}"

    for ka in (1, 2, 3):
        bpb = 16 * ka + 8
        unp = torch.randint(0, 65536, (256, 256, 256), generator=g, dtype=torch.int32).to(torch.int16).to(dev)
        packed = torch.empty((256, 256, bpb), dtype=torch.int16, device=dev)
        for _ in range(3):
            ext.pack_trellis_frac(packed, unp, ka, 0xAAAA)
        torch.cuda.synchronize()
        ts = []
        for _ in range(15):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            ext.pack_trellis_frac(packed, unp, ka, 0xAAAA)
            e.record()
            e.synchronize()
            ts.append(s.elapsed_time(e))
        ts.sort()
        print(f"  pack_trellis_frac 65536 tiles KA={ka}: {ts[len(ts) // 2]:.4f} ms")
        del unp, packed
    print("PASS pack_trellis_frac")


def _test_get_temp_buffers_cache() -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import quantize as Q

    Q.get_temp_buffers.cache_clear()
    info0 = Q.get_temp_buffers.cache_info()
    assert info0.currsize == 0

    _ = Q.get_temp_buffers(0, 3, 256, 2)
    info1 = Q.get_temp_buffers.cache_info()
    assert info1.misses == 1 and info1.currsize == 1

    _ = Q.get_temp_buffers(torch.device("cuda:0"), 3, 256, 2)
    info2 = Q.get_temp_buffers.cache_info()
    assert info2.hits == 1

    prev = os.environ.get("EXL3_QT_OPTIMIZED")
    try:
        os.environ["EXL3_QT_OPTIMIZED"] = "1" if prev == "0" else "0"
        _ = Q.get_temp_buffers(0, 3, 256, 2)
        info3 = Q.get_temp_buffers.cache_info()
        assert info3.misses == 2 and info3.currsize == 2
    finally:
        if prev is None:
            os.environ.pop("EXL3_QT_OPTIMIZED", None)
        else:
            os.environ["EXL3_QT_OPTIMIZED"] = prev

    Q.get_temp_buffers.cache_clear()
    assert Q.get_temp_buffers.cache_info().currsize == 0
    print("PASS buffer_cache")


def _test_wava_env_parsing() -> None:
    script = "\n".join([
        "import torch",
        "from exllamav3.modules.quant.exl3_lib import quantize as Q",
        "t = torch.randn((32, 256), device='cuda:0')",
        "for k in (1, 2, 3, 4, 5, 6, 8): Q.quantize_tiles(t, {'K': k, 'mul1': True})",
        "for k in (1.5, 2.5, 3.5): Q.quantize_tiles_frac(t, {'K': k, 'mul1': True})",
        "torch.cuda.synchronize()",
    ])
    for val in ("auto", "64", "0", "badtoken"):
        env = dict(os.environ)
        env["EXL3_QT_WAVA"] = val
        subprocess.check_call([sys.executable, "-c", script], env=env)
    print("PASS wava_env")


def cmd_pack_had(_args) -> None:
    _test_had_l_128()
    _test_pack_trellis_frac()
    _test_get_temp_buffers_cache()
    _test_wava_env_parsing()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="CUDA kernel verification suites")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_refit = sub.add_parser("refit", help="refit_scales() Cholesky parity and speed")
    ap_refit.add_argument("--mode", choices=["save_ref", "verify"], required=True)
    ap_refit.add_argument("--ref", required=True)

    ap_smoke = sub.add_parser("smoke", help="K=1.5..6 finite & shape smoke check")
    ap_smoke.add_argument("--json", default=None)

    ap_priors = sub.add_parser("priors", help="Warm-start G_SCALE_PRIORS fallback & error check")
    ap_priors.add_argument("--json", default=None)

    ap_frac = sub.add_parser("frac", help="Half-integer quantize_tiles_frac checks")
    ap_frac.add_argument("--approx", action="store_true")
    ap_frac.add_argument("--json", default=None)

    sub.add_parser("pack-had", help="had_l_128, pack_trellis_frac, buffer cache & WAVA env checks")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    handlers = {
        "refit": cmd_refit,
        "smoke": cmd_smoke,
        "priors": cmd_priors,
        "frac": cmd_frac,
        "pack-had": cmd_pack_had,
    }
    handlers[args.cmd](args)


if __name__ == "__main__":
    main()
