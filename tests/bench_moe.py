"""Consolidated MoE quantization benchmarks (single-host e2e timing and dual-Spark expert-parallel).

  PYTHONPATH=<tree> python tests/bench_moe.py e2e        --cfg mul1_scaled1 --mode exact --json out.json
  PYTHONPATH=<tree> python tests/bench_moe.py dual-spark --parts 2 --part 0 --json out0.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time


def problem_expert(e, H, I):
    import torch

    g = torch.Generator(device="cpu").manual_seed(1000 + e)
    gate = torch.randn((H, I), generator=g) * 0.05
    up = torch.randn((H, I), generator=g) * 0.05
    down = torch.randn((I, H), generator=g) * 0.05
    a = torch.randn((H, H // 8), generator=g) * 0.1
    Hin = a @ a.T + 0.5 * torch.eye(H)
    b = torch.randn((I, I // 8), generator=g) * 0.1
    Hdn = b @ b.T + 0.5 * torch.eye(I)
    return gate, up, down, Hin, Hdn


def make_hd(Hm, key, dev):
    import torch

    return {
        "H": Hm.to(dev),
        "first_key": key,
        "count": 100,
        "finalized": False,
        "num_total": 0,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "device": dev,
    }


def digest(tensors) -> str:
    import torch

    h = hashlib.sha256()
    for k in ("suh", "svh", "trellis"):
        h.update(tensors[k].cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def run_e2e(args) -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import quantize as Q
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch

    dev = torch.device("cuda:0")
    kgu = int(args.k_gu) if float(args.k_gu).is_integer() else args.k_gu
    kdn = int(args.k_dn) if float(args.k_dn).is_integer() else args.k_dn
    mul1 = args.cfg.startswith("mul1")
    mcg = args.cfg.startswith("mcg")
    scaled = args.cfg.endswith("scaled1")
    qa = {
        "apply_out_scales": True,
        "device_ratios": None,
        "mcg": mcg,
        "mul1": mul1,
        "scaled_hessian": scaled,
        "devices": [0],
    }
    if args.mode == "exact":
        qa.update(fast_g_scale=False, refit_rounds=2)
    elif args.mode == "fast_r1":
        qa.update(fast_g_scale=True, refit_rounds=1)
    elif args.mode == "fast_r2":
        qa.update(fast_g_scale=True, refit_rounds=2)

    w = [torch.randn((1024, 512), device=dev) * 0.05]
    quantize_exl3_batch(
        w,
        [make_hd(torch.eye(1024) * 0.5 + 0.1, "warm", dev)],
        [{**qa, "seed": 1, "K": kgu}],
    )
    torch.cuda.synchronize()

    es_all = list(range(args.experts))
    data = {e: problem_expert(e, args.H, args.I) for e in es_all}
    perrs = []
    t_total = 0.0
    with torch.inference_mode():
        for c0 in range(0, len(es_all), args.chunk):
            es = es_all[c0 : c0 + args.chunk]
            hd_in = {e: make_hd(data[e][3], f"e{e}.in", dev) for e in es}
            hd_dn = {e: make_hd(data[e][4], f"e{e}.dn", dev) for e in es}
            ws_gu = [data[e][i].to(dev) for e in es for i in (0, 1)]
            hds_gu = [hd_in[e] for e in es for _ in (0, 1)]
            qas_gu = [{**qa, "seed": 7 + e, "K": kgu} for e in es for _ in (0, 1)]
            ws_dn = [data[e][2].to(dev) for e in es]
            torch.cuda.synchronize()
            t0 = time.time()
            res = quantize_exl3_batch(ws_gu, hds_gu, qas_gu)
            perrs += [p for p, _ in res]
            res = quantize_exl3_batch(
                ws_dn,
                [hd_dn[e] for e in es],
                [{**qa, "seed": 7 + e, "K": kdn} for e in es],
            )
            perrs += [p for p, _ in res]
            torch.cuda.synchronize()
            t_total += time.time() - t0
    st = getattr(Q, "G_SCALE_STATS", None)
    out = {
        "cfg": args.cfg,
        "mode": args.mode,
        "k_gu": kgu,
        "k_dn": kdn,
        "secs": t_total,
        "mean_perr": sum(perrs) / len(perrs),
        "g_scale_fallbacks": None if st is None else f"{st['fallbacks']}/{st['searches']}",
    }
    print(json.dumps(out))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f)


def run_dual_spark(args) -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch

    dev = torch.device("cuda:0")
    mine = [e for e in range(args.experts) if e % args.parts == args.part]
    base_qa = {
        "apply_out_scales": True,
        "device_ratios": None,
        "mul1": True,
        "scaled_hessian": True,
        "devices": [0],
    }
    kgu = int(args.k_gu) if float(args.k_gu).is_integer() else args.k_gu
    kdn = int(args.k_dn) if float(args.k_dn).is_integer() else args.k_dn
    w = [torch.randn((1024, 512), device=dev) * 0.05]
    quantize_exl3_batch(
        w,
        [make_hd(torch.eye(1024) * 0.5 + 0.1, "warm", dev)],
        [{**base_qa, "seed": 1, "K": kgu}],
    )
    torch.cuda.synchronize()

    out = {}
    t0 = time.time()
    with torch.inference_mode():
        for c0 in range(0, len(mine), args.chunk):
            es = mine[c0 : c0 + args.chunk]
            data = {e: problem_expert(e, args.H, args.I) for e in es}
            hd_in = {e: make_hd(data[e][3], f"e{e}.in", dev) for e in es}
            hd_dn = {e: make_hd(data[e][4], f"e{e}.dn", dev) for e in es}
            ws, hds, qas, meta = [], [], [], []
            for e in es:
                for pj, idx in (("gate", 0), ("up", 1)):
                    ws.append(data[e][idx].to(dev))
                    hds.append(hd_in[e])
                    qas.append({**base_qa, "seed": 7 + e, "K": kgu})
                    meta.append((e, pj))
            res = quantize_exl3_batch(ws, hds, qas)
            for (e, pj), (perr, t) in zip(meta, res):
                out[f"{e}.{pj}"] = {"perr": perr, "sha": digest(t)}
            ws = [data[e][2].to(dev) for e in es]
            res = quantize_exl3_batch(
                ws,
                [hd_dn[e] for e in es],
                [{**base_qa, "seed": 7 + e, "K": kdn} for e in es],
            )
            for e, (perr, t) in zip(es, res):
                out[f"{e}.down"] = {"perr": perr, "sha": digest(t)}
    torch.cuda.synchronize()
    secs = time.time() - t0
    print(
        f"part {args.part}/{args.parts}: {len(mine)} experts in {secs:.1f}s, "
        f"mean proxy_err {sum(v['perr'] for v in out.values()) / len(out):.6f}"
    )
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"secs": secs, "experts": mine, "out": out}, f, indent=1)


def _add_common_moe_args(ap: argparse.ArgumentParser, default_experts: int) -> None:
    ap.add_argument("--experts", type=int, default=default_experts)
    ap.add_argument("--H", type=int, default=4096)
    ap.add_argument("--I", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=4)
    ap.add_argument("--k-gu", type=float, default=3)
    ap.add_argument("--k-dn", type=float, default=4)
    ap.add_argument("--json", default=None)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="MoE quantization benchmarks")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_e2e = sub.add_parser("e2e", help="Warmed-up end-to-end MoE-layer quantization timing")
    ap_e2e.add_argument("--cfg", required=True, choices=["mul1_scaled1", "mul1_scaled0", "mcg_scaled1"])
    ap_e2e.add_argument("--mode", required=True, choices=["base", "exact", "fast_r1", "fast_r2"])
    _add_common_moe_args(ap_e2e, default_experts=8)

    ap_ds = sub.add_parser("dual-spark", help="Expert-parallel MoE quantization slice for multi-host SHA parity")
    ap_ds.add_argument("--parts", type=int, default=2)
    ap_ds.add_argument("--part", type=int, default=0)
    _add_common_moe_args(ap_ds, default_experts=16)

    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "e2e":
        run_e2e(args)
    else:
        run_dual_spark(args)


if __name__ == "__main__":
    main()
