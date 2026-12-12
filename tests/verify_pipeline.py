"""Consolidated CUDA pipeline verification suite (Plan 01 quick-wins + Plan 02 MoE calibration/SYRK).

  PYTHONPATH=<tree> python tests/verify_pipeline.py quick-wins --only all --bench
  PYTHONPATH=<tree> python tests/verify_pipeline.py moe-calib  --only all --bench
  PYTHONPATH=<tree> python tests/verify_pipeline.py all        --bench
"""

from __future__ import annotations

import argparse
import inspect
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import warnings


def _sample_sm_clock() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.sm", "--format=csv,noheader"],
            text=True,
            timeout=3,
        ).strip()
    except Exception:
        return "unknown"


def _read_meminfo_mb() -> dict[str, float]:
    out = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            for key in ("MemFree:", "Buffers:", "Cached:", "MemAvailable:"):
                if line.startswith(key):
                    out[key[:-1]] = round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    return out


# ---------------------------------------------------------------------------
# Plan 01: Quantize pipeline quick wins
# ---------------------------------------------------------------------------

def _qw_make_hd(Hm, key: str, dev, rotated: bool | None = None) -> dict:
    import torch

    hd = {
        "H": Hm.to(dev).float().clone(),
        "first_key": key,
        "count": 100,
        "finalized": False,
        "num_total": 0,
        "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
        "device": dev,
    }
    if rotated is not None:
        hd["rotated"] = rotated
    return hd


def _qw_test_env_defaults() -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import quantize as Q

    old_fg = os.environ.pop("EXL3_FAST_G_SCALE", None)
    old_rr = os.environ.pop("EXL3_REFIT_ROUNDS", None)
    try:
        for val, exp in (
            (None, False), ("", False), ("1", True), ("true", True), ("YES", True),
            ("0", False), ("false", False), ("No", False),
        ):
            if val is None:
                os.environ.pop("EXL3_FAST_G_SCALE", None)
            else:
                os.environ["EXL3_FAST_G_SCALE"] = val
            assert Q._default_fast_g_scale() is exp, f"{val!r} -> expected {exp}"
        for bad in ("maybe", "2"):
            os.environ["EXL3_FAST_G_SCALE"] = bad
            try:
                Q._default_fast_g_scale()
                raise AssertionError(f"Expected ValueError for {bad!r}")
            except ValueError:
                pass
        os.environ.pop("EXL3_FAST_G_SCALE", None)

        for val, exp in ((None, 2), ("", 2), ("0", 0), ("1", 1), ("3", 3)):
            if val is None:
                os.environ.pop("EXL3_REFIT_ROUNDS", None)
            else:
                os.environ["EXL3_REFIT_ROUNDS"] = val
            assert Q._default_refit_rounds() == exp, f"{val!r} -> expected {exp}"
        for bad in ("-1", "abc"):
            os.environ["EXL3_REFIT_ROUNDS"] = bad
            try:
                Q._default_refit_rounds()
                raise AssertionError(f"Expected ValueError for {bad!r}")
            except ValueError:
                pass

        dev = torch.device("cuda:0")
        samples = [torch.randn((64, 256), device=dev)]
        os.environ.pop("EXL3_FAST_G_SCALE", None)
        s0 = Q.G_SCALE_STATS["searches"]
        Q.g_scale_search_batch(samples, {"K": 3, "mul1": True, "mcg": False, "devices": [0]})
        assert Q.G_SCALE_STATS["searches"] == s0, "Default unset EXL3_FAST_G_SCALE should skip fast_g_scale search"
        os.environ["EXL3_FAST_G_SCALE"] = "0"
        Q.g_scale_search_batch(samples, {"K": 3, "mul1": True, "mcg": False, "devices": [0]})
        assert Q.G_SCALE_STATS["searches"] == s0, "EXL3_FAST_G_SCALE=0 should skip fast_g_scale search"
        Q.g_scale_search_batch(samples, {"K": 3, "mul1": True, "mcg": False, "devices": [0], "fast_g_scale": True})
        assert Q.G_SCALE_STATS["searches"] == s0 + 1, "Explicit fast_g_scale=True must override env"
        os.environ["EXL3_FAST_G_SCALE"] = "1"
        Q.g_scale_search_batch(samples, {"K": 3, "mul1": True, "mcg": False, "devices": [0]})
        assert Q.G_SCALE_STATS["searches"] == s0 + 2, "EXL3_FAST_G_SCALE=1 must enable fast_g_scale search"

        os.environ["EXL3_REFIT_ROUNDS"] = "0"
        g = torch.Generator(device="cpu").manual_seed(11)
        w = (torch.randn((256, 256), generator=g) * 0.05).to(dev)
        a = torch.randn((256, 64), generator=g) * 0.1
        Hm = a @ a.T + 0.5 * torch.eye(256)
        qa_env = {"apply_out_scales": True, "K": 3, "mul1": True, "scaled_hessian": True, "devices": [0], "seed": 5}
        _, e0, _ = Q.quantize_exl3(w.clone(), _qw_make_hd(Hm, "env0", dev), dict(qa_env), False)
        _, e2, _ = Q.quantize_exl3(w.clone(), _qw_make_hd(Hm, "env2", dev), {**qa_env, "refit_rounds": 2}, False)
        assert e2 <= e0 + 1e-7, f"Expected refit_rounds=2 ({e2}) <= refit_rounds=0 ({e0})"
        os.environ["EXL3_REFIT_ROUNDS"] = "2"
        _, e2_env, _ = Q.quantize_exl3(w.clone(), _qw_make_hd(Hm, "env2b", dev), dict(qa_env), False)
        assert abs(e2_env - e2) < 1e-7, f"EXL3_REFIT_ROUNDS=2 mismatch: {e2_env} vs {e2}"
    finally:
        if old_fg is None:
            os.environ.pop("EXL3_FAST_G_SCALE", None)
        else:
            os.environ["EXL3_FAST_G_SCALE"] = old_fg
        if old_rr is None:
            os.environ.pop("EXL3_REFIT_ROUNDS", None)
        else:
            os.environ["EXL3_REFIT_ROUNDS"] = old_rr
    print("PASS env")


def _qw_prorotated_ref_batch(ws, hds_raw, qas, dev):
    from exllamav3.modules.quant.exl3_lib import quantize as Q

    hds_rot = []
    for hd, qa in zip(hds_raw, qas):
        hd_c = _qw_make_hd(hd["H"].cpu(), hd["first_key"], dev, rotated=True)
        Hm = hd_c["H"] / hd_c["count"]
        dm = Hm.diagonal().mean().item()
        Hm.diagonal().add_(qa.get("sigma_reg", 0.025) * dm)
        hd_c["diag"] = Hm.diagonal().clone()
        gen = Q._make_gen(qa, dev)
        su = Q._random_signs(Hm.shape[0], dev, qa, gen).unsqueeze(1)
        hd_c["su"] = su
        Q._rotate_H_inplace(Hm, su)
        hd_c["H"] = Hm if Q.NO_SWAP else Hm.cpu()
        hd_c["L"] = None
        hd_c["finalized"] = True
        hd_c["q_fallback"] = False
        hds_rot.append(hd_c)
    return Q.quantize_exl3_batch([w.clone() for w in ws], hds_rot, [dict(q) for q in qas])


def _qw_test_unrot() -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import quantize as Q

    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(42)
    H_dim, I_dim = 512, 256
    a = torch.randn((H_dim, H_dim // 4), generator=g) * 0.1
    Hm_shared = a @ a.T + 0.5 * torch.eye(H_dim)
    ws = [(torch.randn((H_dim, I_dim), generator=g) * 0.05).to(dev) for _ in range(2)]
    qas = [
        {"apply_out_scales": True, "K": 3, "mul1": True, "scaled_hessian": True, "devices": [0], "seed": 7}
        for _ in range(2)
    ]

    orig_unrotate = Q.unrotate_H
    unrot_calls = [0]

    def wrapped_unrotate(H_rot, su_signs):
        unrot_calls[0] += 1
        return orig_unrotate(H_rot, su_signs)

    Q.unrotate_H = wrapped_unrotate
    try:
        hd_shared = _qw_make_hd(Hm_shared, "shared", dev)
        res_unrot = Q.quantize_exl3_batch([w.clone() for w in ws], [hd_shared, hd_shared], [dict(q) for q in qas])
        assert unrot_calls[0] == 0, f"Expected 0 unrotate_H calls, got {unrot_calls[0]}"
        assert hd_shared.get("rotated") is False, f"Expected rotated=False, got {hd_shared.get('rotated')}"

        b1 = torch.randn((H_dim, H_dim // 4), generator=g) * 0.1
        Hm_d = b1 @ b1.T + 0.5 * torch.eye(H_dim)
        hd_d0 = _qw_make_hd(Hm_shared, "d0", dev)
        hd_d1 = _qw_make_hd(Hm_d, "d1", dev)
        _ = Q.quantize_exl3_batch([w.clone() for w in ws], [hd_d0, hd_d1], [dict(q) for q in qas])
        assert unrot_calls[0] == 0, f"Expected 0 unrotate_H calls on distinct H, got {unrot_calls[0]}"

        hd_single = _qw_make_hd(Hm_shared, "single", dev)
        _, _, _ = Q.quantize_exl3(ws[0].clone(), hd_single, dict(qas[0]), True)
        assert unrot_calls[0] == 0, f"Expected 0 unrotate_H calls in quantize_exl3, got {unrot_calls[0]}"
        assert hd_single.get("rotated") is False
    finally:
        Q.unrotate_H = orig_unrotate

    Hm_rt = Hm_shared.to(dev) / 100
    Hm_rt.diagonal().add_(0.025 * Hm_rt.diagonal().mean().item())
    Hm_rt_snap = Hm_rt.clone()
    su_rt = Q._random_signs(H_dim, dev, qas[0], Q._make_gen(qas[0], dev)).unsqueeze(1)
    Q._rotate_H_inplace(Hm_rt, su_rt)
    h_rt_back = Q.unrotate_H(Hm_rt, su_rt)
    rt_err = (h_rt_back - Hm_rt_snap).abs().max().item()
    assert rt_err < 1e-6, f"H_orig Hadamard round-trip max err {rt_err} >= 1e-6"

    res_rot = _qw_prorotated_ref_batch(
        ws, [_qw_make_hd(Hm_shared, "r0", dev), _qw_make_hd(Hm_shared, "r1", dev)], qas, dev
    )
    for (perr_u, tu), (perr_r, tr) in zip(res_unrot, res_rot):
        rel_e = abs(perr_u - perr_r) / max(abs(perr_r), 1e-12)
        assert rel_e < 1e-3, f"proxy_err rel diff {rel_e} too high ({perr_u} vs {perr_r})"
        su_rel = ((tu["suh"] - tr["suh"]).abs() / tr["suh"].abs().clamp(min=1e-4)).max().item()
        sv_rel = ((tu["svh"] - tr["svh"]).abs() / tr["svh"].abs().clamp(min=1e-4)).max().item()
        assert su_rel < 2e-2 and sv_rel < 2e-2, f"Scale rel diffs su={su_rel}, sv={sv_rel}"
        match_rate = (tu["trellis"] == tr["trellis"]).float().mean().item()
        assert match_rate >= 0.90, f"Trellis match rate {match_rate:.4f} < 0.90"

    h_orig_snap = hd_shared["dev_cache"][("H_orig", 0)].clone()
    qa_unscaled = {"apply_out_scales": True, "K": 3, "mul1": True, "scaled_hessian": False, "devices": [0], "seed": 7}
    _, e_mixed, t_mixed = Q.quantize_exl3(ws[0].clone(), hd_shared, dict(qa_unscaled), False)
    assert hd_shared["L"] is not None, "Expected L factored when scaled_hessian=False follows True"
    assert hd_shared["L"].diagonal().abs().max().item() == 0.0, "L diagonal must be zero"
    assert hd_shared["rotated"] is True
    assert torch.equal(h_orig_snap, hd_shared["dev_cache"][("H_orig", 0)]), "dev_cache H_orig was mutated!"
    hd_fresh_unscaled = _qw_make_hd(Hm_shared, "fresh_u", dev)
    Q.finalize_capture_H(hd_fresh_unscaled, qa_unscaled, False)
    _, e_fresh, t_fresh = Q.quantize_exl3(ws[0].clone(), hd_fresh_unscaled, dict(qa_unscaled), False)
    assert abs(e_mixed - e_fresh) / max(e_fresh, 1e-12) < 1e-5
    assert torch.equal(t_mixed["trellis"], t_fresh["trellis"])

    hd_nr = _qw_make_hd(Hm_shared, "nr", dev)
    Q.finalize_capture_H(hd_nr, qas[0], False)
    h_nr_snap = hd_nr["H"].clone()
    _, e_nr_init, _ = Q.quantize_exl3(ws[0].clone(), hd_nr, {**qas[0], "no_refit": True}, False)
    assert hd_nr["rotated"] is False and torch.equal(h_nr_snap, hd_nr["H"])
    _, _, _ = Q.quantize_exl3(ws[0].clone(), hd_nr, dict(qas[0]), False, verbose=True)
    assert hd_nr["rotated"] is False and torch.equal(h_nr_snap, hd_nr["H"])
    _, e_nr_v, _ = Q.quantize_exl3(ws[0].clone(), hd_nr, {**qas[0], "no_refit": True}, False, verbose=True)
    assert hd_nr["rotated"] is False and torch.equal(h_nr_snap, hd_nr["H"])
    assert abs(e_nr_init - e_nr_v) < 1e-7
    res_b_nr = Q.quantize_exl3_batch([w.clone() for w in ws], [hd_nr, hd_nr], [{**q, "no_refit": True} for q in qas])
    assert hd_nr["rotated"] is False and torch.equal(h_nr_snap, hd_nr["H"])
    res_b_nr_rot = _qw_prorotated_ref_batch(
        ws, [_qw_make_hd(Hm_shared, "nr_r0", dev), _qw_make_hd(Hm_shared, "nr_r1", dev)], [{**q, "no_refit": True} for q in qas], dev
    )
    assert abs(res_b_nr[0][0] - res_b_nr_rot[0][0]) / max(res_b_nr_rot[0][0], 1e-12) < 1e-3

    hd_leg = _qw_make_hd(Hm_shared, "leg", dev, rotated=True)
    Hm_leg = hd_leg["H"] / hd_leg["count"]
    Hm_leg.diagonal().add_(0.025 * Hm_leg.diagonal().mean().item())
    su_leg = Q._random_signs(H_dim, dev, qas[0], Q._make_gen(qas[0], dev)).unsqueeze(1)
    Q._rotate_H_inplace(Hm_leg, su_leg)
    hd_leg["H"] = Hm_leg
    hd_leg["su"] = su_leg
    hd_leg["finalized"] = True
    hd_leg["q_fallback"] = False
    del hd_leg["rotated"]
    h_u = Q.original_H(hd_leg, dev)
    h_r = Q.rotated_H(hd_leg, dev)
    assert torch.equal(h_r, Hm_leg)
    assert (h_u - orig_unrotate(Hm_leg, su_leg)).abs().max().item() < 1e-6

    print("PASS unrot")


def _qw_test_micro() -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import quantize as Q

    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(99)
    x0 = torch.randn((512, 1024), generator=g, device="cpu").to(dev)
    x_fast = x0.clone()
    old_had = os.environ.pop("EXL3_HAD_TORCH", None)
    try:
        out_fast = Q.preapply_had_r_(x_fast, 128)
        assert out_fast is x_fast
        os.environ["EXL3_HAD_TORCH"] = "1"
        x_ref = x0.clone()
        Q.preapply_had_r_(x_ref, 128)
        os.environ.pop("EXL3_HAD_TORCH", None)
        max_diff = (x_fast - x_ref).abs().max().item()
        assert max_diff < 5e-6, f"preapply_had_r_ max_diff={max_diff}"

        assert not Q._had_r_128_cuda(torch.empty((0, 128), device=dev), 128)
        assert not Q._had_r_128_cuda(x0, 64)
        assert not Q._had_r_128_cuda(x0[:, ::2], 128)
        assert not Q._had_r_128_cuda(torch.randn((64, 192), device=dev), 128)

        x_64 = torch.randn((64, 192), generator=g).to(dev)
        out_64 = Q.preapply_had_r_(x_64.clone(), 64)
        had64 = Q.get_hadamard_dt(64, dev, torch.float, 1 / (64 ** 0.5))
        ref_64 = (x_64.reshape(-1, 64) @ had64).view(64, 192)
        assert (out_64 - ref_64).abs().max().item() < 2e-6
    finally:
        if old_had is None:
            os.environ.pop("EXL3_HAD_TORCH", None)
        else:
            os.environ["EXL3_HAD_TORCH"] = old_had

    st = Q._WeightStager(dev)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        w_cpu = (torch.randn((256, 256), generator=g) * 0.05).to(dt)
        st.prefetch(0, w_cpu)
        raw = st.get_raw(0, w_cpu)
        assert raw.dtype == dt, f"Expected raw dtype {dt}, got {raw.dtype}"
        w_f, orig = Q._orig_for_refit(raw)
        assert w_f.dtype == torch.float32 and orig.dtype == dt
        w_f.add_(1.0)
        assert torch.allclose(orig.float(), w_cpu.to(dev).float()), "Mutating work weight altered orig!"

    H_dim, I_dim = 256, 256
    a = torch.randn((H_dim, H_dim // 4), generator=g) * 0.1
    Hm = a @ a.T + 0.5 * torch.eye(H_dim)
    for dt in (torch.bfloat16, torch.float16):
        w_dt = (torch.randn((H_dim, I_dim), generator=g) * 0.05).to(dt)
        hd1 = _qw_make_hd(Hm, f"dt_{dt}", dev)
        hd2 = _qw_make_hd(Hm, f"dt_f_{dt}", dev)
        qa = {"apply_out_scales": True, "K": 3, "mul1": True, "scaled_hessian": True, "devices": [0], "seed": 3}
        r_dt = Q.quantize_exl3_batch([w_dt], [hd1], [dict(qa)])[0]
        r_fp = Q.quantize_exl3_batch([w_dt.float()], [hd2], [dict(qa)])[0]
        assert abs(r_dt[0] - r_fp[0]) / max(r_fp[0], 1e-12) < 1e-5
        assert torch.equal(r_dt[1]["trellis"], r_fp[1]["trellis"])

    print("PASS micro")


def _qw_test_wide_refit(bench: bool = False) -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import quantize as Q

    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(123)
    k, n = 512, 2560
    W0 = torch.randn((k, n), generator=g) * 0.05
    Q0 = W0 + torch.randn((k, n), generator=g) * 0.05 * 0.25
    a = torch.randn((k, k // 4), generator=g) * 0.1
    H = (a @ a.T + 0.5 * torch.eye(k)).to(dev)
    su = torch.ones((k, 1), device=dev)
    sv = torch.ones((1, n), device=dev)

    for dt in (torch.float32, torch.bfloat16, torch.float16):
        for w_on_dev in (True, False):
            W_in = W0.to(dt)
            if w_on_dev:
                W_in = W_in.to(dev)
            for damp in (0.025 / 1.025, 0.0):
                for rounds in (2, 1):
                    for rep_b in (True, False):
                        _, su_r, sv_r, eb_r, ea_r = Q.refit_scales(
                            W_in, Q0.to(dev).clone(), H, su, sv, rounds=rounds, chunk=W_in.shape[1], damping=damp, report_before=rep_b
                        )
                        _, su_w, sv_w, eb_w, ea_w = Q.refit_scales(
                            W_in, Q0.to(dev).clone(), H, su, sv, rounds=rounds, chunk=512, damping=damp, report_before=rep_b
                        )
                        d_su = ((su_w - su_r).abs() / su_r.abs()).max().item()
                        d_sv = ((sv_w - sv_r).abs() / sv_r.abs()).max().item()
                        d_ea = abs(ea_w - ea_r) / max(abs(ea_r), 1e-12)
                        assert d_su < 2e-5 and d_sv < 2e-5 and d_ea < 1e-6, (
                            f"dt={dt} dev={w_on_dev} damp={damp} r={rounds}: su={d_su} sv={d_sv} ea={d_ea}"
                        )
                        if rep_b:
                            d_eb = abs(eb_w - eb_r) / max(abs(eb_r), 1e-12)
                            assert d_eb < 1e-6, f"e_before diff {d_eb}"

    _, su_r, _, _, ea_r = Q.refit_scales(
        W0.to(dev), Q0.to(dev).clone(), H, su, sv, rounds=2, chunk=W0.shape[1], damping=0.025 / 1.025, report_before=True
    )
    orig_mem = torch.cuda.mem_get_info
    torch.cuda.mem_get_info = lambda d=None: (1024, 1024)
    try:
        _, su_c, _, _, _ = Q.refit_scales(
            W0.bfloat16().to(dev), Q0.to(dev).clone(), H, su, sv, rounds=2, chunk=512, damping=0.025 / 1.025, report_before=True
        )
    finally:
        torch.cuda.mem_get_info = orig_mem
    assert ((su_c - su_r).abs() / su_r.abs()).max().item() < 2e-3
    _, su_c2, _, _, _ = Q.refit_scales(
        W0.to(dev), Q0.to(dev).clone(), H, su, sv, rounds=2, chunk=512, damping=0.025 / 1.025, report_before=True
    )
    assert ((su_c2 - su_r).abs() / su_r.abs()).max().item() < 2e-5

    orig_empty = torch.empty
    raised = [False]

    def oom_once(*args, **kwargs):
        shape = args[0] if args else kwargs.get("size")
        if not raised[0] and shape == (k, n) and kwargs.get("device") == dev:
            raised[0] = True
            raise torch.OutOfMemoryError("simulated MemAvailable/MemFree fragmentation OOM")
        return orig_empty(*args, **kwargs)

    torch.empty = oom_once
    try:
        _, su_oom, _, _, ea_oom = Q.refit_scales(
            W0.to(dev), Q0.to(dev).clone(), H, su, sv, rounds=2, chunk=512, damping=0.025 / 1.025, report_before=False
        )
    finally:
        torch.empty = orig_empty
    assert raised[0], "Simulated OOM trigger never fired (was GPU HW_buf not attempted?)"
    assert ((su_oom - su_r).abs() / su_r.abs()).max().item() < 2e-5
    assert abs(ea_oom - ea_r) / max(abs(ea_r), 1e-12) < 1e-6

    orig_chol = torch.linalg.cholesky_ex
    chol_calls = [0]

    def bad_chol(A, *args, **kwargs):
        L_c, info = orig_chol(A, *args, **kwargs)
        chol_calls[0] += 1
        return L_c, torch.ones_like(info)

    torch.linalg.cholesky_ex = bad_chol
    try:
        _, su_fb, _, _, ea_fb = Q.refit_scales(
            W0.to(dev), Q0.to(dev).clone(), H, su, sv, rounds=2, chunk=512, damping=0.025 / 1.025, report_before=False
        )
    finally:
        torch.linalg.cholesky_ex = orig_chol
    assert chol_calls[0] > 0, "bad_chol never called"
    assert ((su_fb - su_r).abs() / su_r.abs()).max().item() < 2e-5
    assert abs(ea_fb - ea_r) / max(abs(ea_r), 1e-12) < 1e-6

    print("PASS wide_refit")

    if bench:
        kw, nw = 4096, 154880
        gb = torch.Generator(device="cpu").manual_seed(123)
        Wb = (torch.randn((kw, nw), generator=gb) * 0.05).bfloat16().to(dev)
        Qb = Wb.float() + (torch.randn((kw, nw), generator=gb) * 0.01).to(dev)
        aw = torch.randn((kw, 512), generator=gb) * 0.1
        Hw = (aw @ aw.T + 0.5 * torch.eye(kw)).to(dev)
        suw = torch.ones((kw, 1), device=dev)
        svw = torch.ones((1, nw), device=dev)
        Q.refit_scales(Wb, Qb.clone(), Hw, suw, svw, rounds=2, chunk=16384, damping=0.025 / 1.025, report_before=True)
        torch.cuda.synchronize(dev)

        times_gpu = []
        for _ in range(3):
            qt = Qb.clone()
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            _, _, _, _, ea_g = Q.refit_scales(
                Wb, qt, Hw, suw, svw, rounds=2, chunk=16384, damping=0.025 / 1.025, report_before=True
            )
            torch.cuda.synchronize(dev)
            times_gpu.append((time.perf_counter() - t0) * 1000.0)
            del qt

        clk = _sample_sm_clock()
        mem = _read_meminfo_mb()
        print(
            f"BENCH wide_refit [4096, 154880] r=2 chunk=16384 GPU HW_buf: "
            f"median={sorted(times_gpu)[1]:.1f} ms (runs={[round(x, 1) for x in times_gpu]}) "
            f"ea={ea_g:.6f} sm_clk={clk} mem_mb={mem}"
        )

        orig_mem = torch.cuda.mem_get_info
        torch.cuda.mem_get_info = lambda d=None: (1024, 1024)
        try:
            times_cpu = []
            for _ in range(2):
                qt = Qb.clone()
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                _, _, _, _, ea_c = Q.refit_scales(
                    Wb, qt, Hw, suw, svw, rounds=2, chunk=16384, damping=0.025 / 1.025, report_before=True
                )
                torch.cuda.synchronize(dev)
                times_cpu.append((time.perf_counter() - t0) * 1000.0)
                del qt
            print(
                f"BENCH wide_refit [4096, 154880] r=2 chunk=16384 CPU fallback: "
                f"min={min(times_cpu):.1f} ms (runs={[round(x, 1) for x in times_cpu]}) ea={ea_c:.6f}"
            )
        finally:
            torch.cuda.mem_get_info = orig_mem


def _qw_test_cache_clear() -> None:
    from exllamav3.modules.quant.exl3_lib import quantize as Q
    from exllamav3.conversion import convert_model as cm

    _ = Q.get_temp_buffers_frac(0, 2)
    assert hasattr(Q.get_temp_buffers_frac, "cache_info"), "get_temp_buffers_frac missing cache_info"
    assert hasattr(Q.get_temp_buffers_frac, "cache_clear"), "get_temp_buffers_frac missing cache_clear"
    assert Q.get_temp_buffers_frac.cache_info().currsize >= 1
    Q.get_temp_buffers_frac.cache_clear()
    assert Q.get_temp_buffers_frac.cache_info().currsize == 0

    src = inspect.getsource(cm)
    assert "get_temp_buffers_frac.cache_clear()" in src, "convert_model.py missing get_temp_buffers_frac.cache_clear()"
    print("PASS cache_clear")


# ---------------------------------------------------------------------------
# Plan 02: MoE calibration & packed Hessian SYRK
# ---------------------------------------------------------------------------

class _DummyInner:
    def __init__(self, w):
        self._w = w

    def get_weight_tensor(self):
        return self._w


def _make_mock_linear_cls():
    import torch
    from exllamav3.modules.linear import Linear

    class _MockLinear:
        def __init__(self, key: str, qmap: str, in_features: int, out_features: int, device, w=None):
            self.key = key
            self.qmap = qmap
            self.in_features = in_features
            self.out_features = out_features
            self.device = device
            if w is None:
                g = torch.Generator(device="cpu").manual_seed(abs(hash(key)) % (2**31))
                w = (torch.randn((in_features, out_features), generator=g, dtype=torch.half) * 0.05).to(device)
            self.w = w
            self.inner = _DummyInner(w)

        init_H_data = Linear.init_H_data
        capture_H = Linear.capture_H

        def forward(self, x, params: dict):
            if self.qmap and "capture" in params:
                pass_qmaps = params.get("capture_qmaps")
                if pass_qmaps is None or self.qmap in pass_qmaps:
                    self.capture_H(x, params)
            return x @ self.w

    return _MockLinear


def _mc_res_count(hd: dict):
    from exllamav3.modules.quant.exl3_lib import hessian_packed as HP

    if hasattr(HP, "resolve_H_count"):
        return HP.resolve_H_count(hd)
    return hd["count"]


def _mc_test_shared_qmap_counts_once() -> None:
    import torch
    from exllamav3.ext import exllamav3_ext as ext

    MockLinear = _make_mock_linear_cls()
    dev = torch.device("cuda:0")
    linears = [MockLinear(f"e{i}.gate", "mlp.gate_up", 512, 64, dev) for i in range(8)]
    x = torch.randn((2048, 512), dtype=torch.half, device=dev)
    x[10, 5] = float("nan")
    x[20, 7] = float("inf")
    x[30, 9] = float("-inf")

    orig_count = ext.count_inf_nan
    calls = [0]

    def wrapped_count(t, buf):
        calls[0] += 1
        return orig_count(t, buf)

    ext.count_inf_nan = wrapped_count
    try:
        params = {"capture": {}}
        for lin in linears:
            lin.capture_H(x, params)
    finally:
        ext.count_inf_nan = orig_count

    hd = params["capture"]["mlp.gate_up"]
    assert calls[0] == 1, f"Expected 1 count_inf_nan call, got {calls[0]}"
    assert hd["num_total"] == 2048 * 512, f"num_total inflated: {hd['num_total']}"
    assert hd["inf_nan"].tolist() == [2, 1], f"inf_nan inflated: {hd['inf_nan'].tolist()}"
    assert _mc_res_count(hd) == 2045, f"count mismatch: {_mc_res_count(hd)}"
    print("PASS inf_nan")


def _mc_test_masked_accumulate_and_zero_sync() -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import hessian_packed as HP
    from exllamav3.modules.quant.exl3_lib import quantize as Q
    from exllamav3.conversion import convert_model as CM
    from exllamav3.conversion import moe_affinity as MA

    MockLinear = _make_mock_linear_cls()
    dev = torch.device("cuda:0")
    lin = MockLinear("e0.down", "mlp.e0.down", 512, 64, dev)

    w_params = {"capture": {}}
    x_warm = torch.randn((256, 512), dtype=torch.half, device=dev)
    lin.capture_H(x_warm, w_params)
    w_params["capture_row_w"] = torch.ones((256,), dtype=torch.float, device=dev)
    lin.capture_H(x_warm, w_params)
    torch.cuda.synchronize(dev)

    g = torch.Generator(device="cpu").manual_seed(77)
    x_fin = (torch.randn((2048, 512), generator=g, dtype=torch.half) * 0.25).to(dev)
    x_mix = x_fin.clone()
    x_mix[3, 0] = float("nan")
    x_mix[17, 10] = float("inf")
    x_mix[65, 20] = float("-inf")
    x_mix[512, 300] = float("nan")
    x_mix[1999, 511] = float("inf")
    x_all_nan = torch.full((256, 512), float("nan"), dtype=torch.half, device=dev)

    rw = torch.zeros((2048,), dtype=torch.float, device=dev)
    rw[::4] = torch.linspace(0.1, 2.0, 512, device=dev)
    rw[12] = float("nan")

    lin_fin = MockLinear("f0", "f0", 512, 64, dev)
    lin_mix = MockLinear("m0", "m0", 512, 64, dev)
    lin_nan = MockLinear("n0", "n0", 512, 64, dev)
    lin_aff = MockLinear("a0", "a0", 512, 64, dev)
    lin_sh1 = MockLinear("s0", "s_merge", 512, 64, dev)

    p_fin, p_mix, p_nan = {"capture": {}}, {"capture": {}}, {"capture": {}}
    p_aff = {"capture": {}, "capture_row_w": rw}
    p_sh1 = {"capture": {}}

    torch.cuda.synchronize(dev)
    torch.cuda.set_sync_debug_mode("error")
    try:
        lin_fin.capture_H(x_fin, p_fin)
        lin_mix.capture_H(x_mix, p_mix)
        lin_nan.capture_H(x_all_nan, p_nan)
        lin_aff.capture_H(x_mix, p_aff)
        lin_sh1.capture_H(x_mix, p_sh1)

        legacy_hd = {
            "H": p_fin["capture"]["f0"]["H"].clone(),
            "packed": True,
            "n": 512,
            "first_key": "s0",
            "count": 2048,
            "finalized": False,
            "num_total": 2048 * 512,
            "inf_nan": torch.zeros(2, dtype=torch.long, device=dev),
            "device": dev,
        }
        CM.merge_capture(p_sh1["capture"], {"s_merge": legacy_hd})
    finally:
        torch.cuda.set_sync_debug_mode("default")

    torch.cuda.synchronize(dev)

    hd_mix = p_mix["capture"]["m0"]
    assert _mc_res_count(hd_mix) == 2043
    assert _mc_res_count(hd_mix) == 2043
    H_mix = HP.unpack(hd_mix["H"], 512)
    assert torch.isfinite(H_mix).all()
    fin_mask = torch.isfinite(x_mix).all(dim=1)
    ref_mix = (x_mix[fin_mask].double().T @ x_mix[fin_mask].double()).float()
    assert torch.allclose(H_mix, ref_mix, rtol=1e-4, atol=1e-3), f"max diff {(H_mix - ref_mix).abs().max().item()}"

    hd_aff = p_aff["capture"]["a0"]
    rw_valid = torch.where(fin_mask & torch.isfinite(rw), rw.clamp_min(0), 0.0)
    ref_aff = (
        (x_mix[rw_valid > 0].double() * rw_valid[rw_valid > 0].double().sqrt().unsqueeze(1)).T
        @ (x_mix[rw_valid > 0].double() * rw_valid[rw_valid > 0].double().sqrt().unsqueeze(1))
    ).float()
    H_aff = HP.unpack(hd_aff["H_aff"], 512)
    assert torch.isfinite(H_aff).all()
    assert torch.allclose(H_aff, ref_aff, rtol=1e-3, atol=1e-2)

    hd_nan = p_nan["capture"]["n0"]
    qa = {"K": 3, "mul1": True, "scaled_hessian": True, "devices": [0], "seed": 5}
    q_fb, _, _, _, _ = Q.finalize_capture_H(hd_nan, qa, False)
    assert q_fb is True and hd_nan["count"] == 0

    assert _mc_res_count(p_sh1["capture"]["s_merge"]) == 2043 + 2048

    lin_cd = MockLinear("cd", "cd", 512, 64, dev)
    p_cd = {"capture": {}, "capture_row_w": rw}
    lin_cd.capture_H(x_fin, p_cd)
    hd_cd = p_cd["capture"]["cd"]
    assert MA.combine_down({"cd": hd_cd}, 0.05) == 1
    assert isinstance(hd_cd["count"], float) and _mc_res_count(hd_cd) == hd_cd["count"]

    lin_sp = MockLinear("sp", "sp", 512, 64, dev)
    p_sp = {"capture": {}}
    lin_sp.capture_H(x_fin, p_sp)
    with tempfile.TemporaryDirectory() as td:
        CM.save_pending_captures({0: (p_sp["capture"], {})}, "pend.pt", {"work_dir": td})
        assert "count_t" not in p_sp["capture"]["sp"] and p_sp["capture"]["sp"]["count"] == 2048

    print("PASS zero_sync")


def _mc_test_capture_all_experts_parity_and_sync() -> None:
    import torch
    import torch.nn.functional as F
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from exllamav3.modules.mlp import capture_out_sensitivity, finalize_out_sensitivity
    from exllamav3.modules.quant.exl3_lib import hessian_packed as HP

    MockLinear = _make_mock_linear_cls()
    dev = torch.device("cuda:0")
    E, H, I, T = 32, 512, 256, 2048

    def silu_fn(g, u, a, limit):
        a.copy_(F.silu(g) * u)

    m = BlockSparseMLP.__new__(BlockSparseMLP)
    m.ups = [MockLinear(f"up{e}", "up", H, I, dev) for e in range(E)]
    m.gates = [MockLinear(f"gate{e}", "gate", H, I, dev) for e in range(E)]
    m.downs = [MockLinear(f"down{e}", f"dn{e}", I, H, dev) for e in range(E)]
    m.activation_fn = "silu"
    m.activation_fn_call = silu_fn
    m.act_limit = None
    m.act_limit2 = None
    m.interm_dtype = torch.half

    y = torch.randn((T, H), dtype=torch.half, device=dev) * 0.2
    sel = torch.arange(E, device=dev).unsqueeze(0).expand(T, E)
    g_cpu = torch.Generator(device="cpu").manual_seed(101)
    sw = torch.rand((T, E), generator=g_cpu)
    sw[sw < 0.85] = 0.0
    for e in range(0, E, 4):
        sw[:, e] = 0.0
    sw = sw.to(dev)
    aff_w = sw.clone() * 0.5

    p_warm = {"capture": {}, "capture_sens": {}}
    m._capture_all_experts(y[:64], sel[:64], sw[:64], aff_w[:64], p_warm)
    torch.cuda.synchronize(dev)

    ref_params = {"capture": {}, "capture_sens": {}}
    x = y if y.dtype == torch.half else y.half()
    for e in sel[0].tolist():
        u = m.ups[e].forward(x, ref_params)
        g = m.gates[e].forward(x, ref_params)
        s_col = sw[:, e]
        routed = s_col.nonzero().flatten()
        if routed.numel():
            capture_out_sensitivity(
                ref_params["capture_sens"], m.gates[e], m.ups[e], m.downs[e],
                g[routed], u[routed], m.activation_fn, m.act_limit, s_col[routed], m.act_limit2,
            )
        a = torch.empty_like(u, dtype=torch.half)
        m.activation_fn_call(g, u, a, m.act_limit)
        ref_params["capture_row_w"] = aff_w[:, e]
        try:
            m.downs[e].capture_H(a, ref_params)
        finally:
            ref_params.pop("capture_row_w", None)

    new_params = {"capture": {}, "capture_sens": {}}
    torch.cuda.synchronize(dev)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            m._capture_all_experts(y, sel, sw, aff_w, new_params)
        finally:
            torch.cuda.set_sync_debug_mode("default")
    sync_warns = [w for w in caught if "synchronizing cuda operation" in str(w.message).lower()]
    assert len(sync_warns) <= 5, f"Too many CUDA syncs ({len(sync_warns)}): {[str(w.message) for w in sync_warns[:10]]}"

    p_zero = {"capture": {}, "capture_sens": {}}
    m._capture_all_experts(y[:64], sel[:64], torch.zeros((64, E), device=dev), None, p_zero)
    assert len(p_zero["capture_sens"]) == 0

    s_ref = finalize_out_sensitivity(ref_params["capture_sens"])
    s_new = finalize_out_sensitivity(new_params["capture_sens"])
    assert set(s_ref) == set(s_new)
    for k in s_ref:
        assert torch.allclose(s_new[k], s_ref[k], rtol=1e-4, atol=1e-4)

    for e in range(E):
        q = f"dn{e}"
        r_hd, n_hd = ref_params["capture"][q], new_params["capture"][q]
        assert _mc_res_count(r_hd) == _mc_res_count(n_hd)
        assert torch.allclose(HP.unpack(n_hd["H"], I), HP.unpack(r_hd["H"], I), rtol=1e-4, atol=1e-4)
        assert torch.allclose(HP.unpack(n_hd["H_aff"], I), HP.unpack(r_hd["H_aff"], I), rtol=1e-4, atol=1e-4)

    print(f"PASS mlp_capture (sync_warns={len(sync_warns)})")


def _tri_ref_py(pid: int, nb: int) -> tuple[int, int]:
    total = nb * (nb + 1) // 2
    r = total - 1 - pid
    k = int((math.isqrt(8 * r + 1) - 1) // 2)
    rem = r - k * (k + 1) // 2
    bi = nb - 1 - k
    bj = nb - 1 - rem
    return bi, bj


def _swizzled_tri_ref_py(pid: int, nb: int, GROUP_M: int = 8) -> tuple[int, int, int]:
    if GROUP_M <= 1:
        bi, bj = _tri_ref_py(pid, nb)
        return bi, bj, pid
    bi_raw, _ = _tri_ref_py(pid, nb)
    r0 = (bi_raw // GROUP_M) * GROUP_M
    h = min(GROUP_M, nb - r0)
    band_start = r0 * nb - r0 * (r0 - 1) // 2
    local = pid - band_start
    tri = h * (h + 1) // 2
    if local < tri:
        lbi, lbj = _tri_ref_py(local, h)
        bi, bj = r0 + lbi, r0 + lbj
    else:
        lr = local - tri
        bi = r0 + (lr % h)
        bj = r0 + h + (lr // h)
    packed_idx = bi * nb - bi * (bi - 1) // 2 + (bj - bi)
    return bi, bj, packed_idx


def _mc_test_syrk_and_unpack(bench: bool = False) -> None:
    import torch
    from exllamav3.modules.quant.exl3_lib import hessian_packed as HP

    dev = torch.device("cuda:0")
    for nb in (1, 2, 3, 7, 8, 9, 15, 16, 32, 64, 65):
        total = nb * (nb + 1) // 2
        seen_pid, seen_pairs = set(), set()
        for pid in range(total):
            bi, bj, p_idx = _swizzled_tri_ref_py(pid, nb, GROUP_M=8)
            assert 0 <= bi <= bj < nb, f"Invalid pair {(bi, bj)} for nb={nb}"
            assert 0 <= p_idx < total
            assert p_idx == bi * nb - bi * (bi - 1) // 2 + (bj - bi)
            seen_pid.add(p_idx)
            seen_pairs.add((bi, bj))
        assert len(seen_pid) == total and len(seen_pairs) == total

    g = torch.Generator(device="cpu").manual_seed(2025)
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        for n in (192, 512, 1536, 2048, 2880, 4096):
            for T in (128, 2048):
                x = (torch.randn((T, n), generator=g, dtype=dt) * 0.1).to(dev)
                packed = torch.zeros(HP.packed_numel(n), dtype=torch.float32, device=dev)
                HP.accumulate_(packed, x)
                H = HP.unpack(packed, n)
                assert H.shape == (n, n) and H.dtype == torch.float32
                assert torch.equal(H, H.T), f"Asymmetric unpack for n={n}, dt={dt}"
                ref = (x.double().T @ x.double()).float()
                rel_err = ((H - ref).norm() / ref.norm().clamp(min=1e-12)).item()
                assert rel_err < 1e-5, f"rel_err={rel_err} for n={n}, T={T}, dt={dt}"
                if T == 128:
                    assert torch.equal(HP.unpack(HP.pack(H), n), H)

    p0 = torch.zeros(HP.packed_numel(256), dtype=torch.float32, device=dev)
    HP.accumulate_(p0, torch.empty((0, 256), dtype=torch.float16, device=dev))
    assert p0.abs().max().item() == 0.0
    if "row_mask" in inspect.signature(HP.accumulate_).parameters:
        x_nan = torch.full((128, 256), float("nan"), dtype=torch.float16, device=dev)
        m_false = torch.zeros((128,), dtype=torch.bool, device=dev)
        HP.accumulate_(p0, x_nan, row_mask=m_false)
        assert p0.abs().max().item() == 0.0

    print("PASS syrk")

    if bench:
        a = torch.randn((2048, 2048), dtype=torch.bfloat16, device=dev)
        for _ in range(100):
            _ = a @ a
        torch.cuda.synchronize(dev)

        def time_fn(fn, reps=20):
            for _ in range(3):
                fn()
            torch.cuda.synchronize(dev)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ts = []
            for _ in range(reps):
                ev0.record()
                fn()
                ev1.record()
                ev1.synchronize()
                ts.append(ev0.elapsed_time(ev1))
            return round(sorted(ts)[len(ts) // 2], 4)

        for n, T, dt in (
            (4096, 2048, torch.bfloat16),
            (4096, 2048, torch.float16),
            (4096, 2048, torch.float32),
            (2048, 2048, torch.bfloat16),
        ):
            xb = torch.randn((T, n), dtype=dt, device=dev) * 0.1
            pb = torch.zeros(HP.packed_numel(n), dtype=torch.float32, device=dev)
            ms = time_fn(lambda: HP.accumulate_(pb, xb))
            ms_mask = ms_sparse = None
            if "row_mask" in inspect.signature(HP.accumulate_).parameters:
                m_true = torch.ones((T,), dtype=torch.bool, device=dev)
                m_sp = torch.zeros((T,), dtype=torch.bool, device=dev)
                m_sp[::32] = True
                ms_mask = time_fn(lambda: HP.accumulate_(pb, xb, row_mask=m_true))
                ms_sparse = time_fn(lambda: HP.accumulate_(pb, xb, row_mask=m_sp))
            print(f"BENCH accumulate_ n={n} T={T} {dt}: dense={ms} ms mask_all={ms_mask} ms mask_3pct={ms_sparse} ms")

        for n in (4096, 2880, 2048):
            pb = torch.randn(HP.packed_numel(n), dtype=torch.float32, device=dev)
            ms_u = time_fn(lambda: HP.unpack(pb, n))
            print(f"BENCH unpack n={n}: {ms_u} ms")
        print(f"BENCH sm_clk={_sample_sm_clock()} mem_mb={_read_meminfo_mb()}")


def _mc_test_moe_affinity_grouping() -> None:
    import torch
    from exllamav3.modules.block_sparse_mlp import BlockSparseMLP
    from exllamav3.modules.quant.exl3_lib import hessian_packed as HP
    from exllamav3.conversion import moe_affinity as MA

    MockLinear = _make_mock_linear_cls()
    dev = torch.device("cuda:0")
    E, N, H, I, TOPK = 64, 8192, 256, 128, 8
    g = torch.Generator(device="cpu").manual_seed(33)
    X = torch.randn((N, H), generator=g, dtype=torch.bfloat16) * 0.2
    active = torch.tensor([e for e in range(E) if e % 6 != 0])
    idx = torch.randint(0, len(active), (N, TOPK), generator=g)
    S = active[idx]
    S[:200, 7] = -1
    W = torch.rand((N, TOPK), generator=g, dtype=torch.float16) * 0.5
    W[:200, 7] = 0.0

    m = BlockSparseMLP.__new__(BlockSparseMLP)
    m.key = "model.layers.0.mlp"
    m.gated = True
    m.gates = [MockLinear(f"m.e{e}.gate", "mlp.gate_up", H, I, dev) for e in range(E)]
    m.ups = [MockLinear(f"m.e{e}.up", "mlp.gate_up", H, I, dev) for e in range(E)]

    a_h = torch.randn((H, H // 4), generator=g) * 0.1
    H_sym = (a_h @ a_h.T + 0.5 * torch.eye(H)).to(dev)
    H_pk = HP.pack(H_sym)
    count_t = torch.tensor(1024, dtype=torch.long, device=dev)
    shared_hd = {"H": H_pk.clone(), "packed": True, "n": H, "count": 0, "count_t": count_t}
    capture_H = {"mlp.gate_up": shared_hd}
    psum = torch.zeros((E,), dtype=torch.float)
    valid = (S >= 0) & (S < E)
    psum.scatter_add_(0, S[valid].reshape(-1), W[valid].float().reshape(-1))

    store = {"eps": 0.1, "layers": {m.key: {"x": [X], "sel": [S], "w": [W], "psum": psum, "rows": N}}}
    got_H = {}

    def stub_quant(sub, local):
        for lin in sub[::2]:
            got_H[lin.key] = local[lin.qmap]["H"].to(dev).clone()

    linears = [l for pair in zip(m.gates, m.ups) for l in pair]
    rem = MA.quantize_gate_up([m], linears, capture_H, store, stub_quant, dev)
    assert rem == []
    assert len(got_H) == E

    H_sh_ref = H_sym / 1024.0
    Xd, Sd, Wd = X.to(dev), S.to(dev), W.to(dev)
    pm = (psum / N).to(dev)
    for e in range(E):
        hit = Sd == e
        rows = hit.any(dim=1).nonzero().flatten()
        B = torch.zeros((H, H), dtype=torch.float, device=dev)
        if rows.numel():
            xc = Xd.index_select(0, rows).float()
            wc = (Wd.index_select(0, rows).float() * hit.index_select(0, rows)).sum(dim=1, keepdim=True).clamp_min_(0)
            B.addmm_((xc * wc).T, xc)
        H_ref = B.div_(N).add_(H_sh_ref, alpha=0.1 * pm[e].item())
        assert torch.allclose(got_H[f"m.e{e}.gate"], H_ref, rtol=1e-5, atol=1e-5), f"Mismatch expert {e}"

    print("PASS moe_affinity")


# ---------------------------------------------------------------------------
# CLI dispatch
# ---------------------------------------------------------------------------

def _run_suites(order: list[str], suites: dict[str, callable]) -> None:
    failed = []
    for name in order:
        try:
            suites[name]()
        except Exception as exc:
            failed.append((name, repr(exc)))
            print(f"FAIL {name}: {exc!r}")
    if failed:
        raise SystemExit(1)


def cmd_quick_wins(args) -> None:
    suites = {
        "env": _qw_test_env_defaults,
        "unrot": _qw_test_unrot,
        "micro": _qw_test_micro,
        "wide_refit": lambda: _qw_test_wide_refit(bench=args.bench),
        "cache_clear": _qw_test_cache_clear,
    }
    order = ["env", "unrot", "micro", "wide_refit", "cache_clear"] if args.only == "all" else [args.only]
    _run_suites(order, suites)


def cmd_moe_calib(args) -> None:
    suites = {
        "inf_nan": _mc_test_shared_qmap_counts_once,
        "zero_sync": _mc_test_masked_accumulate_and_zero_sync,
        "mlp_capture": _mc_test_capture_all_experts_parity_and_sync,
        "syrk": lambda: _mc_test_syrk_and_unpack(bench=args.bench),
        "moe_affinity": _mc_test_moe_affinity_grouping,
    }
    order = ["inf_nan", "zero_sync", "mlp_capture", "syrk", "moe_affinity"] if args.only == "all" else [args.only]
    _run_suites(order, suites)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Quantize pipeline verification suites")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ap_qw = sub.add_parser("quick-wins", help="Plan 01 pipeline quick-wins verification")
    ap_qw.add_argument("--only", choices=["env", "unrot", "micro", "wide_refit", "cache_clear", "all"], default="all")
    ap_qw.add_argument("--bench", action="store_true")

    ap_mc = sub.add_parser("moe-calib", help="Plan 02 MoE calibration & packed Hessian SYRK verification")
    ap_mc.add_argument("--only", choices=["inf_nan", "zero_sync", "mlp_capture", "syrk", "moe_affinity", "all"], default="all")
    ap_mc.add_argument("--bench", action="store_true")

    ap_all = sub.add_parser("all", help="Run both quick-wins and moe-calib suites")
    ap_all.add_argument("--bench", action="store_true")

    return ap


def main() -> None:
    args = build_parser().parse_args()
    if args.cmd == "quick-wins":
        cmd_quick_wins(args)
    elif args.cmd == "moe-calib":
        cmd_moe_calib(args)
    else:
        cmd_quick_wins(argparse.Namespace(only="all", bench=args.bench))
        cmd_moe_calib(argparse.Namespace(only="all", bench=args.bench))


if __name__ == "__main__":
    main()
