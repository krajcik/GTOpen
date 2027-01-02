#!/usr/bin/env python3
"""Automatic acceptance gate comparing leaf_net_icm_v2.bin against leaf_net_icm_v1.bin.

Usage:
    python3 tools/leafnet/eval_v1_vs_v2.py \
        --v1 cache/leaf_net_icm_v1.bin \
        --v2 path/to/leaf_net_icm_v2.bin \
        --test path/to/data_test \
        --solve-cli target/release/solve-cli \
        --leaf-net cache/leaf_net_v4.bin

Checks:
  1. Exact GTOLEAF1 binary format validation and Python <-> Rust inference parity
     via `solve-cli datagen payout-net` (max abs error < 1e-5).
  2. Held-out metrics on `solved.jsonl` test games: MAE, RMSE, Bias, |Bias|, p95
     error (in cBB and % of pot), with breakdowns by stage (Start / Mid / Bubble /
     FT), game group (FT / Bubble / Early / Uneven PKO / Mystery / KO), and game.
  3. Automatic PASS / REJECT verdict:
       MAE_v2 < min(120c, MAE_v1 * 0.85)  AND  |Bias_v2| < 40c  AND  Rust parity < 1e-5
     Exit codes: 0 = PASS, 2 = REJECT, 1 = CLI / I/O error.
"""

import argparse
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if os.path.join(ROOT, "tools", "datagen") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools", "datagen"))

import numpy as np  # noqa: E402
from leafnet_io import class_parts  # noqa: E402
import money as money_mod  # noqa: E402

NC = 169
HAND_DIM = 8
TABLE_DIM = 13
ADDS_DIM = 6
OUT_DIM = ADDS_DIM + 1
MAGIC = b"GTOLEAF1"
POT_TYPES = ("limped", "srp", "3bet", "4bet")
DEFAULT_STACK_OFF = 0.4

_CARDS_CACHE = None
_POOL_WEIGHTS_CACHE = None


def _class_tables():
    """Precompute static card inputs (169, 6) and combo pool weights (169,) matching leaf_icm.rs."""
    global _CARDS_CACHE, _POOL_WEIGHTS_CACHE
    if _CARDS_CACHE is None:
        cards = np.zeros((NC, HAND_DIM - 2), dtype=np.float32)
        pweights = np.zeros(NC, dtype=np.float32)
        for h in range(NC):
            hi, lo, suited = class_parts(h)
            cards[h] = [
                hi / 12.0,
                lo / 12.0,
                1.0 if hi == lo else 0.0,
                1.0 if suited else 0.0,
                (hi - lo) / 12.0,
                1.0 if hi == 12 else 0.0,
            ]
            combos = 6.0 if hi == lo else (4.0 if suited else 12.0)
            pweights[h] = combos / 12.0
        _CARDS_CACHE = cards
        _POOL_WEIGHTS_CACHE = pweights
    return _CARDS_CACHE, _POOL_WEIGHTS_CACHE


class PayoutNetFormatError(ValueError):
    """Raised when a GTOLEAF1 payout-net binary fails leaf_icm.rs format validation."""


class PayoutNetBin:
    """Pure-NumPy loader & evaluator for GTOLEAF1 payout nets, matching preflop/leaf_icm.rs."""

    def __init__(self, header, members, limits):
        self.header = header
        self.note = str(header.get("note", ""))
        self.members = members
        self.limits = np.asarray(limits, dtype=np.float32)

    @classmethod
    def from_bytes(cls, raw: bytes) -> "PayoutNetBin":
        if len(raw) < 12 or raw[:8] != MAGIC:
            raise PayoutNetFormatError("not a GTOpen leaf net file (bad GTOLEAF1 magic)")
        hlen = struct.unpack("<I", raw[8:12])[0]
        body = 12 + hlen
        if len(raw) < body:
            raise PayoutNetFormatError("header is truncated")
        try:
            header = json.loads(raw[12:body].decode("utf-8"))
        except Exception as exc:
            raise PayoutNetFormatError(f"invalid JSON header: {exc}") from exc
        if not isinstance(header, dict):
            raise PayoutNetFormatError("header must be a JSON object")

        shapes = header.get("payout_nets")
        if not isinstance(shapes, list) or not shapes:
            raise PayoutNetFormatError('not a payout net (header missing non-empty "payout_nets")')

        raw_limits = header.get("limits")
        if not isinstance(raw_limits, list) or len(raw_limits) != 4:
            raise PayoutNetFormatError('header "limits" must be a 4x2 array')
        limits = np.zeros((4, 2), dtype=np.float32)
        for i, pair in enumerate(raw_limits):
            if not isinstance(pair, list) or len(pair) != 2:
                raise PayoutNetFormatError(f'limits[{i}] must be [lo, hi]')
            lo, hi = float(pair[0]), float(pair[1])
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise PayoutNetFormatError(f"limits[{i}] is not an ordered finite range: {pair}")
            limits[i, 0] = np.float32(lo)
            limits[i, 1] = np.float32(hi)
        if limits[3, 0] <= 0.0:
            raise PayoutNetFormatError(f"limits[3][0] (min SPR) must be > 0, got {limits[3, 0]}")
        if any(limits[i, 0] > 0.0 or limits[i, 1] < 0.0 for i in range(3)):
            raise PayoutNetFormatError("limits[0..3] must contain 0.0 (game for chips)")

        data = raw[body:]
        if len(data) % 4 != 0:
            raise PayoutNetFormatError("weight data is not whole f32 values")
        floats = np.frombuffer(data, dtype="<f4")
        if not np.all(np.isfinite(floats)):
            raise PayoutNetFormatError("weight data contains NaN or Inf")

        off = 0
        total = len(floats)

        def take_dense(rows: int, cols: int):
            nonlocal off
            need = rows * cols + cols
            if off + need > total:
                raise PayoutNetFormatError("weight data is truncated")
            w = floats[off : off + rows * cols].reshape(rows, cols).copy()
            off += rows * cols
            b = floats[off : off + cols].copy()
            off += cols
            return w, b

        members = []
        for idx, sh in enumerate(shapes):
            if not isinstance(sh, dict) or "hand" not in sh or "head" not in sh:
                raise PayoutNetFormatError(f"payout_nets[{idx}] missing hand/head shapes")
            a = sh["hand"]
            b_sh = sh["head"]
            if not (isinstance(a, list) and len(a) == 3 and isinstance(b_sh, list) and len(b_sh) == 4):
                raise PayoutNetFormatError(f"payout_nets[{idx}] invalid hand/head lengths")
            if a[0] != HAND_DIM or b_sh[0] != HAND_DIM + 2 * a[2] + TABLE_DIM or b_sh[3] != OUT_DIM:
                raise PayoutNetFormatError(
                    f"payout_nets[{idx}] layers {a} and {b_sh} do not fit expected dims"
                )
            hand = [take_dense(a[0], a[1]), take_dense(a[1], a[2])]
            head = [take_dense(b_sh[0], b_sh[1]), take_dense(b_sh[1], b_sh[2]), take_dense(b_sh[2], b_sh[3])]
            members.append((hand, head))

        if off != total:
            raise PayoutNetFormatError(f"weight data length mismatch: consumed {off}, file has {total}")
        return cls(header=header, members=members, limits=limits)

    @classmethod
    def load(cls, path) -> "PayoutNetBin":
        p = Path(path)
        return cls.from_bytes(p.read_bytes())

    def predict(self, d, stack_off: float = DEFAULT_STACK_OFF):
        """Run exact leaf_icm.rs forward pass on dataset dict `d`.

        Returns:
            corr_bb:    (N, 2, 169) float64 money correction in bb
            corr_share: (N, 2, 169) float32 chip-share correction (exact PayoutNet::correction output)
        """
        cards, pweights = _class_tables()
        prices = np.asarray(d["prices"], dtype=np.float64)  # (N, 2, 5)
        pot = np.asarray(d["pot"], dtype=np.float64)  # (N,)
        spr_1d = np.asarray(d["spr"][:, 0], dtype=np.float64)  # (N,)
        rng = np.asarray(d["range"], dtype=np.float32)  # (N, 2, 169)
        share = np.asarray(d["share"], dtype=np.float32)  # (N, 2, 169)
        kind = np.asarray(d["kind"], dtype=np.float32)  # (N, 4)
        n = len(pot)

        w0, l0, w1, l1, before = (prices[:, :, i] for i in range(5))
        unit = w0 - l0  # (N, 2) float64
        spr2 = spr_1d[:, None]  # (N, 1)

        with np.errstate(divide="ignore", invalid="ignore"):
            gain = (before - w0) / (unit * spr2 * 0.999) - 1.0
            risk = (l0 - l1) / (unit * spr2) - 1.0
            bounty = (w1 - before) / unit - 0.001 * spr2 * (1.0 + gain)
        adds_single = np.stack([gain, risk, bounty], axis=-1).astype(np.float32)  # (N, 2, 3)
        adds_single = np.where(
            np.isfinite(adds_single),
            np.clip(adds_single, self.limits[:3, 0], self.limits[:3, 1]),
            np.float32(0.0),
        )

        adds = np.empty((n, 2, ADDS_DIM), dtype=np.float32)
        adds[:, 0, :3] = adds_single[:, 0]
        adds[:, 0, 3:] = adds_single[:, 1]
        adds[:, 1, :3] = adds_single[:, 1]
        adds[:, 1, 3:] = adds_single[:, 0]

        seen = np.clip(spr_1d.astype(np.float32), self.limits[3, 0], self.limits[3, 1])  # (N,)
        all_in = (stack_off / (stack_off + spr_1d)).astype(np.float32)  # (N,)
        k_f32 = np.float32(stack_off)

        table = np.zeros((n, 2, TABLE_DIM), dtype=np.float32)
        table[:, :, 0] = np.log(seen)[:, None]
        table[:, :, 1] = (k_f32 / (k_f32 + seen))[:, None]
        table[:, 0, 2] = np.float32(0.0)
        table[:, 1, 2] = np.float32(1.0)
        table[:, :, 3:7] = kind[:, None, :]
        table[:, :, 7:13] = np.tanh(adds)

        all_v = (w1 - l1) / unit
        low = (l1 - l0) / unit
        gap0 = (low + spr2 / (1.0 + 2.0 * spr2) * all_v).astype(np.float32)  # (N, 2)
        gap1 = (all_v / (1.0 + 2.0 * spr2) - 1.0).astype(np.float32)  # (N, 2)
        bound_lo = np.minimum(low, 0.0).astype(np.float32)  # (N, 2)
        bound_hi = np.maximum(low + all_v, 1.0).astype(np.float32)  # (N, 2)

        # Build hand inputs (N, 2, 169, 8)
        hand_in = np.empty((n, 2, NC, HAND_DIM), dtype=np.float32)
        hand_in[:, :, :, 0] = rng
        hand_in[:, :, :, 1] = share - np.float32(0.5)
        hand_in[:, :, :, 2:] = cards[None, None, :, :]

        pool_w = np.where(rng > 0.0, rng * pweights[None, None, :], np.float32(0.0))  # (N, 2, 169)
        pool_mass = np.maximum(pool_w.sum(axis=2, dtype=np.float32), np.float32(1e-6))  # (N, 2)

        logit = np.log(all_in / (np.float32(1.0) - all_in))  # (N,)
        gap_hand = gap0[:, :, None] + gap1[:, :, None] * share  # (N, 2, 169)
        sum_more = np.zeros((n, 2, NC), dtype=np.float32)

        for hand_layers, head_layers in self.members:
            (hw0, hb0), (hw1, hb1) = hand_layers
            (dw0, db0), (dw1, db1), (dw2, db2) = head_layers
            pool_dim = hw1.shape[1]

            # Pool both sides
            a_h = np.maximum(hand_in @ hw0 + hb0, np.float32(0.0))
            e_h = a_h @ hw1 + hb1  # (N, 2, 169, pool_dim)
            both = (e_h * pool_w[:, :, :, None]).sum(axis=2, dtype=np.float32) / pool_mass[:, :, None]

            # Head per side using split first layer (matches leaf_icm.rs shared + per-hand add)
            w_hand = dw0[:HAND_DIM, :]
            w_own = dw0[HAND_DIM : HAND_DIM + pool_dim, :]
            w_opp = dw0[HAND_DIM + pool_dim : HAND_DIM + 2 * pool_dim, :]
            w_tab = dw0[HAND_DIM + 2 * pool_dim :, :]

            for side in range(2):
                shared = db0 + both[:, side, :] @ w_own + both[:, 1 - side, :] @ w_opp + table[:, side, :] @ w_tab
                h0 = hand_in[:, side, :, :] @ w_hand + shared[:, None, :]
                np.maximum(h0, np.float32(0.0), out=h0)
                h1 = h0 @ dw1 + db1
                np.maximum(h1, np.float32(0.0), out=h1)
                out = h1 @ dw2 + db2  # (N, 169, 7)

                added = (out[:, :, :ADDS_DIM] * adds[:, side, None, :]).sum(axis=2, dtype=np.float32)
                sig = np.float32(1.0) / (
                    np.float32(1.0) + np.exp(-(logit[:, None] + out[:, :, ADDS_DIM]))
                )
                sum_more[:, side, :] += added + (sig - all_in[:, None]) * gap_hand[:, side, :]

        mean_more = sum_more / np.float32(len(self.members))
        slope = np.float32(1.0) + all_in[:, None] * gap1  # (N, 2)
        worth = share + all_in[:, None, None] * gap_hand  # (N, 2, 169)
        lo_c = np.minimum(bound_lo[:, :, None] - worth, np.float32(0.0))
        hi_c = np.maximum(bound_hi[:, :, None] - worth, np.float32(0.0))
        clamped = np.clip(mean_more, lo_c, hi_c)

        valid = (slope[:, :, None] > np.float32(1e-6)) & np.isfinite(mean_more)
        corr_share = np.where(valid, clamped / np.where(valid, slope[:, :, None], np.float32(1.0)), np.float32(0.0))
        corr_bb = corr_share.astype(np.float64) * slope[:, :, None].astype(np.float64) * unit[:, :, None]
        return corr_bb, corr_share


def load_eval_dataset(dirs, solve_cli=None, leaf_net=None, share_source="auto"):
    """Load held-out solved.jsonl records into numpy arrays matching money.load()."""
    from gonogo import arrays

    expanded = money_mod.expand_game_dirs(dirs)
    recs = money_mod.load_records(expanded)
    if not recs:
        raise ValueError("no money-solved flop records found in: " + ", ".join(dirs[:5]))

    rng, _, y, mask, _, w = arrays(recs)
    solved = y.astype(np.float64)
    money_vals = np.array(
        [[[np.nan if v is None else v for v in p] for p in r["money"]["value"]] for r in recs],
        dtype=np.float64,
    )
    ok = mask * np.isfinite(money_vals)
    prices = np.array([r["money"]["prices"] for r in recs], dtype=np.float64)
    pot = np.array([r["pot_bb"] for r in recs], dtype=np.float64)
    stack = np.array([r["stack_bb"] for r in recs], dtype=np.float64)
    spr = stack / pot
    two_spr = np.repeat(spr[:, None], 2, axis=1)
    m_in, unit = money_mod.money_inputs(prices, two_spr)

    pot_types = [r.get("pot_type", "srp") for r in recs]
    kind = np.eye(4, dtype=np.float32)[[POT_TYPES.index(pt) if pt in POT_TYPES else 1 for pt in pot_types]]

    has_leafnet = False
    if share_source == "leafnet" or (
        share_source == "auto" and solve_cli and leaf_net and os.path.isfile(solve_cli) and os.path.isfile(leaf_net)
    ):
        from leafcheck import price

        share = price(solve_cli, leaf_net, recs)["net"].astype(np.float64)
        has_leafnet = True
    elif all("leafnet_share" in r for r in recs):
        share = np.array([r["leafnet_share"] for r in recs], dtype=np.float64)
        has_leafnet = True
    else:
        if share_source == "leafnet":
            raise FileNotFoundError(
                f"--share-source leafnet requested, but solve-cli ({solve_cli}) or leaf-net ({leaf_net}) not found"
            )
        share = solved.copy()

    return dict(
        game=np.array([r["_game"] for r in recs]),
        leaf=np.array([f"{r['_game']}/{r.get('job', 0)}" for r in recs]),
        range=(rng / np.maximum(rng.max(axis=2, keepdims=True), 1e-12)).astype(np.float32),
        share=share,
        solved=solved,
        money=np.nan_to_num(money_vals),
        w=w.astype(np.float64) * ok,
        prices=prices,
        pot=pot,
        stack=stack,
        spr=two_spr,
        m=m_in,
        unit=unit,
        pot_type=np.array(pot_types),
        kind=kind,
        has_leafnet=has_leafnet,
    )


def check_rust_parity(
    net_path,
    py_net: PayoutNetBin,
    d,
    solve_cli,
    max_samples: int = 64,
    tol: float = 1e-5,
    stack_off: float = DEFAULT_STACK_OFF,
    py_preds=None,
):
    """Run Rust `solve-cli datagen payout-net` and compare against Python PayoutNetBin."""
    if not solve_cli or not os.path.isfile(solve_cli):
        return {
            "status": "SKIPPED",
            "n_flops": 0,
            "max_abs_share": None,
            "max_abs_bb": None,
            "tol": tol,
            "error": "solve-cli binary not found",
        }

    n_total = len(d["pot"])
    if n_total == 0:
        return {
            "status": "SKIPPED",
            "n_flops": 0,
            "max_abs_share": 0.0,
            "max_abs_bb": 0.0,
            "tol": tol,
            "error": "empty dataset",
        }

    if max_samples > 0 and n_total > max_samples:
        idx = np.linspace(0, n_total - 1, max_samples, dtype=int)
    else:
        idx = np.arange(n_total, dtype=int)

    if py_preds is None:
        sub = {
            k: (v[idx] if isinstance(v, np.ndarray) else v)
            for k, v in d.items()
        }
        py_bb, py_share = py_net.predict(sub, stack_off=stack_off)
    else:
        py_bb = py_preds[0][idx]
        py_share = py_preds[1][idx]

    lines = []
    for i in idx:
        spot = {
            "pot_bb": float(d["pot"][i]),
            "stack_bb": float(d["stack"][i]),
            "pot_type": str(d["pot_type"][i]),
            "prices": d["prices"][i].tolist(),
            "range": d["range"][i].tolist(),
            "share": d["share"][i].astype(np.float32).tolist(),
            "stack_off": float(stack_off),
        }
        lines.append(json.dumps(spot))
    payload = "\n".join(lines) + "\n"

    env = dict(os.environ)
    env.setdefault("SOLVER_THREADS", "2")
    env.setdefault("RAYON_NUM_THREADS", "2")
    proc = subprocess.run(
        [str(solve_cli), "datagen", "payout-net", str(net_path)],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
    )
    if proc.returncode != 0:
        stderr = (proc.stderr or "").strip()
        if "usage:" in stderr and "payout-net" not in stderr:
            return {
                "status": "SKIPPED",
                "n_flops": 0,
                "max_abs_share": None,
                "max_abs_bb": None,
                "tol": tol,
                "error": "solve-cli predates `datagen payout-net` subcommand",
            }
        return {
            "status": "FAIL",
            "n_flops": len(idx),
            "max_abs_share": None,
            "max_abs_bb": None,
            "tol": tol,
            "error": stderr[-500:] or f"solve-cli exited with code {proc.returncode}",
        }

    rows = [json.loads(l) for l in proc.stdout.splitlines() if l.startswith("{")]
    if len(rows) != len(idx):
        return {
            "status": "FAIL",
            "n_flops": len(idx),
            "max_abs_share": None,
            "max_abs_bb": None,
            "tol": tol,
            "error": f"expected {len(idx)} output lines from Rust, got {len(rows)}",
        }

    rs_share = np.array([r["correction_share"] for r in rows], dtype=np.float32)
    rs_bb = np.array([r["correction_bb"] for r in rows], dtype=np.float64)

    max_abs_share = float(np.max(np.abs(rs_share - py_share)))
    max_abs_bb = float(np.max(np.abs(rs_bb - py_bb)))
    ok = (
        math.isfinite(max_abs_share)
        and math.isfinite(max_abs_bb)
        and max_abs_share < tol
        and max_abs_bb < tol
    )
    return {
        "status": "PASS" if ok else "FAIL",
        "n_flops": int(len(idx)),
        "max_abs_share": max_abs_share,
        "max_abs_bb": max_abs_bb,
        "tol": float(tol),
        "error": None if ok else f"parity diff exceeded tol={tol:g} (share={max_abs_share:.3e}, bb={max_abs_bb:.3e})",
    }


def weighted_quantile(values, weights, q: float = 0.95) -> float:
    """Deterministic weighted quantile over positive-weight entries."""
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    valid = (w > 0.0) & np.isfinite(v) & np.isfinite(w)
    if not np.any(valid):
        return 0.0
    v = v[valid]
    w = w[valid]
    order = np.argsort(v, kind="mergesort")
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w) / w.sum()
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(max(idx, 0), len(v) - 1)
    return float(v[idx])


def compute_metrics(d, pred, flop_mask=None) -> dict:
    """Range-weighted MAE, RMSE, Bias, |Bias|, and p95 error in cBB (0.01 bb) and % of pot."""
    if flop_mask is not None:
        w = d["w"][flop_mask]
        pot = d["pot"][flop_mask, None, None]
        err_bb = pred[flop_mask] - d["money"][flop_mask]
        games = set(d["game"][flop_mask])
        n_flops = int(np.sum(flop_mask))
    else:
        w = d["w"]
        pot = d["pot"][:, None, None]
        err_bb = pred - d["money"]
        games = set(d["game"])
        n_flops = len(d["pot"])

    w_sum = max(float(w.sum()), 1e-12)
    err_cbb = err_bb * 100.0
    err_pct = err_bb / pot * 100.0
    abs_cbb = np.abs(err_cbb)
    abs_pct = np.abs(err_pct)

    bias_cbb = float((w * err_cbb).sum() / w_sum)
    bias_pct = float((w * err_pct).sum() / w_sum)
    return dict(
        n_games=len(games),
        n_flops=n_flops,
        n_hands=int((w > 0).sum()),
        mae_cbb=float((w * abs_cbb).sum() / w_sum),
        rmse_cbb=float(np.sqrt((w * err_cbb * err_cbb).sum() / w_sum)),
        bias_cbb=bias_cbb,
        abs_bias_cbb=abs(bias_cbb),
        p95_cbb=weighted_quantile(abs_cbb, w, 0.95),
        mae_pct=float((w * abs_pct).sum() / w_sum),
        rmse_pct=float(np.sqrt((w * err_pct * err_pct).sum() / w_sum)),
        bias_pct=bias_pct,
        abs_bias_pct=abs(bias_pct),
        p95_pct=weighted_quantile(abs_pct, w, 0.95),
    )


def classify_stage(game_name: str) -> str:
    """Assign each tournament game to one stage: Start / Mid / Bubble / FT / Other."""
    tokens = [t.lower() for t in re.split(r"[-_]+", game_name) if t]
    if any(t == "ft" or re.fullmatch(r"ft\d+", t) for t in tokens):
        return "FT"
    if any(t in ("bubble", "p10", "late") for t in tokens):
        return "Bubble"
    if any(t in ("mid", "p50") for t in tokens):
        return "Mid"
    if any(t in ("start", "early") for t in tokens):
        return "Start"
    for t in tokens:
        m = re.fullmatch(r"left(\d+)", t)
        if m:
            left = int(m.group(1))
            if left <= 9:
                return "FT"
            if left <= 160:
                return "Bubble"
            if left <= 600:
                return "Mid"
            return "Start"
    if tokens and re.fullmatch(r"e\d+", tokens[0]):
        return "Start"
    return "Other"


def classify_groups(game_name: str) -> list:
    """Return all reporting group labels that apply to `game_name`."""
    tokens = set(t.lower() for t in re.split(r"[-_]+", game_name) if t)
    stage = classify_stage(game_name)
    groups = []
    if stage == "FT":
        groups.append("FT")
    elif stage == "Bubble":
        groups.append("Bubble")
    elif stage == "Start":
        groups.append("Early / Start")
    elif stage == "Mid":
        groups.append("Mid")
    if "uneven" in tokens and "pko" in tokens:
        groups.append("Uneven PKO")
    if "mystery" in tokens:
        groups.append("Mystery")
    if "ko" in tokens:
        groups.append("KO")
    if "pko" in tokens:
        groups.append("PKO")
    if "none" in tokens or not (tokens & {"pko", "ko", "mystery"}):
        groups.append("No Bounty")
    return groups


def evaluate_gate(
    m_v1: dict,
    m_v2: dict,
    parity_v2: dict,
    *,
    max_mae_c: float = 120.0,
    mae_ratio: float = 0.85,
    max_bias_c: float = 40.0,
    rust_parity_mode: str = "auto",
    m_v1_full: dict = None,
    m_v2_full: dict = None,
    gate_target: str = "solved",
) -> dict:
    """Compute automatic PASS/REJECT verdict from v1/v2 metrics and Rust parity."""
    reasons = []
    checks = []

    def check_pair(label, base_m, cand_m, enforce: bool):
        mae_limit = min(max_mae_c, base_m["mae_cbb"] * mae_ratio)
        mae_ok = cand_m["mae_cbb"] < mae_limit
        bias_ok = abs(cand_m["bias_cbb"]) < max_bias_c
        checks.append(
            {
                "name": f"{label} MAE",
                "passed": mae_ok,
                "enforced": enforce,
                "actual": cand_m["mae_cbb"],
                "limit": mae_limit,
                "detail": f"{cand_m['mae_cbb']:.1f}c {'<' if mae_ok else '>='} min({max_mae_c:.1f}c, {mae_ratio:.2f} * {base_m['mae_cbb']:.1f}c = {base_m['mae_cbb'] * mae_ratio:.1f}c)",
            }
        )
        checks.append(
            {
                "name": f"{label} |Bias|",
                "passed": bias_ok,
                "enforced": enforce,
                "actual": abs(cand_m["bias_cbb"]),
                "limit": max_bias_c,
                "detail": f"|{cand_m['bias_cbb']:+.1f}c| {'<' if bias_ok else '>='} {max_bias_c:.1f}c",
            }
        )
        if enforce and not mae_ok:
            reasons.append(f"{label} MAE {cand_m['mae_cbb']:.1f}c >= limit {mae_limit:.1f}c")
        if enforce and not bias_ok:
            reasons.append(f"{label} |Bias| {abs(cand_m['bias_cbb']):.1f}c >= limit {max_bias_c:.1f}c")

    enforce_solved = gate_target in ("solved", "both")
    check_pair("v2 (solved share)", m_v1, m_v2, enforce=enforce_solved)

    if m_v1_full is not None and m_v2_full is not None:
        enforce_full = gate_target in ("full", "both")
        check_pair("v2 + Leafnet v4", m_v1_full, m_v2_full, enforce=enforce_full)
    elif gate_target in ("full", "both"):
        reasons.append(f"--gate-target {gate_target} requested, but Leafnet v4 chip shares were not computed")

    if rust_parity_mode != "skip":
        st = parity_v2.get("status", "SKIPPED")
        if rust_parity_mode == "require":
            parity_ok = st == "PASS"
        else:
            parity_ok = st in ("PASS", "SKIPPED")
        checks.append(
            {
                "name": "Python <-> Rust parity (v2)",
                "passed": parity_ok,
                "enforced": True,
                "actual": parity_v2.get("max_abs_share"),
                "limit": parity_v2.get("tol"),
                "detail": (
                    f"status={st}, max_share={parity_v2['max_abs_share']:.2e}, max_bb={parity_v2['max_abs_bb']:.2e} {'<' if parity_ok else '>='} {parity_v2['tol']:.0e}"
                    if st in ("PASS", "FAIL") and parity_v2.get("max_abs_share") is not None
                    else f"status={st} ({parity_v2.get('error') or 'n/a'})"
                ),
            }
        )
        if not parity_ok:
            reasons.append(f"Rust parity failed: {parity_v2.get('error') or st}")

    passed = len(reasons) == 0
    return {
        "verdict": "PASS" if passed else "REJECT",
        "passed": passed,
        "exit_code": 0 if passed else 2,
        "reasons": reasons,
        "checks": checks,
    }


def _pct_delta(new_val: float, old_val: float) -> str:
    if old_val <= 1e-12:
        return "n/a"
    return f"{(new_val - old_val) / old_val * 100.0:+.1f}%"


def _fmt_sci(val) -> str:
    return "n/a" if val is None else f"{val:.2e}"


def build_breakdown_rows(d, pred_v1, pred_v2, buckets):
    """Build comparison rows for [(label, flop_mask), ...]."""
    rows = []
    for label, mask in buckets:
        if not np.any(mask):
            continue
        m1 = compute_metrics(d, pred_v1, flop_mask=mask)
        m2 = compute_metrics(d, pred_v2, flop_mask=mask)
        rows.append((label, m1, m2))
    return rows


def render_markdown_report(result: dict) -> str:
    """Render a clean Markdown report with overall, stage, group, per-game tables and verdict."""
    meta = result["meta"]
    gate = result["gate"]
    lines = [
        f"# LeafNet ICM Acceptance Gate: `v2` vs `v1` — **{gate['verdict']}**",
        "",
        f"- **v1**: `{meta['v1_path']}` ({meta['v1_note'] or 'no note'})",
        f"- **v2**: `{meta['v2_path']}` ({meta['v2_note'] or 'no note'})",
        f"- **Dataset**: {meta['n_games']} games, {meta['n_flops']} flops (chip shares: `{meta['share_source']}`)",
        f"- **Gate**: `MAE_v2 < min({meta['max_mae_c']:.0f}c, {meta['mae_ratio']:.2f} * MAE_v1)` & `|Bias_v2| < {meta['max_bias_c']:.0f}c` & Rust parity `< {meta['parity_tol']:.0e}` (target: `{meta['gate_target']}`)",
        "",
        "## 1. Python <-> Rust Inference Parity (`preflop/leaf_icm.rs`)",
        "",
        "| Net | Status | Flops | Max |Δ share| | Max |Δ bb| | Tol | Note |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for name in ("v1", "v2"):
        p = result["parity"][name]
        lines.append(
            f"| `{name}` | **{p['status']}** | {p['n_flops']} | {_fmt_sci(p['max_abs_share'])} "
            f"| {_fmt_sci(p['max_abs_bb'])} | {p['tol']:.0e} | {p.get('error') or 'ok'} |"
        )

    lines += [
        "",
        "## 2. Overall Held-Out Metrics (`cBB` = 0.01 bb)",
        "",
        "| Model | MAE (cBB) | RMSE (cBB) | Bias (cBB) | p95 (cBB) | MAE (% pot) | RMSE (% pot) | Bias (% pot) | p95 (% pot) | Δ MAE vs v1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    overall = result["overall"]
    base_v1 = overall["v1 (solved share)"]["mae_cbb"]
    base_v1_full = overall["v1 + Leafnet v4"]["mae_cbb"] if "v1 + Leafnet v4" in overall else None
    for name, m in overall.items():
        if "Leafnet" in name and base_v1_full is not None:
            delta = _pct_delta(m["mae_cbb"], base_v1_full) if "v2" in name else "—"
        elif name.startswith("v2"):
            delta = _pct_delta(m["mae_cbb"], base_v1)
        else:
            delta = "—"
        lines.append(
            f"| {name} | {m['mae_cbb']:.1f}c | {m['rmse_cbb']:.1f}c | {m['bias_cbb']:+.1f}c | {m['p95_cbb']:.1f}c "
            f"| {m['mae_pct']:.2f}% | {m['rmse_pct']:.2f}% | {m['bias_pct']:+.2f}% | {m['p95_pct']:.2f}% | {delta} |"
        )

    def append_comparison_table(title, rows):
        lines.extend(
            [
                "",
                f"## {title}",
                "",
                "| Slice | Games | Flops | v1 MAE | v2 MAE | Δ MAE | v1 RMSE | v2 RMSE | v1 Bias | v2 Bias | v1 p95 | v2 p95 |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, m1, m2 in rows:
            lines.append(
                f"| {label} | {m1['n_games']} | {m1['n_flops']} "
                f"| {m1['mae_cbb']:.1f}c | {m2['mae_cbb']:.1f}c | {_pct_delta(m2['mae_cbb'], m1['mae_cbb'])} "
                f"| {m1['rmse_cbb']:.1f}c | {m2['rmse_cbb']:.1f}c "
                f"| {m1['bias_cbb']:+.1f}c | {m2['bias_cbb']:+.1f}c "
                f"| {m1['p95_cbb']:.1f}c | {m2['p95_cbb']:.1f}c |"
            )

    append_comparison_table("3. Breakdown by Stage (solved chip share)", result["by_stage"])
    append_comparison_table("4. Breakdown by Game Group (solved chip share)", result["by_group"])
    append_comparison_table("5. Breakdown by Game (solved chip share)", result["by_game"])

    lines += ["", "## 6. Acceptance Gate Verdict", ""]
    for chk in gate["checks"]:
        tag = "PASS" if chk["passed"] else ("REJECT" if chk["enforced"] else "INFO-FAIL")
        req = "" if chk["enforced"] else " *(informational)*"
        lines.append(f"- **{tag}** — {chk['name']}: {chk['detail']}{req}")
    if gate["reasons"]:
        lines.append("")
        lines.append("Failure reasons:")
        for r in gate["reasons"]:
            lines.append(f"- {r}")
    lines.append("")
    lines.append(f"**FINAL VERDICT: {gate['verdict']}** (exit code `{gate['exit_code']}`)")
    return "\n".join(lines)


def run_evaluation(
    v1_path,
    v2_path,
    test_dirs,
    *,
    solve_cli=None,
    leaf_net=None,
    share_source="auto",
    rust_parity="auto",
    parity_samples=64,
    parity_tol=1e-5,
    max_mae_c=120.0,
    mae_ratio=0.85,
    max_bias_c=40.0,
    gate_target="solved",
    stack_off=DEFAULT_STACK_OFF,
):
    """Run full v1 vs v2 evaluation and return (result_dict, markdown_str)."""
    v1_net = PayoutNetBin.load(v1_path)
    v2_net = PayoutNetBin.load(v2_path)
    d = load_eval_dataset(test_dirs, solve_cli=solve_cli, leaf_net=leaf_net, share_source=share_source)

    fix_v1_bb, fix_v1_share = v1_net.predict(d, stack_off=stack_off)
    fix_v2_bb, fix_v2_share = v2_net.predict(d, stack_off=stack_off)

    if rust_parity == "skip":
        skip_info = {
            "status": "SKIPPED",
            "n_flops": 0,
            "max_abs_share": None,
            "max_abs_bb": None,
            "tol": parity_tol,
            "error": "skipped by --rust-parity skip",
        }
        parity_v1 = dict(skip_info)
        parity_v2 = dict(skip_info)
    else:
        parity_v1 = check_rust_parity(
            v1_path, v1_net, d, solve_cli, max_samples=parity_samples, tol=parity_tol,
            stack_off=stack_off, py_preds=(fix_v1_bb, fix_v1_share),
        )
        parity_v2 = check_rust_parity(
            v2_path, v2_net, d, solve_cli, max_samples=parity_samples, tol=parity_tol,
            stack_off=stack_off, py_preds=(fix_v2_bb, fix_v2_share),
        )

    fs = money_mod.formula(d["solved"], d["prices"], d["spr"], k=stack_off)
    pred_v1_solved = fs + fix_v1_bb
    pred_v2_solved = fs + fix_v2_bb

    overall = {
        "Formula (solved share)": compute_metrics(d, fs),
        "v1 (solved share)": compute_metrics(d, pred_v1_solved),
        "v2 (solved share)": compute_metrics(d, pred_v2_solved),
    }

    m_v1_full = m_v2_full = None
    if d["has_leafnet"]:
        fn = money_mod.formula(d["share"], d["prices"], d["spr"], k=stack_off)
        overall["Formula + Leafnet v4"] = compute_metrics(d, fn)
        m_v1_full = compute_metrics(d, fn + fix_v1_bb)
        m_v2_full = compute_metrics(d, fn + fix_v2_bb)
        overall["v1 + Leafnet v4"] = m_v1_full
        overall["v2 + Leafnet v4"] = m_v2_full

    games = d["game"]
    stages = np.array([classify_stage(g) for g in games])
    stage_order = ["Start", "Mid", "Bubble", "FT", "Other"]
    by_stage = build_breakdown_rows(d, pred_v1_solved, pred_v2_solved, [(s, stages == s) for s in stage_order])

    game_groups = [classify_groups(g) for g in games]
    group_order = ["Early / Start", "Mid", "Bubble", "FT", "Uneven PKO", "Mystery", "KO", "PKO", "No Bounty"]
    group_buckets = [
        (grp, np.array([grp in gs for gs in game_groups], dtype=bool))
        for grp in group_order
    ]
    by_group = build_breakdown_rows(d, pred_v1_solved, pred_v2_solved, group_buckets)

    unique_games = sorted(set(games))
    by_game = build_breakdown_rows(d, pred_v1_solved, pred_v2_solved, [(g, games == g) for g in unique_games])

    gate = evaluate_gate(
        overall["v1 (solved share)"],
        overall["v2 (solved share)"],
        parity_v2,
        max_mae_c=max_mae_c,
        mae_ratio=mae_ratio,
        max_bias_c=max_bias_c,
        rust_parity_mode=rust_parity,
        m_v1_full=m_v1_full,
        m_v2_full=m_v2_full,
        gate_target=gate_target,
    )

    result = {
        "meta": {
            "v1_path": str(v1_path),
            "v2_path": str(v2_path),
            "v1_note": v1_net.note,
            "v2_note": v2_net.note,
            "n_games": len(unique_games),
            "n_flops": len(d["pot"]),
            "share_source": "leafnet_v4" if d["has_leafnet"] else "solved",
            "max_mae_c": max_mae_c,
            "mae_ratio": mae_ratio,
            "max_bias_c": max_bias_c,
            "parity_tol": parity_tol,
            "gate_target": gate_target,
        },
        "parity": {"v1": parity_v1, "v2": parity_v2},
        "overall": overall,
        "by_stage": by_stage,
        "by_group": by_group,
        "by_game": by_game,
        "gate": gate,
    }
    md = render_markdown_report(result)
    return result, md


def _default_solve_cli():
    for rel in ("target/release/solve-cli", "target/debug/solve-cli"):
        cand = os.path.join(ROOT, rel)
        if os.path.isfile(cand):
            return cand
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--v1",
        default=os.path.join(ROOT, "cache", "leaf_net_icm_v1.bin"),
        help="Path to baseline v1 payout net .bin (default: cache/leaf_net_icm_v1.bin)",
    )
    ap.add_argument("--v2", required=True, help="Path to candidate v2 payout net .bin")
    ap.add_argument("--test", nargs="+", required=True, help="Held-out data_test dir(s) or globs containing solved.jsonl")
    ap.add_argument("--solve-cli", default=_default_solve_cli(), help="Path to solve-cli binary for Leafnet v4 & Rust parity")
    ap.add_argument(
        "--leaf-net",
        default=os.path.join(ROOT, "cache", "leaf_net_v4.bin"),
        help="Path to chip leaf net (default: cache/leaf_net_v4.bin)",
    )
    ap.add_argument(
        "--share-source",
        choices=["auto", "leafnet", "solved"],
        default="auto",
        help="Source of chip shares: auto (Leafnet v4 if solve-cli present), leafnet, or solved",
    )
    ap.add_argument(
        "--rust-parity",
        choices=["auto", "require", "skip"],
        default="auto",
        help="Rust parity mode via `solve-cli datagen payout-net` (default: auto)",
    )
    ap.add_argument("--parity-samples", type=int, default=64, help="Flops to verify in Rust parity (0 = all)")
    ap.add_argument("--parity-tol", type=float, default=1e-5, help="Max allowed abs Python <-> Rust diff (default: 1e-5)")
    ap.add_argument("--max-mae-c", type=float, default=120.0, help="Hard MAE ceiling in cBB (default: 120.0)")
    ap.add_argument("--mae-ratio", type=float, default=0.85, help="Required MAE_v2 / MAE_v1 ratio ceiling (default: 0.85)")
    ap.add_argument("--max-bias-c", type=float, default=40.0, help="Max allowed |Bias_v2| in cBB (default: 40.0)")
    ap.add_argument(
        "--gate-target",
        choices=["solved", "full", "both"],
        default="solved",
        help="Which MAE/Bias pair gates PASS/REJECT (default: solved; full = + Leafnet v4)",
    )
    ap.add_argument("--stack-off", type=float, default=DEFAULT_STACK_OFF, help="Formula stack_off k (default: 0.4)")
    ap.add_argument("--report-md", help="Optional path to save Markdown report")
    ap.add_argument("--report-json", help="Optional path to save JSON report")
    args = ap.parse_args(argv)

    try:
        result, md = run_evaluation(
            args.v1,
            args.v2,
            args.test,
            solve_cli=args.solve_cli,
            leaf_net=args.leaf_net,
            share_source=args.share_source,
            rust_parity=args.rust_parity,
            parity_samples=args.parity_samples,
            parity_tol=args.parity_tol,
            max_mae_c=args.max_mae_c,
            mae_ratio=args.mae_ratio,
            max_bias_c=args.max_bias_c,
            gate_target=args.gate_target,
            stack_off=args.stack_off,
        )
    except PayoutNetFormatError as exc:
        print(f"# LeafNet ICM Acceptance Gate — **REJECT**\n\nBinary format validation failed: {exc}\n\n**FINAL VERDICT: REJECT** (exit code `2`)")
        return 2
    except Exception as exc:
        print(f"eval_v1_vs_v2 error: {exc}", file=sys.stderr)
        return 1

    print(md)
    if args.report_md:
        Path(args.report_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_md).write_text(md + "\n", encoding="utf-8")
    if args.report_json:
        serializable = dict(result)
        serializable["by_stage"] = [{"slice": s, "v1": m1, "v2": m2} for s, m1, m2 in result["by_stage"]]
        serializable["by_group"] = [{"slice": s, "v1": m1, "v2": m2} for s, m1, m2 in result["by_group"]]
        serializable["by_game"] = [{"slice": s, "v1": m1, "v2": m2} for s, m1, m2 in result["by_game"]]
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(json.dumps(serializable, indent=2) + "\n", encoding="utf-8")
    return result["gate"]["exit_code"]


if __name__ == "__main__":
    sys.exit(main())
