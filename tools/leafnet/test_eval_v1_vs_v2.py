"""Unit and smoke tests for tools/leafnet/eval_v1_vs_v2.py.

Run:
    python3 -m unittest tools/leafnet/test_eval_v1_vs_v2.py
"""

import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if os.path.join(ROOT, "tools", "datagen") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "tools", "datagen"))

import eval_v1_vs_v2 as ev  # noqa: E402
import money as money_mod  # noqa: E402

V1_BIN = Path(ROOT) / "cache" / "leaf_net_icm_v1.bin"
FIXTURE_BIN = Path(ROOT) / "crates" / "solver" / "tests" / "fixtures" / "payout_net.bin"
FIXTURE_JSON = Path(ROOT) / "crates" / "solver" / "tests" / "fixtures" / "payout_net.json"


def _make_gtoleaf1_bytes(scale_head_last=1.0, zero_net=False, note="test net", members=2, width=16, pool=8, seed=7):
    """Build a valid GTOLEAF1 payout-net binary in pure NumPy."""
    rng = np.random.default_rng(seed)
    hand_sh = [ev.HAND_DIM, width, pool]
    head_sh = [ev.HAND_DIM + 2 * pool + ev.TABLE_DIM, width, width, ev.OUT_DIM]
    shapes = [{"hand": hand_sh, "head": head_sh} for _ in range(members)]
    limits = [[-0.5, 0.5], [-0.5, 3.0], [-0.1, 10.0], [0.02, 30.0]]
    hdr = json.dumps({"payout_nets": shapes, "limits": limits, "note": note}).encode("utf-8")

    chunks = [ev.MAGIC, struct.pack("<I", len(hdr)), hdr]
    for _ in range(members):
        layers = [
            (hand_sh[0], hand_sh[1]),
            (hand_sh[1], hand_sh[2]),
            (head_sh[0], head_sh[1]),
            (head_sh[1], head_sh[2]),
            (head_sh[2], head_sh[3]),
        ]
        for idx, (r, c) in enumerate(layers):
            if zero_net:
                w = np.zeros((r, c), dtype="<f4")
                b = np.zeros((c,), dtype="<f4")
            else:
                s = float(0.15 / np.sqrt(r))
                if idx == len(layers) - 1:
                    s *= scale_head_last
                w = (rng.standard_normal((r, c)) * s).astype("<f4")
                b = (rng.standard_normal((c,)) * (s * 0.25)).astype("<f4")
            chunks.append(np.ascontiguousarray(w, "<f4").tobytes())
            chunks.append(np.ascontiguousarray(b, "<f4").tobytes())
    return b"".join(chunks)


def _make_synthetic_records(game_names, target_net, seed=42, noise_bb=0.0, bias_bb=0.0):
    """Build synthetic solved.jsonl records where truth = formula(solved) + target_net + bias + noise."""
    rng = np.random.default_rng(seed)
    pot_types = ["limped", "srp", "3bet", "4bet"]
    recs_by_game = {}
    for g_idx, gname in enumerate(game_names):
        recs = []
        for f_idx in range(3):
            pot = float(rng.uniform(4.0, 16.0))
            spr = float(rng.uniform(0.8, 6.0))
            stack = pot * spr
            d_unit = np.array([pot * 0.96, pot * 0.94], dtype=np.float64)
            gain = rng.uniform(-0.2, -0.01, size=2)
            risk = rng.uniform(0.05, 0.8, size=2)
            bounty = rng.uniform(0.1, 2.5, size=2)
            w0 = d_unit / 2.0
            l0 = -d_unit / 2.0
            before = w0 + (1.0 + gain) * d_unit * spr * 0.999
            w1 = before + (bounty + 0.001 * spr * (1.0 + gain)) * d_unit
            l1 = l0 - (1.0 + risk) * d_unit * spr
            prices = np.stack([w0, l0, w1, l1, before], axis=-1)  # (2, 5)

            hand_rng = rng.uniform(0.05, 1.0, size=(2, ev.NC)).astype(np.float32)
            hand_rng /= hand_rng.max(axis=1, keepdims=True)
            reach = hand_rng.copy()
            solved = rng.uniform(0.15, 0.85, size=(2, ev.NC)).astype(np.float64)
            pt = pot_types[(g_idx + f_idx) % len(pot_types)]
            kind = np.eye(4, dtype=np.float32)[pot_types.index(pt)]

            d_one = {
                "prices": prices[None, :, :],
                "pot": np.array([pot], dtype=np.float64),
                "stack": np.array([stack], dtype=np.float64),
                "spr": np.array([[spr, spr]], dtype=np.float64),
                "range": hand_rng[None, :, :],
                "share": solved[None, :, :],
                "kind": kind[None, :],
            }
            corr_bb, _ = target_net.predict(d_one)
            base = money_mod.formula(solved[None, :, :], prices[None, :, :], d_one["spr"])
            money_val = base + corr_bb + bias_bb + rng.standard_normal(base.shape) * noise_bb

            recs.append(
                {
                    "type": "example",
                    "job": 100 + g_idx,
                    "index": f_idx,
                    "pot_bb": pot,
                    "stack_bb": stack,
                    "rake_pct": 0.0,
                    "rake_cap_bb": 0.0,
                    "pot_type": pt,
                    "range": hand_rng.tolist(),
                    "reach": reach.tolist(),
                    "value": solved.tolist(),
                    "money": {
                        "prices": prices.tolist(),
                        "value": money_val[0].tolist(),
                    },
                }
            )
        recs_by_game[gname] = recs
    return recs_by_game


def _write_test_tree(root_dir: Path, recs_by_game: dict):
    for gname, recs in recs_by_game.items():
        gdir = root_dir / gname
        gdir.mkdir(parents=True, exist_ok=True)
        with open(gdir / "solved.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")


class TestPayoutNetFormat(unittest.TestCase):
    def test_parse_real_v1_bin(self):
        self.assertTrue(V1_BIN.is_file(), f"Missing shipped net: {V1_BIN}")
        net = ev.PayoutNetBin.load(V1_BIN)
        self.assertEqual(len(net.members), 5)
        self.assertIn("relu 64", net.note)
        self.assertEqual(net.limits.shape, (4, 2))
        self.assertGreater(net.limits[3, 0], 0.0)
        for i in range(3):
            self.assertLessEqual(net.limits[i, 0], 0.0)
            self.assertGreaterEqual(net.limits[i, 1], 0.0)
        # Verify hand & head dims
        for hand_layers, head_layers in net.members:
            self.assertEqual(hand_layers[0][0].shape, (8, 64))
            self.assertEqual(hand_layers[1][0].shape, (64, 24))
            self.assertEqual(head_layers[0][0].shape, (69, 64))
            self.assertEqual(head_layers[1][0].shape, (64, 64))
            self.assertEqual(head_layers[2][0].shape, (64, 7))

    def test_rejects_corrupt_binaries(self):
        good = _make_gtoleaf1_bytes(members=1, width=8, pool=4)
        # Bad magic
        with self.assertRaises(ev.PayoutNetFormatError):
            ev.PayoutNetBin.from_bytes(b"BADMAGIC" + good[8:])
        # Truncated body
        with self.assertRaises(ev.PayoutNetFormatError):
            ev.PayoutNetBin.from_bytes(good[:-4])
        # Trailing bytes
        with self.assertRaises(ev.PayoutNetFormatError):
            ev.PayoutNetBin.from_bytes(good + b"\x00\x00\x00\x00")
        # NaN in weights
        bad_nan = bytearray(good)
        bad_nan[-4:] = struct.pack("<f", float("nan"))
        with self.assertRaises(ev.PayoutNetFormatError):
            ev.PayoutNetBin.from_bytes(bytes(bad_nan))
        # Limits leaving out 0 for chips game
        hdr = json.dumps({
            "payout_nets": [{"hand": [8, 8, 4], "head": [29, 8, 8, 7]}],
            "limits": [[0.1, 0.5], [0.0, 1.0], [0.0, 1.0], [0.1, 10.0]],
        }).encode("utf-8")
        with self.assertRaises(ev.PayoutNetFormatError):
            ev.PayoutNetBin.from_bytes(ev.MAGIC + struct.pack("<I", len(hdr)) + hdr)

    def test_fixture_exact_parity(self):
        net = ev.PayoutNetBin.load(FIXTURE_BIN)
        fix = json.loads(FIXTURE_JSON.read_text(encoding="utf-8"))
        pot, stack = float(fix["pot"]), float(fix["stack"])
        spr = stack / pot
        d_fix = {
            "prices": np.array([fix["prices"]], dtype=np.float64),
            "pot": np.array([pot], dtype=np.float64),
            "stack": np.array([stack], dtype=np.float64),
            "spr": np.array([[spr, spr]], dtype=np.float64),
            "range": np.array([fix["range"]], dtype=np.float32).reshape(1, 2, ev.NC),
            "share": np.array([fix["share"]], dtype=np.float64).reshape(1, 2, ev.NC),
            "pot_type": np.array([ev.POT_TYPES[int(fix["pot_type"])]]),
            "kind": np.eye(4, dtype=np.float32)[[int(fix["pot_type"])]],
        }
        _, py_share = net.predict(d_fix)
        want = np.array(fix["want"], dtype=np.float32).reshape(1, 2, ev.NC)
        self.assertLess(float(np.max(np.abs(py_share - want))), 1e-5)

        # Live Rust parity check when solve-cli is built
        cli = ev._default_solve_cli()
        if cli:
            res_fix = ev.check_rust_parity(FIXTURE_BIN, net, d_fix, cli, tol=1e-5)
            self.assertEqual(res_fix["status"], "PASS", res_fix)
            self.assertLess(res_fix["max_abs_share"], 1e-5)
            self.assertLess(res_fix["max_abs_bb"], 1e-5)

            v1 = ev.PayoutNetBin.load(V1_BIN)
            res_v1 = ev.check_rust_parity(V1_BIN, v1, d_fix, cli, tol=1e-5)
            self.assertEqual(res_v1["status"], "PASS", res_v1)
            self.assertLess(res_v1["max_abs_share"], 1e-5)
            self.assertLess(res_v1["max_abs_bb"], 1e-5)

    def test_chips_game_is_zero(self):
        v1 = ev.PayoutNetBin.load(V1_BIN)
        pot, stack = 5.0, 10.0
        spr = stack / pot
        p = pot * np.array([0.5, -0.5, 2.5, -2.5, 0.5 + 0.999 * spr], dtype=np.float64)
        d_chips = {
            "prices": np.array([[p, p]], dtype=np.float64),
            "pot": np.array([pot], dtype=np.float64),
            "stack": np.array([stack], dtype=np.float64),
            "spr": np.array([[spr, spr]], dtype=np.float64),
            "range": np.ones((1, 2, ev.NC), dtype=np.float32),
            "share": np.broadcast_to(np.linspace(0.05, 0.95, ev.NC), (1, 2, ev.NC)).copy(),
            "pot_type": np.array(["srp"]),
            "kind": np.array([[0, 1, 0, 0]], dtype=np.float32),
        }
        corr_bb, corr_share = v1.predict(d_chips)
        self.assertLess(float(np.max(np.abs(corr_bb))), 1e-5)
        self.assertLess(float(np.max(np.abs(corr_share))), 1e-5)


class TestMetricsAndGrouping(unittest.TestCase):
    def test_weighted_quantile(self):
        vals = np.array([10.0, 20.0, 30.0, 100.0])
        weights = np.array([0.25, 0.25, 0.45, 0.05])
        self.assertAlmostEqual(ev.weighted_quantile(vals, weights, 0.50), 20.0)
        self.assertAlmostEqual(ev.weighted_quantile(vals, weights, 0.95), 30.0)
        self.assertAlmostEqual(ev.weighted_quantile(vals, weights, 0.96), 100.0)
        self.assertEqual(ev.weighted_quantile([], [], 0.95), 0.0)

    def test_metrics_match_money_mae_bias(self):
        v1 = ev.PayoutNetBin.load(V1_BIN)
        recs_by_game = _make_synthetic_records(["start-pko-30", "ft-pko-uneven"], v1, noise_bb=0.25, bias_bb=0.10)
        with tempfile.TemporaryDirectory() as td:
            _write_test_tree(Path(td), recs_by_game)
            d = ev.load_eval_dataset([td], share_source="solved")
        fs = money_mod.formula(d["solved"], d["prices"], d["spr"])
        m_ev = ev.compute_metrics(d, fs)
        m_mo = money_mod.mae_bias(d, fs)
        self.assertAlmostEqual(m_ev["mae_cbb"], m_mo["mae_cbb"], places=6)
        self.assertAlmostEqual(m_ev["rmse_cbb"], m_mo["rmse_cbb"], places=6)
        self.assertAlmostEqual(m_ev["bias_cbb"], m_mo["bias_cbb"], places=6)
        self.assertAlmostEqual(m_ev["mae_pct"], m_mo["mae_pct"], places=6)
        self.assertGreaterEqual(m_ev["p95_cbb"], m_ev["mae_cbb"])

    def test_stage_and_group_classification(self):
        expected_stages = {
            "start-pko-30": "Start",
            "p50-pko-25": "Mid",
            "p10-pko-20": "Bubble",
            "p10-ko-25": "Bubble",
            "p10-mystery-20": "Bubble",
            "p10-pko-uneven": "Bubble",
            "ft-pko-20": "FT",
            "ft-pko-uneven": "FT",
            "e001-left1000-pko-40": "Start",
            "m010-left500-ko-25": "Mid",
            "m020-left100-mystery-18": "Bubble",
            "m030-ft6-none-12": "FT",
        }
        for name, stage in expected_stages.items():
            self.assertEqual(ev.classify_stage(name), stage, name)

        self.assertIn("Uneven PKO", ev.classify_groups("ft-pko-uneven"))
        self.assertIn("FT", ev.classify_groups("ft-pko-uneven"))
        self.assertIn("Mystery", ev.classify_groups("p10-mystery-20"))
        self.assertIn("KO", ev.classify_groups("p10-ko-25"))
        self.assertNotIn("PKO", ev.classify_groups("p10-ko-25"))
        self.assertIn("No Bounty", ev.classify_groups("m030-ft6-none-12"))


class TestAcceptanceGate(unittest.TestCase):
    def test_evaluate_gate_pass_and_reject_rules(self):
        m_v1 = {"mae_cbb": 100.0, "bias_cbb": -12.0}
        ok_parity = {"status": "PASS", "max_abs_share": 1e-7, "max_abs_bb": 2e-7, "tol": 1e-5, "error": None}

        # PASS: 80c < min(120, 85) and |15| < 40 and parity PASS
        g = ev.evaluate_gate(m_v1, {"mae_cbb": 80.0, "bias_cbb": 15.0}, ok_parity, rust_parity_mode="require")
        self.assertEqual(g["verdict"], "PASS")
        self.assertEqual(g["exit_code"], 0)

        # REJECT: beats 120c, but fails 0.85 * MAE_v1 (86 >= 85)
        g = ev.evaluate_gate(m_v1, {"mae_cbb": 86.0, "bias_cbb": 5.0}, ok_parity)
        self.assertEqual(g["verdict"], "REJECT")
        self.assertEqual(g["exit_code"], 2)

        # REJECT: beats 0.85 * MAE_v1 (130 < 0.85 * 200 = 170), but fails hard 120c cap
        g = ev.evaluate_gate({"mae_cbb": 200.0, "bias_cbb": 0.0}, {"mae_cbb": 130.0, "bias_cbb": 0.0}, ok_parity)
        self.assertEqual(g["verdict"], "REJECT")
        self.assertEqual(g["exit_code"], 2)

        # REJECT: MAE OK, but |Bias| >= 40c
        g = ev.evaluate_gate(m_v1, {"mae_cbb": 50.0, "bias_cbb": -41.0}, ok_parity)
        self.assertEqual(g["verdict"], "REJECT")
        self.assertEqual(g["exit_code"], 2)

        # REJECT: Rust parity FAIL
        bad_parity = {"status": "FAIL", "max_abs_share": 5e-4, "max_abs_bb": 1e-3, "tol": 1e-5, "error": "diff too large"}
        g = ev.evaluate_gate(m_v1, {"mae_cbb": 50.0, "bias_cbb": 0.0}, bad_parity, rust_parity_mode="auto")
        self.assertEqual(g["verdict"], "REJECT")
        self.assertEqual(g["exit_code"], 2)

        # REJECT: Rust parity SKIPPED when require is set
        skip_parity = {"status": "SKIPPED", "max_abs_share": None, "max_abs_bb": None, "tol": 1e-5, "error": "no binary"}
        g = ev.evaluate_gate(m_v1, {"mae_cbb": 50.0, "bias_cbb": 0.0}, skip_parity, rust_parity_mode="require")
        self.assertEqual(g["verdict"], "REJECT")
        self.assertEqual(g["exit_code"], 2)

    def test_cli_end_to_end_pass_and_reject(self):
        games = [
            "start-pko-30",
            "p50-pko-25",
            "p10-pko-20",
            "p10-ko-25",
            "p10-mystery-20",
            "p10-pko-uneven",
            "ft-pko-20",
            "ft-pko-uneven",
        ]
        cli = ev._default_solve_cli()
        parity_mode = "require" if cli else "skip"

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            v2_path = td_path / "leaf_net_icm_v2.bin"
            v2_path.write_bytes(_make_gtoleaf1_bytes(zero_net=True, note="synthetic v2"))
            v2_net = ev.PayoutNetBin.load(v2_path)

            # Ground truth matches v2 closely (small noise), whereas real v1 differs noticeably -> PASS!
            recs = _make_synthetic_records(games, v2_net, seed=11, noise_bb=0.02, bias_bb=0.0)
            data_dir = td_path / "data_test"
            _write_test_tree(data_dir, recs)

            md_out = td_path / "gate.md"
            json_out = td_path / "gate.json"

            # 1) PASS run
            rc_pass = ev.main([
                "--v1", str(V1_BIN),
                "--v2", str(v2_path),
                "--test", str(data_dir),
                "--share-source", "solved",
                "--rust-parity", parity_mode,
                "--parity-samples", "8",
                "--report-md", str(md_out),
                "--report-json", str(json_out),
            ])
            self.assertEqual(rc_pass, 0)
            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("**FINAL VERDICT: PASS**", md_text)
            self.assertIn("Uneven PKO", md_text)
            self.assertIn("Mystery", md_text)
            self.assertIn("Bubble", md_text)
            self.assertIn("FT", md_text)
            rep = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(rep["gate"]["verdict"], "PASS")
            if cli:
                self.assertEqual(rep["parity"]["v1"]["status"], "PASS")
                self.assertEqual(rep["parity"]["v2"]["status"], "PASS")

            # 2) REJECT run (v2 == v1 -> fails 0.85 * MAE_v1 ratio)
            rc_same = ev.main([
                "--v1", str(V1_BIN),
                "--v2", str(V1_BIN),
                "--test", str(data_dir),
                "--share-source", "solved",
                "--rust-parity", parity_mode,
                "--parity-samples", "4",
            ])
            self.assertEqual(rc_same, 2)

            # 3) REJECT run (corrupt v2.bin)
            bad_path = td_path / "corrupt.bin"
            bad_path.write_bytes(b"NOT_A_VALID_BIN")
            rc_bad = ev.main([
                "--v1", str(V1_BIN),
                "--v2", str(bad_path),
                "--test", str(data_dir),
                "--share-source", "solved",
                "--rust-parity", "skip",
            ])
            self.assertEqual(rc_bad, 2)


if __name__ == "__main__":
    unittest.main()
