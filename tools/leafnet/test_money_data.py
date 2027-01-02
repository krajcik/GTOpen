"""Unit and smoke tests for tools/leafnet/money_data.py multi-worker execution.

    python3 -m unittest tools/leafnet/test_money_data.py -v
"""

import io
import json
import os
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import money  # noqa: E402
import money_data  # noqa: E402


FAKE_BENCH_SCRIPT = r"""#!{python}
import json, os, sys, time

game_path, mode, rounds = sys.argv[1], sys.argv[2], sys.argv[3]
stem = os.path.splitext(os.path.basename(game_path))[0]
save_path = os.environ["BENCH_SAVE"]
trace_dir = os.environ.get("TEST_TRACE_DIR")
if trace_dir:
    entry = {{
        "tool": "bench",
        "stem": stem,
        "pid": os.getpid(),
        "t_start": time.time(),
        "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS"),
        "SOLVER_THREADS": os.environ.get("SOLVER_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "GTOPEN_GPU_TURN": os.environ.get("GTOPEN_GPU_TURN"),
        "BENCH_BUDGET_MB": os.environ.get("BENCH_BUDGET_MB"),
        "BENCH_LEAF_GPU": os.environ.get("BENCH_LEAF_GPU"),
    }}
delay = float(os.environ.get("TEST_DELAY_S", "0.02"))
if delay > 0:
    time.sleep(delay)

if stem in os.environ.get("TEST_FAIL_PREFLOP", "").split(","):
    with open(save_path, "wb") as f:
        f.write(b"partial-gtop")
    sys.exit(2)

with open(save_path, "wb") as f:
    f.write(f"gtop:{{stem}}:{{mode}}:{{rounds}}\n".encode("utf-8"))

if trace_dir:
    entry["t_end"] = time.time()
    with open(os.path.join(trace_dir, f"bench_{{stem}}_{{os.getpid()}}_{{time.time_ns()}}.json"), "w") as f:
        json.dump(entry, f)
"""


FAKE_SOLVE_CLI_SCRIPT = r"""#!{python}
import json, os, sys, time

# Invocations:
#   datagen leaves SAVE --leaves L --boards B --seed S --out DIR
#   datagen solve DIR --target T
assert sys.argv[1] == "datagen", sys.argv
sub = sys.argv[2]
trace_dir = os.environ.get("TEST_TRACE_DIR")
delay = float(os.environ.get("TEST_DELAY_S", "0.02"))

if sub == "leaves":
    save_path = sys.argv[3]
    args = sys.argv[4:]
    leaves = int(args[args.index("--leaves") + 1])
    boards = int(args[args.index("--boards") + 1])
    out_dir = args[args.index("--out") + 1]
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.basename(os.path.dirname(os.path.abspath(save_path)))
    n_flops = max(1, min(leaves * boards, 4))
    with open(os.path.join(out_dir, "leaves.json"), "w", encoding="utf-8") as f:
        json.dump({{"stem": stem, "count": n_flops}}, f)
    with open(os.path.join(out_dir, "inputs.jsonl"), "w", encoding="utf-8") as f:
        for i in range(n_flops):
            rec = {{"job": 1000 + i // 2, "index": i % 2, "board": f"AsKd{{i}}c", "pot_bb": 6.0, "stack_bb": 18.0, "pot_type": "srp"}}
            f.write(json.dumps(rec) + "\n")
    sys.exit(0)

if sub == "solve":
    folder = sys.argv[3]
    stem = os.path.basename(os.path.normpath(folder))
    t_start = time.time()
    if delay > 0:
        time.sleep(delay)

    inputs_path = os.path.join(folder, "inputs.jsonl")
    solved_path = os.path.join(folder, "solved.jsonl")
    done = set()
    if os.path.isfile(solved_path):
        with open(solved_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    done.add((obj["job"], obj["index"]))

    todo = []
    with open(inputs_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                obj = json.loads(line)
                if (obj["job"], obj["index"]) not in done:
                    todo.append(obj)

    fail_flop = stem in os.environ.get("TEST_FAIL_FLOP", "").split(",")
    with open(solved_path, "a", encoding="utf-8") as f:
        for k, inp in enumerate(todo):
            if fail_flop and k == min(2, len(todo)):
                # Simulate mid-line OOM truncation right before crash!
                f.write('{{"type":"example","job":999,"trunc')
                f.flush()
                sys.exit(3)
            rec = {{
                "type": "example",
                "job": inp["job"],
                "index": inp["index"],
                "board": inp["board"],
                "pot_bb": inp["pot_bb"],
                "stack_bb": inp["stack_bb"],
                "pot_type": inp["pot_type"],
                "money": {{"value": [[0.1], [-0.1]], "prices": [[3.0, -3.0, 9.0, -9.0, 8.9], [3.0, -3.0, 9.0, -9.0, 8.9]]}},
            }}
            f.write(json.dumps(rec) + "\n")
            f.flush()
    if fail_flop:
        sys.exit(3)

    if trace_dir:
        entry = {{
            "tool": "solve",
            "stem": stem,
            "pid": os.getpid(),
            "t_start": t_start,
            "t_end": time.time(),
            "solved_now": len(todo),
            "RAYON_NUM_THREADS": os.environ.get("RAYON_NUM_THREADS"),
            "SOLVER_THREADS": os.environ.get("SOLVER_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "GTOPEN_GPU_TURN": os.environ.get("GTOPEN_GPU_TURN"),
        }}
        with open(os.path.join(trace_dir, f"solve_{{stem}}_{{os.getpid()}}_{{time.time_ns()}}.json"), "w") as f:
            json.dump(entry, f)
    sys.exit(0)

sys.exit(99)
"""


def _write_exe(path, content):
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    st = os.stat(path)
    os.chmod(path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _read_traces(trace_dir):
    out = []
    for name in sorted(os.listdir(trace_dir)):
        if name.endswith(".json"):
            with open(os.path.join(trace_dir, name), encoding="utf-8") as f:
                out.append(json.load(f))
    return out


class MoneyDataHelpers(unittest.TestCase):
    def test_shard_games_disjoint_and_complete(self):
        games = [f"g{i:03d}" for i in range(13)]
        shards = money_data.shard_games(games, 4)
        self.assertEqual(len(shards), 4)
        flat = [g for s in shards for g in s]
        self.assertEqual(len(flat), len(games))
        self.assertEqual(set(flat), set(games))
        self.assertEqual(shards[0], ["g000", "g004", "g008", "g012"])

    def test_resolve_threads_per_worker(self):
        self.assertIsNone(money_data.resolve_threads_per_worker(1, None, cpu_count=48))
        self.assertEqual(money_data.resolve_threads_per_worker(6, None, cpu_count=48), 8)
        self.assertEqual(money_data.resolve_threads_per_worker(4, None, cpu_count=48), 12)
        self.assertEqual(money_data.resolve_threads_per_worker(64, None, cpu_count=48), 1)
        self.assertEqual(money_data.resolve_threads_per_worker(1, 6, cpu_count=48), 6)

    def test_build_worker_env_gpu_turn_and_budget(self):
        base = {"PATH": "/usr/bin"}
        e1 = money_data.build_worker_env(base, workers=1, threads_per_worker=None, gpu_turn="auto", for_bench=True, bench_save="/tmp/a.part")
        self.assertNotIn("GTOPEN_GPU_TURN", e1)
        self.assertNotIn("RAYON_NUM_THREADS", e1)
        self.assertEqual(e1["BENCH_LEAF_GPU"], "1")
        self.assertEqual(e1["BENCH_SAVE"], "/tmp/a.part")

        e4 = money_data.build_worker_env(base, workers=4, threads_per_worker=12, gpu_turn="auto", bench_budget_mb=14000, for_bench=True)
        self.assertEqual(e4["GTOPEN_GPU_TURN"], "0")
        self.assertEqual(e4["RAYON_NUM_THREADS"], "12")
        self.assertEqual(e4["SOLVER_THREADS"], "12")
        self.assertEqual(e4["OMP_NUM_THREADS"], "12")
        self.assertEqual(e4["BENCH_BUDGET_MB"], "14000")

        e4_on = money_data.build_worker_env(base, workers=4, threads_per_worker=8, gpu_turn="on", for_bench=False)
        self.assertNotIn("GTOPEN_GPU_TURN", e4_on)

    def test_sanitize_jsonl_repairs_truncation_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "solved.jsonl")
            lines = [
                json.dumps({"type": "example", "job": 1000, "index": 0, "v": 1}),
                json.dumps({"type": "example", "job": 1000, "index": 1, "v": 2}),
                json.dumps({"type": "example", "job": 1000, "index": 0, "v": 99}),  # dup (keep last)
                '{"type":"example","job":1001,"index":0,"cut_off',  # truncated tail without newline
            ]
            with open(p, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            n, keys, bad, dups = money_data.sanitize_jsonl(p)
            self.assertEqual(n, 2)
            self.assertEqual(keys, {(1000, 0), (1000, 1)})
            self.assertEqual(bad, 1)
            self.assertEqual(dups, 1)
            with open(p, "r", encoding="utf-8") as f:
                raw = f.read()
            self.assertTrue(raw.endswith("\n"))
            parsed = [json.loads(l) for l in raw.splitlines()]
            self.assertEqual(len(parsed), 2)
            self.assertEqual(parsed[0]["v"], 99)

    def test_progress_tracker_outputs_rates_and_eta(self):
        buf = io.StringIO()
        tr = money_data.ProgressTracker(total_games=10, resumed_games=2, resumed_flops=120, pending_games=8, out_stream=buf)
        tr.record_success(1, "m002", 60)
        out = buf.getvalue()
        self.assertIn("[w1] 3/10 m002: +60 flops (total 180)", out)
        self.assertIn("games/h", out)
        self.assertIn("flops/h", out)
        self.assertIn("ETA ", out)


class MoneyDataEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = self.tmp.name
        self.games_dir = os.path.join(self.root, "games")
        self.out_dir = os.path.join(self.root, "out")
        self.trace_dir = os.path.join(self.root, "trace")
        os.makedirs(self.games_dir)
        os.makedirs(self.out_dir)
        os.makedirs(self.trace_dir)

        self.bench = os.path.join(self.root, "fake_bench.py")
        self.cli = os.path.join(self.root, "fake_solve_cli.py")
        _write_exe(self.bench, FAKE_BENCH_SCRIPT.format(python=sys.executable))
        _write_exe(self.cli, FAKE_SOLVE_CLI_SCRIPT.format(python=sys.executable))

        self._old_env = {}
        for k in ("TEST_TRACE_DIR", "TEST_DELAY_S", "TEST_FAIL_PREFLOP", "TEST_FAIL_FLOP", "GTOPEN_GPU_TURN"):
            self._old_env[k] = os.environ.get(k)
        os.environ["TEST_TRACE_DIR"] = self.trace_dir
        os.environ["TEST_DELAY_S"] = "0.02"
        os.environ.pop("TEST_FAIL_PREFLOP", None)
        os.environ.pop("TEST_FAIL_FLOP", None)
        os.environ.pop("GTOPEN_GPU_TURN", None)

    def tearDown(self):
        for k, v in self._old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self.tmp.cleanup()

    def _make_games(self, names):
        for name in names:
            with open(os.path.join(self.games_dir, f"{name}.json"), "w", encoding="utf-8") as f:
                json.dump({"name": name}, f)

    def test_single_worker_backward_compatible(self):
        self._make_games(["g00", "g01", "g02"])
        money_data.main([
            self.games_dir, self.out_dir,
            "--bench", self.bench,
            "--solve-cli", self.cli,
            "--leaves", "2", "--boards", "2",
        ])
        for g in ("g00", "g01", "g02"):
            folder = os.path.join(self.out_dir, g)
            self.assertFalse(os.path.exists(os.path.join(folder, "game.gtop")))
            complete, n_s, n_e, valid = money_data.inspect_game_dir(folder, sanitize=False)
            self.assertTrue(complete and valid)
            self.assertEqual((n_s, n_e), (4, 4))
        traces = _read_traces(self.trace_dir)
        self.assertEqual(len(traces), 6)
        for tr in traces:
            self.assertIsNone(tr["GTOPEN_GPU_TURN"])

    def test_four_workers_parallel_dynamic_and_round_robin_no_races(self):
        for sharding in ("dynamic", "round-robin"):
            with self.subTest(sharding=sharding):
                out_sub = os.path.join(self.root, f"out_{sharding}")
                trace_sub = os.path.join(self.root, f"trace_{sharding}")
                os.makedirs(out_sub, exist_ok=True)
                os.makedirs(trace_sub, exist_ok=True)
                os.environ["TEST_TRACE_DIR"] = trace_sub
                os.environ["TEST_DELAY_S"] = "0.05"
                names = [f"m{i:03d}" for i in range(12)]
                self._make_games(names)

                money_data.main([
                    self.games_dir, out_sub,
                    "--bench", self.bench,
                    "--solve-cli", self.cli,
                    "--leaves", "2", "--boards", "2",
                    "--workers", "4",
                    "--threads-per-worker", "12",
                    "--bench-budget-mb", "12000",
                    "--sharding", sharding,
                ])

                # Every game solved exactly once, valid JSONL, zero duplicates
                for g in names:
                    folder = os.path.join(out_sub, g)
                    complete, n_s, n_e, valid = money_data.inspect_game_dir(folder, sanitize=False)
                    self.assertTrue(complete and valid, g)
                    self.assertEqual((n_s, n_e), (4, 4))
                    with open(os.path.join(folder, "solved.jsonl"), encoding="utf-8") as f:
                        rows = [json.loads(line) for line in f]
                    self.assertEqual(len(rows), 4)
                    self.assertEqual(len({(r["job"], r["index"]) for r in rows}), 4)

                traces = _read_traces(trace_sub)
                bench_traces = [t for t in traces if t["tool"] == "bench"]
                solve_traces = [t for t in traces if t["tool"] == "solve"]
                self.assertEqual(sorted(t["stem"] for t in bench_traces), names)
                self.assertEqual(sorted(t["stem"] for t in solve_traces), names)
                for t in bench_traces:
                    self.assertEqual(t["RAYON_NUM_THREADS"], "12")
                    self.assertEqual(t["SOLVER_THREADS"], "12")
                    self.assertEqual(t["OMP_NUM_THREADS"], "12")
                    self.assertEqual(t["GTOPEN_GPU_TURN"], "0")
                    self.assertEqual(t["BENCH_BUDGET_MB"], "12000")
                # Confirm actual wall-clock overlap across parallel workers
                overlaps = sum(
                    1
                    for i, a in enumerate(bench_traces)
                    for b in bench_traces[i + 1 :]
                    if a["t_start"] < b["t_end"] and b["t_start"] < a["t_end"]
                )
                self.assertGreater(overlaps, 0, "expected concurrent execution across workers")

                # Verify money.py reads multi-worker output cleanly (both parent dir and glob!)
                dirs_parent = money.expand_game_dirs([out_sub])
                dirs_glob = money.expand_game_dirs([os.path.join(out_sub, "*")])
                self.assertEqual(dirs_parent, dirs_glob)
                self.assertEqual(len(dirs_parent), 12)
                recs = money.load_records(dirs_parent)
                self.assertEqual(len(recs), 48)

    def test_resume_skips_complete_and_repairs_partial_corrupt_jsonl(self):
        names = ["g0_done", "g1_done", "g2_partial", "g3_partial", "g4_new", "g5_new"]
        self._make_games(names)

        def write_inputs(folder):
            os.makedirs(folder, exist_ok=True)
            with open(os.path.join(folder, "inputs.jsonl"), "w", encoding="utf-8") as f:
                for i in range(4):
                    f.write(json.dumps({"job": 1000 + i // 2, "index": i % 2, "board": f"AsKd{i}c", "pot_bb": 6.0, "stack_bb": 18.0, "pot_type": "srp"}) + "\n")

        def mk_solved(i):
            return json.dumps({
                "type": "example", "job": 1000 + i // 2, "index": i % 2, "board": f"AsKd{i}c",
                "pot_bb": 6.0, "stack_bb": 18.0, "pot_type": "srp",
                "money": {"value": [[0.1], [-0.1]], "prices": [[3.0, -3.0, 9.0, -9.0, 8.9], [3.0, -3.0, 9.0, -9.0, 8.9]]},
            })

        # 2 already complete games
        for g in ("g0_done", "g1_done"):
            folder = os.path.join(self.out_dir, g)
            write_inputs(folder)
            with open(os.path.join(folder, "solved.jsonl"), "w", encoding="utf-8") as f:
                for i in range(4):
                    f.write(mk_solved(i) + "\n")

        # 2 partially solved games with duplicate + truncated trailing line (Colab OOM simulation)
        for g in ("g2_partial", "g3_partial"):
            folder = os.path.join(self.out_dir, g)
            write_inputs(folder)
            with open(os.path.join(folder, "solved.jsonl"), "w", encoding="utf-8") as f:
                f.write(mk_solved(0) + "\n")
                f.write(mk_solved(1) + "\n")
                f.write(mk_solved(0) + "\n")  # duplicate
                f.write('{"type":"example","job":1001,"index":0,"truncated_oom')  # no newline!

        money_data.main([
            self.games_dir, self.out_dir,
            "--bench", self.bench,
            "--solve-cli", self.cli,
            "--leaves", "2", "--boards", "2",
            "--workers", "4",
            "--resume",
        ])

        traces = _read_traces(self.trace_dir)
        benched = sorted(t["stem"] for t in traces if t["tool"] == "bench")
        solved = {t["stem"]: t["solved_now"] for t in traces if t["tool"] == "solve"}
        self.assertEqual(benched, ["g4_new", "g5_new"])
        self.assertEqual(solved, {"g2_partial": 2, "g3_partial": 2, "g4_new": 4, "g5_new": 4})

        for g in names:
            complete, n_s, n_e, valid = money_data.inspect_game_dir(os.path.join(self.out_dir, g), sanitize=False)
            self.assertTrue(complete and valid, g)
            self.assertEqual((n_s, n_e), (4, 4))

        # Second --resume pass must be a complete no-op
        for name in os.listdir(self.trace_dir):
            os.unlink(os.path.join(self.trace_dir, name))
        money_data.main([
            self.games_dir, self.out_dir,
            "--bench", self.bench,
            "--solve-cli", self.cli,
            "--workers", "4",
            "--resume",
        ])
        self.assertEqual(_read_traces(self.trace_dir), [])

    def test_graceful_error_handling_does_not_crash_pool(self):
        names = [f"g{i}" for i in range(8)]
        self._make_games(names)
        os.environ["TEST_FAIL_PREFLOP"] = "g1"
        os.environ["TEST_FAIL_FLOP"] = "g4"

        money_data.main([
            self.games_dir, self.out_dir,
            "--bench", self.bench,
            "--solve-cli", self.cli,
            "--leaves", "2", "--boards", "2",
            "--workers", "4",
        ])

        # All 6 healthy games succeeded
        for g in ("g0", "g2", "g3", "g5", "g6", "g7"):
            complete, n_s, n_e, valid = money_data.inspect_game_dir(os.path.join(self.out_dir, g), sanitize=False)
            self.assertTrue(complete and valid, g)
            self.assertEqual((n_s, n_e), (4, 4))

        # Preflop failure cleaned up game.gtop.part
        self.assertFalse(os.path.exists(os.path.join(self.out_dir, "g1", "game.gtop.part")))
        self.assertFalse(os.path.exists(os.path.join(self.out_dir, "g1", "inputs.jsonl")))

        # Mid-flop failure sanitized truncated line and preserved the 2 valid flops
        g4_solved = os.path.join(self.out_dir, "g4", "solved.jsonl")
        self.assertTrue(os.path.isfile(g4_solved))
        with open(g4_solved, encoding="utf-8") as f:
            raw = f.read()
        self.assertTrue(raw.endswith("\n"))
        rows = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual(len(rows), 2)

    def test_stop_file_halts_run_cleanly(self):
        self._make_games(["g0", "g1", "g2", "g3"])
        with open(os.path.join(self.out_dir, "STOP"), "w", encoding="utf-8") as f:
            f.write("stop\n")
        money_data.main([
            self.games_dir, self.out_dir,
            "--bench", self.bench,
            "--solve-cli", self.cli,
            "--workers", "4",
        ])
        self.assertEqual(_read_traces(self.trace_dir), [])


if __name__ == "__main__":
    unittest.main()
