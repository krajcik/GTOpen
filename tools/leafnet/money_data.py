#!/usr/bin/env python3
"""Solve the games of money_games.mjs (or tools/stack_off/games.mjs) and their flops, for money.py.

    python tools/leafnet/money_data.py GAMES OUT --bench large_game_bench --solve-cli solve-cli
    python tools/leafnet/money_data.py GAMES OUT --bench large_game_bench --solve-cli solve-cli \
        --workers 6 --threads-per-worker 8 --bench-budget-mb 12000 --resume

Every game is solved before the flop, its pots are written out with `datagen
leaves`, and the flops are solved for chips and for the money. With `--workers 1`
(the default), while one game's flops are on the card the next game is made ready,
and both programs take turns on it with everything else that uses it (gpu_turn.rs).
With `--workers N` (N > 1), N independent workers process disjoint games in parallel
(disabling the global gpu_turn lock by default via `GTOPEN_GPU_TURN=0` and dividing
CPU threads across workers).

Games are ordered by name, already-complete games and partially solved flops are
skipped/resumed when `--resume` is active (the default), a game that fails is named
and skipped without stopping the pool, and a file named STOP in OUT ends the run
cleanly after in-flight games finish.
"""

import argparse
import glob
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import zlib


def _record_key(obj):
    """Return the unique (job, index) key of an inputs.jsonl / solved.jsonl JSON object, or None."""
    if not isinstance(obj, dict):
        return None
    job = obj.get("job")
    idx = obj.get("index")
    if isinstance(job, int) and not isinstance(job, bool) and isinstance(idx, int) and not isinstance(idx, bool):
        return (job, idx)
    return None


def _atomic_write_text(path, text):
    """Write text atomically to path using a temp file in the same directory + fsync + os.replace."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{os.path.basename(path)}.", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def sanitize_jsonl(path, require_example=False):
    """Validate and deduplicate a JSONL file in place (atomically) if corrupt/duplicate lines exist.

    Returns (valid_count, keys_set, dropped_bad, dropped_dups).
    If the file does not exist, returns (0, set(), 0, 0).
    """
    if not os.path.isfile(path):
        return 0, set(), 0, 0

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        raw = f.read()

    if not raw:
        return 0, set(), 0, 0

    bad = 0
    dups = 0
    ordered_records = []  # list of (key_or_none, normalized_line)
    key_to_pos = {}
    dirty = not raw.endswith("\n")

    for raw_line in raw.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            dirty = True
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            bad += 1
            dirty = True
            continue
        if not isinstance(obj, dict):
            bad += 1
            dirty = True
            continue
        if require_example and obj.get("type") != "example":
            bad += 1
            dirty = True
            continue
        key = _record_key(obj)
        if key is not None:
            if key in key_to_pos:
                dups += 1
                dirty = True
                ordered_records[key_to_pos[key]] = (key, stripped)
            else:
                key_to_pos[key] = len(ordered_records)
                ordered_records.append((key, stripped))
        else:
            ordered_records.append((None, stripped))

    if dirty:
        clean_text = "".join(line + "\n" for _, line in ordered_records)
        _atomic_write_text(path, clean_text)

    keys = {k for k, _ in ordered_records if k is not None}
    return len(ordered_records), keys, bad, dups


def inspect_game_dir(folder, sanitize=True):
    """Inspect a game output folder for resume status.

    Returns (complete, n_solved, n_expected, inputs_valid).
    """
    inputs_path = os.path.join(folder, "inputs.jsonl")
    solved_path = os.path.join(folder, "solved.jsonl")

    inputs_valid = False
    expected_keys = set()
    n_expected = 0
    if os.path.isfile(inputs_path):
        n_in, in_keys, in_bad, _ = sanitize_jsonl(inputs_path, require_example=False) if sanitize else _scan_jsonl(inputs_path)
        if n_in > 0 and in_bad == 0:
            inputs_valid = True
            expected_keys = in_keys
            n_expected = n_in

    if os.path.isfile(solved_path):
        n_solved, solved_keys, _, _ = sanitize_jsonl(solved_path, require_example=False) if sanitize else _scan_jsonl(solved_path)
    else:
        n_solved, solved_keys = 0, set()

    if not inputs_valid:
        return False, n_solved, 0, False

    if expected_keys:
        complete = expected_keys.issubset(solved_keys)
    else:
        complete = n_solved >= n_expected
    return complete, n_solved, n_expected, True


def _scan_jsonl(path):
    """Read-only scan matching sanitize_jsonl's return shape."""
    bad = 0
    dups = 0
    keys = set()
    count = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(obj, dict):
                bad += 1
                continue
            key = _record_key(obj)
            if key is not None:
                if key in keys:
                    dups += 1
                    continue
                keys.add(key)
            count += 1
    return count, keys, bad, dups


def resolve_threads_per_worker(workers, threads_per_worker, cpu_count=None):
    """Resolve effective threads per worker.

    When workers == 1 and threads_per_worker is None, returns None (preserve default env).
    When workers > 1 and threads_per_worker is None, divides available CPUs evenly.
    """
    if threads_per_worker is not None:
        if threads_per_worker < 1:
            raise ValueError("--threads-per-worker must be >= 1")
        return int(threads_per_worker)
    if workers <= 1:
        return None
    cpus = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    return max(1, int(cpus) // int(workers))


def build_worker_env(base_env, workers, threads_per_worker, gpu_turn="auto", bench_budget_mb=None, for_bench=False, bench_save=None):
    """Build subprocess environment for a worker's large_game_bench or solve-cli call."""
    env = dict(base_env)
    if threads_per_worker is not None:
        t = str(threads_per_worker)
        env["RAYON_NUM_THREADS"] = t
        env["SOLVER_THREADS"] = t
        env["OMP_NUM_THREADS"] = t

    if gpu_turn == "off" or (gpu_turn == "auto" and workers > 1):
        env["GTOPEN_GPU_TURN"] = "0"

    if for_bench:
        env["BENCH_LEAF_GPU"] = "1"
        if bench_save is not None:
            env["BENCH_SAVE"] = bench_save
        if bench_budget_mb is not None:
            env["BENCH_BUDGET_MB"] = str(int(bench_budget_mb))
    return env


def shard_games(games, workers):
    """Deterministic disjoint round-robin sharding of games across `workers` shards."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    return [games[i::workers] for i in range(workers)]


def format_duration(seconds):
    """Human-readable duration string for progress/ETA reporting."""
    if seconds is None or seconds < 0 or seconds == float("inf"):
        return "n/a"
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes = seconds / 60.0
    if minutes < 120:
        return f"{minutes:.1f}m"
    return f"{seconds / 3600.0:.2f}h"


class ProgressTracker:
    """Thread-safe live progress, throughput (games/h, flops/h), and ETA reporter."""

    def __init__(self, total_games, resumed_games, resumed_flops, pending_games, out_stream=None):
        self.total_games = total_games
        self.resumed_games = resumed_games
        self.resumed_flops = resumed_flops
        self.pending_games = pending_games
        self.session_done = 0
        self.session_flops = 0
        self.failed_preflop = 0
        self.failed_flop = 0
        self.t0 = time.monotonic()
        self.lock = threading.Lock()
        self.out = out_stream if out_stream is not None else sys.stdout

    def log(self, message):
        with self.lock:
            print(message, file=self.out, flush=True)

    def _rates(self, now=None):
        elapsed = max((now if now is not None else time.monotonic()) - self.t0, 1e-6)
        hours = elapsed / 3600.0
        games_h = self.session_done / hours
        flops_h = self.session_flops / hours
        remaining = max(0, self.pending_games - self.session_done - self.failed_preflop - self.failed_flop)
        eta_s = (remaining / (self.session_done / elapsed)) if self.session_done > 0 else None
        return elapsed, games_h, flops_h, remaining, eta_s

    def record_success(self, worker_id, game_name, new_flops):
        with self.lock:
            self.session_done += 1
            self.session_flops += max(0, int(new_flops))
            done_total = self.resumed_games + self.session_done
            flops_total = self.resumed_flops + self.session_flops
            elapsed, games_h, flops_h, _, eta_s = self._rates()
            prefix = f"[w{worker_id}] " if worker_id is not None else ""
            print(
                f"{prefix}{done_total}/{self.total_games} {game_name}: "
                f"+{new_flops} flops (total {flops_total}) | "
                f"{games_h:.2f} games/h, {flops_h:.0f} flops/h | "
                f"elapsed {format_duration(elapsed)} | ETA {format_duration(eta_s)}",
                file=self.out,
                flush=True,
            )

    def record_failure(self, worker_id, stage, folder, err, partial_new_flops=0):
        with self.lock:
            if stage == "preflop":
                self.failed_preflop += 1
                label = "FAILED before the flop"
            else:
                self.failed_flop += 1
                label = "FAILED on the flop"
            if partial_new_flops > 0:
                self.session_flops += int(partial_new_flops)
            prefix = f"[w{worker_id}] " if worker_id is not None else ""
            print(f"{prefix}{label}: {folder}: {err}", file=self.out, flush=True)

    def summary_line(self):
        with self.lock:
            elapsed, games_h, flops_h, _, _ = self._rates()
            done_total = self.resumed_games + self.session_done
            flops_total = self.resumed_flops + self.session_flops
            return (
                f"end: {done_total}/{self.total_games} games "
                f"({self.session_done} this run, {self.resumed_games} resumed), "
                f"{flops_total} flops (+{self.session_flops} this run), "
                f"{self.failed_preflop} failed before the flop, "
                f"{self.failed_flop} failed on the flop | "
                f"{games_h:.2f} games/h, {flops_h:.0f} flops/h | "
                f"{elapsed / 60.0:.1f} min"
            )


def make_ready(game, folder, args, threads_per_worker=None):
    """The game before the flop, then its pots' flops atomically into folder/inputs.jsonl."""
    inputs_path = os.path.join(folder, "inputs.jsonl")
    if os.path.isfile(inputs_path):
        n_in, _, in_bad, _ = sanitize_jsonl(inputs_path, require_example=False)
        if n_in > 0 and in_bad == 0:
            return
        try:
            os.remove(inputs_path)
        except OSError:
            pass

    os.makedirs(folder, exist_ok=True)
    save = os.path.abspath(os.path.join(folder, "game.gtop"))
    part_save = save + ".part"
    with open(os.path.join(folder, "log.txt"), "a", encoding="utf-8") as log:
        if not os.path.exists(save):
            # saved under another name first, so that a stopped solve is not taken for a finished one
            env = build_worker_env(
                os.environ,
                workers=args.workers,
                threads_per_worker=threads_per_worker,
                gpu_turn=args.gpu_turn,
                bench_budget_mb=args.bench_budget_mb,
                for_bench=True,
                bench_save=part_save,
            )
            try:
                subprocess.run(
                    [args.bench, os.path.abspath(game), args.mode, str(args.rounds)],
                    env=env,
                    stdout=log,
                    stderr=log,
                    check=True,
                )
            except BaseException:
                if os.path.exists(part_save):
                    try:
                        os.remove(part_save)
                    except OSError:
                        pass
                raise
            os.replace(part_save, save)

        seed = zlib.crc32(os.path.basename(folder).encode()) % 1_000_000
        tmp_leaves_dir = tempfile.mkdtemp(prefix=".leaves.", dir=folder)
        try:
            env = build_worker_env(
                os.environ,
                workers=args.workers,
                threads_per_worker=threads_per_worker,
                gpu_turn=args.gpu_turn,
                for_bench=False,
            )
            subprocess.run(
                [
                    args.solve_cli,
                    "datagen",
                    "leaves",
                    save,
                    "--leaves",
                    str(args.leaves),
                    "--boards",
                    str(args.boards),
                    "--seed",
                    str(seed),
                    "--out",
                    tmp_leaves_dir,
                ],
                env=env,
                stdout=log,
                stderr=log,
                check=True,
            )
            tmp_inputs = os.path.join(tmp_leaves_dir, "inputs.jsonl")
            n_in, _, in_bad, _ = sanitize_jsonl(tmp_inputs, require_example=False)
            if n_in == 0 or in_bad > 0:
                raise RuntimeError(f"datagen leaves produced invalid inputs.jsonl ({n_in} valid, {in_bad} bad)")
            for fname in os.listdir(tmp_leaves_dir):
                if fname == "inputs.jsonl":
                    continue
                src = os.path.join(tmp_leaves_dir, fname)
                if os.path.isfile(src):
                    os.replace(src, os.path.join(folder, fname))
            # Move inputs.jsonl last so its presence marks make_ready as atomically complete.
            os.replace(tmp_inputs, inputs_path)
        finally:
            shutil.rmtree(tmp_leaves_dir, ignore_errors=True)
    try:
        os.remove(save)
    except OSError:
        pass


def solve(folder, args, threads_per_worker=None):
    """Solve all remaining flops in folder/inputs.jsonl into folder/solved.jsonl safely.

    Sanitizes solved.jsonl before and after running solve-cli so truncated lines from
    an earlier crash/OOM never corrupt newly appended JSONL rows. Returns the total
    number of valid unique solved flops in folder/solved.jsonl.
    """
    solved_path = os.path.join(folder, "solved.jsonl")
    sanitize_jsonl(solved_path, require_example=False)
    env = build_worker_env(
        os.environ,
        workers=args.workers,
        threads_per_worker=threads_per_worker,
        gpu_turn=args.gpu_turn,
        for_bench=False,
    )
    try:
        with open(os.path.join(folder, "log.txt"), "a", encoding="utf-8") as log:
            subprocess.run(
                [args.solve_cli, "datagen", "solve", folder, "--target", str(args.target)],
                env=env,
                stdout=log,
                stderr=log,
                check=True,
            )
    finally:
        # Always repair/dedup even if solve-cli failed partway through.
        if os.path.isfile(solved_path):
            sanitize_jsonl(solved_path, require_example=False)
    n_solved, _, _, _ = sanitize_jsonl(solved_path, require_example=False)
    return n_solved


def plan_games(games, out_dir, resume=True):
    """Partition `games` into already-complete vs pending, sanitizing existing solved.jsonl on resume.

    Returns (pending, resumed_games, resumed_flops, prior_flops_by_folder).
    """
    pending = []
    resumed_games = 0
    resumed_flops = 0
    prior_flops_by_folder = {}

    for game in games:
        stem = os.path.splitext(os.path.basename(game))[0]
        folder = os.path.join(out_dir, stem)
        if resume:
            complete, n_solved, _, _ = inspect_game_dir(folder, sanitize=True)
            resumed_flops += n_solved
            prior_flops_by_folder[folder] = n_solved
            if complete:
                resumed_games += 1
                continue
        else:
            prior_flops_by_folder[folder] = 0
            for fname in ("solved.jsonl", "inputs.jsonl"):
                p = os.path.join(folder, fname)
                if os.path.isfile(p):
                    try:
                        os.remove(p)
                    except OSError:
                        pass
        pending.append((game, folder))

    return pending, resumed_games, resumed_flops, prior_flops_by_folder


def run_single_worker(pending, args, threads_per_worker, tracker, prior_flops_by_folder, stop_path):
    """Preserve original 1-ahead prefetch pipeline when --workers 1."""
    ready = queue.Queue(maxsize=1)

    def lane():
        for game, folder in pending:
            if os.path.exists(stop_path):
                break
            try:
                make_ready(game, folder, args, threads_per_worker=threads_per_worker)
            except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as e:
                tracker.record_failure(None, "preflop", folder, e)
                continue
            ready.put((game, folder))
        ready.put(None)

    producer = threading.Thread(target=lane, daemon=True)
    producer.start()

    while (item := ready.get()) is not None:
        _, folder = item
        if os.path.exists(stop_path):
            break
        before = prior_flops_by_folder.get(folder, 0)
        try:
            after = solve(folder, args, threads_per_worker=threads_per_worker)
            tracker.record_success(None, os.path.basename(folder), max(0, after - before))
        except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as e:
            after, _, _, _ = sanitize_jsonl(os.path.join(folder, "solved.jsonl"), require_example=False)
            tracker.record_failure(None, "flop", folder, e, partial_new_flops=max(0, after - before))

    if not os.path.exists(stop_path):
        producer.join(timeout=5)


def run_multi_worker(pending, args, threads_per_worker, tracker, prior_flops_by_folder, stop_path):
    """Run N parallel workers over disjoint pending games without write races."""
    n_workers = min(args.workers, len(pending))
    if n_workers <= 0:
        return

    def process_one(worker_id, game, folder):
        if os.path.exists(stop_path):
            return False
        before = prior_flops_by_folder.get(folder, 0)
        try:
            make_ready(game, folder, args, threads_per_worker=threads_per_worker)
        except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as e:
            tracker.record_failure(worker_id, "preflop", folder, e)
            return True
        if os.path.exists(stop_path):
            return False
        try:
            after = solve(folder, args, threads_per_worker=threads_per_worker)
            tracker.record_success(worker_id, os.path.basename(folder), max(0, after - before))
        except (OSError, subprocess.CalledProcessError, RuntimeError, ValueError) as e:
            after, _, _, _ = sanitize_jsonl(os.path.join(folder, "solved.jsonl"), require_example=False)
            tracker.record_failure(worker_id, "flop", folder, e, partial_new_flops=max(0, after - before))
        return True

    threads = []
    if args.sharding == "round-robin":
        shards = shard_games(pending, n_workers)

        def worker_static(worker_id, my_games):
            for game, folder in my_games:
                if not process_one(worker_id, game, folder):
                    break

        for wid, my_games in enumerate(shards):
            t = threading.Thread(target=worker_static, args=(wid, my_games), name=f"money-w{wid}")
            t.start()
            threads.append(t)
    else:
        work_q = queue.Queue()
        for item in pending:
            work_q.put(item)

        def worker_dynamic(worker_id):
            while not os.path.exists(stop_path):
                try:
                    game, folder = work_q.get_nowait()
                except queue.Empty:
                    break
                try:
                    if not process_one(worker_id, game, folder):
                        break
                finally:
                    work_q.task_done()

        for wid in range(n_workers):
            t = threading.Thread(target=worker_dynamic, args=(wid,), name=f"money-w{wid}")
            t.start()
            threads.append(t)

    for t in threads:
        t.join()


def build_arg_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("games", help="folder with one .json per game")
    ap.add_argument("out")
    ap.add_argument("--bench", required=True, help="the example program large_game_bench, built with --features gpu")
    ap.add_argument("--solve-cli", required=True)
    ap.add_argument("--mode", default="auto", help="large_game_bench's MODE")
    ap.add_argument("--rounds", type=int, default=150)
    ap.add_argument("--leaves", type=int, default=20)
    ap.add_argument("--boards", type=int, default=3)
    ap.add_argument("--target", type=float, default=0.3)
    ap.add_argument("--workers", type=int, default=1, help="number of parallel game workers (default: 1)")
    ap.add_argument(
        "--threads-per-worker",
        type=int,
        default=None,
        help="CPU threads per worker (RAYON_NUM_THREADS/SOLVER_THREADS/OMP_NUM_THREADS; default: auto cpu_count//workers when workers>1)",
    )
    ap.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="skip completed games and resume partially solved flops (default: enabled)",
    )
    ap.add_argument(
        "--gpu-turn",
        choices=["auto", "on", "off"],
        default="auto",
        help="gpu_turn.rs inter-process lock: auto disables it when workers>1 (GTOPEN_GPU_TURN=0)",
    )
    ap.add_argument(
        "--bench-budget-mb",
        type=int,
        default=None,
        help="optional BENCH_BUDGET_MB cap per worker for large_game_bench (recommended on multi-worker GPU runs)",
    )
    ap.add_argument(
        "--sharding",
        choices=["dynamic", "round-robin"],
        default="dynamic",
        help="how pending games are distributed across workers when --workers > 1 (default: dynamic)",
    )
    return ap


def main(argv=None):
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    if args.threads_per_worker is not None and args.threads_per_worker < 1:
        ap.error("--threads-per-worker must be >= 1")
    if args.bench_budget_mb is not None and args.bench_budget_mb < 1:
        ap.error("--bench-budget-mb must be >= 1")

    games = sorted(glob.glob(os.path.join(args.games, "*.json")))
    if not games:
        sys.exit(f"no games in {args.games}")

    os.makedirs(args.out, exist_ok=True)
    stop_path = os.path.join(args.out, "STOP")
    threads_per_worker = resolve_threads_per_worker(args.workers, args.threads_per_worker)

    pending, resumed_games, resumed_flops, prior_flops_by_folder = plan_games(games, args.out, resume=args.resume)
    tracker = ProgressTracker(
        total_games=len(games),
        resumed_games=resumed_games,
        resumed_flops=resumed_flops,
        pending_games=len(pending),
    )

    eff_gpu_turn = "off" if (args.gpu_turn == "off" or (args.gpu_turn == "auto" and args.workers > 1)) else "on"
    budget_note = f", bench_budget_mb={args.bench_budget_mb}" if args.bench_budget_mb is not None else ""
    threads_note = str(threads_per_worker) if threads_per_worker is not None else "default"
    tracker.log(
        f"plan: {len(games)} games ({resumed_games} complete, {len(pending)} pending, {resumed_flops} solved flops) | "
        f"workers={args.workers}, threads/worker={threads_note}, gpu_turn={eff_gpu_turn}, "
        f"sharding={args.sharding}, resume={args.resume}{budget_note}"
    )

    if pending:
        if args.workers == 1:
            run_single_worker(pending, args, threads_per_worker, tracker, prior_flops_by_folder, stop_path)
        else:
            run_multi_worker(pending, args, threads_per_worker, tracker, prior_flops_by_folder, stop_path)

    tracker.log(tracker.summary_line())


if __name__ == "__main__":
    main()
