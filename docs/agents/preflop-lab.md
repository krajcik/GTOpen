# Preflop Lab

The game settings, the HTTP API, the ready-made charts and how to run a study. Part of the notes for agents; the rules for every change are in [AGENTS.md](../../AGENTS.md).

## Game settings and HTTP API

All POST bodies/responses are JSON. Request bodies reject unknown keys with
a 422 (a misspelled field used to be silently defaulted into a different
game). Config shape (see `PreflopConfig` in
`crates/solver/src/preflop/mod.rs`):

```json
{"positions":["UTG","HJ","CO","BTN","SB","BB"],"stack":100.0,
 "posts":[0,0,0,0,0.5,1.0],"ante":0.0,"limp":true,
 "open_raises":[2.5],"raise_mults":[3.0],"max_raises":4,"add_allin":false,
 "rake_pct":5.0,"rake_cap":10.0,"no_flop_no_drop":true,
 "realization":"calibrated","call_only_seats":[],
 "open_raises_by_seat":null,"raise_mults_by_seat":null}
```

- The Preflop Lab form takes every amount in bb, the blinds too (small blind
  0.4 and big blind 1 for $2/$5). Saved scenarios from before 2026-11-16 hold
  the stakes in `smallBlind` / `bigBlind` (2 and 5); only their ratio is used,
  so both convert to the same `posts`. API config remains normalized. Old saves retain their
  original posts. Call action `to` remains the total, while UI labels show
  the incremental call/completion, excluding antes. Every UI size is in bb:
  a raise shows its total ("3-bet 11 bb") with the multiple of the raise
  it faces as a note in brackets ("2.75x", or "3x + callers" when
  `caller_extra` added the callers' money); `web/js/preflop_actions.js`,
  `node tools/test_preflop_actions.mjs`.
- Built-in scenarios for poker sites (`web/js/preflop_sites.js`,
  `node tools/test_preflop_sites.mjs`): one scenario per stake for CoinPoker,
  GGPoker, PokerStars, WPT Global, iPoker and Winamax, made from one row per
  stake (`SITES`: blinds, rake percent, and the cap in the site's money as
  its own rake page lists it for five or more players; the scenario's cap is
  that in bb). The comment over each site says where its numbers come from
  and what is a choice of ours (the raise sizes everywhere; WPT Global's 100
  bb and no limps). A scenario with a `site` is listed under that site's name in the
  Scenario box (`renderScenarios`), the others under "built-in". Sites change
  their rake: when one does, change its rows and say so in the change log.
  A table's own rules (an ante, a forced straddle) are best read off a
  screenshot of the lobby or table, not an old hand history.
- Rake type (the form's "Rake type", `web/js/preflop_rake.js`,
  `node tools/test_preflop_rake.mjs`): No Flop, No Drop is the default
  (`no_flop_no_drop: true`); Full is `no_flop_no_drop: false` and rakes every
  pot; GG Network is `no_flop_no_drop: true` plus `rake_threebet: true`, which
  rakes a preflop fold-out once the line had a 3-bet or more (`PNode.raises
  >= 2`, open = raise 1), on the matched pot only. Any raise counts, including
  an all-in too small to reopen the betting. Postflop pots are raked the same
  way under all three. GG games save as `GTOPREFLOPB` (preflop v11, a superset
  of the splash v10), which older binaries refuse; the page asks for a restart
  before building one (`unsupportedPreflopFeatures` in `web/js/version.js`:
  GG Network rake alone needs server level 21, the new raise sizes and a big
  blind ante need 8 and a splash pot 12), never sends `rake_threebet` with
  `no_flop_no_drop: false`, and with rake 0 (including ICM's forced zero)
  sends the plain No Flop, No Drop game, which needs neither the restart nor
  the `GTOPREFLOPB` format.
- Seat names come from the page (`positionsFor` in `web/js/seat_names.js`,
  `node tools/test_seat_names.mjs`); the engine treats them as plain labels.
  The seat before HJ is `LJ` (UTG when it is the first seat). Up to 1.14.3 it
  was `MP` at 7 and 8 players, and older saves, sessions and scenarios still
  say so: the page reads them as LJ on arrival (`readSeatView`,
  `readSeatGame`, `readSeatScenario`, hooked in `web/js/api.js`), nothing on
  disk changes. Nine players keep MP (the seat before LJ). The straddling
  seat shows as "UTG (str)" in the Preflop Lab's results and in Browse's
  preflop boxes (`straddleLabel`); that is display only, because the page
  tells seats apart by name.
- `max_raises` counts ALL raises (open=1 … 5-bet=4). Re-raise TO = to_call ×
  mult, min-raise clamped; sizes ≥ `allin_threshold` of the stack become
  jams (API default 0.85). The form sets it with "Jam if a raise commits
  over [30] % of stack": 30 for new games and the built-in scenarios, sent a
  hair above (0.300000001) so a raise to exactly 30% stays a raise; empty
  sends 1 (off); a scenario saved before the box existed keeps 85
  (`web/js/preflop_jam.js`, `node tools/test_preflop_jam.mjs`).
- The last raise `max_raises` allows can never be re-raised, the all-in
  included, so it always sees a flop when called and a solve raises hands it
  would otherwise call with. To study a raise, allow one more than it; with
  the jam rule that extra raise is usually just an all-in. See "The raise
  cap" in `docs/technical_reference.md`.
- Per-seat overrides: `open_raises_by_seat`/`raise_mults_by_seat` (len-6 lists
  of lists; empty inner list = use global). Lets one seat explore a size menu
  while others stay pinned. `call_only_seats` bans raising for listed seats.
- `realization`: new UI scenarios use "leafnet" with `leaf_net: "v4"`
  ("learned flop values", on by default since 2026-11): the balanced model
  plus a net's correction at heads-up flop leaves, trained on exact flop
  solves. Since 1.56.0 a new game without tournament payouts also names
  `leaf_net_3p: "v1"`, the three-player leaf net (`preflop/leaf3.rs`,
  `tools/leafnet3`), which corrects the check-down value of flops three
  players see; such a game saves as `GTOPREFLOPC` (v12). The page sends it
  only to a server of level 29 or more (`createLeafNet` in
  `web/js/preflop_leafnet.js`, `node tools/test_preflop_leafnet.mjs`), and a
  loaded game keeps what it names, so older saves stay check-down games.
  Four or more players on a flop are still a check-down. Since 1.70.0 a new
  game WITH tournament payouts names `leaf_net_icm: "v1"`, the payout net
  (`preflop/leaf_icm.rs`, `gpu/leaf_icm.cu`, trained by
  `tools/leafnet/money.py`), which corrects two-player flops for what prizes
  and bounties change and is exactly zero for chips; such a game saves as
  `GTOPREFLOPE` (v14) and needs a server of level 38. The card test is
  `leaf_tests`; change the processor and the card code together.
  Through the API a game can also use "balanced"
  (relative class priors, pot-conserving HU shares, explicit configured
  rake, charged once on the pot at the flop). Neither is a newly trained
  rake-free model. "calibrated" retains embedded training rake;
  "static" (the API omission default) and "raw" retain legacy behavior.
  See `docs/preflop_balanced_model.md`. Optional `fourbet_mults` and
  `fourbet_mults_by_seat` split later raises from the 3-bet menu; omission
  retains the original all-round multiplier inheritance. These features
  save as v4, which older binaries refuse.
- Sizes that follow the action (all off unless set; the UI's built-in
  scenarios turn them on): `limper_extra` (bb added to every open per limper
  already in), `caller_extra` (1 = a re-raise adds what the callers of the
  raise it faces put in: 3x an open of 3 over two callers is 9 + 3 + 3),
  `raise_mults_oop` / `fourbet_mults_oop` (multipliers for a seat that acts
  before the raiser on the flop; a seat's own by-seat list still wins). The
  number of sizes per spot is unchanged. Such games save as v7. See "Sizes
  that follow the action" in `docs/preflop_balanced_model.md`; tests in
  `crates/solver/tests/preflop_situational_sizing.rs` and
  `node tools/test_preflop_sizing.mjs`.
- Antes: `ante` is dead money from every seat, `bb_ante` (default 0) dead
  money from the big blind alone (the form's "Paid by" choice). Both are paid
  on top of the stack. Compare what seats BET with `ante_of(seat)` taken off,
  never raw `invested`. A big blind ante saves as v8. See "Antes and the big
  blind ante" in `docs/technical_reference.md`; tests in
  `crates/solver/src/preflop/bb_ante_tests.rs` and
  `node tools/test_preflop_ante.mjs`.
- Splash pots: `splash` (default 0, the form's Splash box) is money the card
  room adds to the pot before the deal. No seat pays it: it is in every
  node's `pot` and in no seat's `invested`, so never rebuild a pot by summing
  `invested` (use the node's `pot`, or `pot_of`). The winner of the hand
  takes it, a preflop fold-out included; it is raked with the pot; not with
  ICM. Saves as `GTOPREFLOPA` (v10). See "Splash pots" in
  `docs/technical_reference.md`; tests in
  `crates/solver/src/preflop/splash_tests.rs` and
  `node tools/test_preflop_splash.mjs`.
- Bounties: `icm.bounties` (`{seats, elsewhere, paid, start?}`, the payouts'
  unit; the form counts in starting bounties) adds the bounties taken and a
  chip share of the ones left to every ICM outcome (`icm/bounty.rs`,
  `Endings` in `preflop/icm.rs`). `EquityTable` counts a tie as half a win,
  which pays half a bounty that nobody won: two-player all-ins take the split
  apart with `TieTable`, on the CPU in `icm_add_split`, on the GPU in
  `pf_icm_split`. Any new kernel that prices an all-in must do the same.
  Saves as `GTOPREFLOPD` (v13). After the flop `PostflopIcm.bounties` does
  the same in `IcmPricer` for two and three players (`takers` says who won
  the busted player's last chips). Not in My Hands yet.
  See "Bounties" in `docs/technical_reference.md`; tests in
  `crates/solver/src/preflop/icm/tests.rs` and
  `node tools/test_preflop_bounties.mjs`.
- New games use `coupled_deck_v1` for 3+ live-player leaves: 1,024 deterministic
  latent-strength samples (seed 90210), whole-pot shares net configured rake,
  no positional realization multiplier. This is not a shared physical deal;
  overlapping premium ranges still expose large card-removal errors. Do not
  claim full multiway postflop solving or exact equity. Legacy saves retain
  `legacy_product`; RE-SOLVE preserves that model. Build a fresh game to change
  models. V2 saves require model metadata and are refused by old binaries.

## Oversize CPU games: storage contract (proposal, not implemented)

The `poker-bot` seed 9001 pilot (1d9746706, base, holdout_bounty_aggro,
extended, hand 1) replays call, 270, call, 945, 2268, 9985, call into a
24,043-chip pot. `PreflopSolver::new` has no storage parameter. Its two
`Arena`s expose contiguous slices, `nodes` is a public `Vec<PNode>`, and
ICM builds terminal payouts before the arenas. Switching only the menus,
raising `PREFLOP_MAX_*`, or mapping two files without bounding dirty pages
cannot establish a working-set limit. A truncated estimate is not admission.

A Linux x86-64 allocation probe at 84ed3f647 with the boxed ICM continuation
built subtrees separately, subdividing above 100,000 nodes or 150 MB. Of
34,118,032 nodes, 11,846 prefix decisions used the same action/state functions
outside `build`. The probe allocated both `Arena`s in 26,732 pairs, writing
at 4 KiB intervals. These are aggregate bytes, **not** a simultaneous peak:

| Storage | Bytes | Basis |
| --- | ---: | --- |
| Two f32 tables | 46,127,577,912 | payload; 48,048,080,896 usable in the partitioned allocations only |
| Nested node vectors and strings | 5,938,714,208 | mimalloc usable size, including 420,997,158 over requested capacity |
| Node headers | 5,458,885,120 | 160 per node, exact capacity assumed |
| Child indices and subtree masks | 272,944,252 | one u32 per edge and one per node |

That gives 57,798,121,492 bytes before ICM, spare top-level capacity, allocator
metadata, nets or traversal scratch. Even the f32 payload alone exceeds RAM.
The probe's 245,960 KiB peak RSS is for sequential batches, not a solve.

On this revision, 2,259,270 of 17,901,306 terminals qualify for a stack-off.
Moving the optional continuation out of line shrinks each terminal header
from 184 to 80 bytes, with a 112-byte usable allocation only when present.
At exact capacity that saves 1,608,697,584 bytes before allocator metadata.
This is a layout calculation, not measured ICM peak savings; recompute with
the number of **unique** terms on revisions that share settlements.

**Windows admission: reject before allocation.** Even if all 34,254,135,296
physical bytes were available, the existing node guard allows at most
10,845,539 nodes. At af36ae738, `TreeEstimate::temporary_table_bytes()` is
`None` for a truncated count (unknown, not zero). The full count gives
5,765,947,239 entries per arena, above `u32::MAX`, hence 42.96 GiB of files,
not an RSS limit. The only ready volume had 20.24 GiB free at the reported
22:40 UTC check: about 22.72 GiB short even before metadata or other spill.
Recheck both resources at admission; do not raise limits or attempt to
reserve the files on that snapshot.

Add a **separate** `BoundedPreflopSolver::plan(&cfg, budget)` returning a
checked plan for logical, resident, peak scratch and disk bytes, followed by
`BoundedPreflopSolver::new(cfg, eq, plan, scratch_dir)`. Leave the existing
constructor, public fields and save formats intact. The adapter needs fallible path/child and node reads instead
of indexing `nodes`, iteration with cancellation, profiles, closing focus,
joint all-in queries, frequencies, action values and ICM scaling. A failed
read, write or reservation must stop the solve, not return a partial policy.

- Proposed process ceiling: the lesser of 14 GiB and 75% of available RAM.
  Allow up to 4 GiB for both f32 page caches together, 4 GiB for tree/edge
  pages, and 6 GiB for everything else including ICM construction, allocator
  slack, equity, nets, thread scratch and the caller. Shrink caches or reject
  before allocating if reservations cannot fit.
- Preallocate local scratch for both full tables plus checked page rounding,
  indices, tree and ICM spill; verify free space before building, and remove
  on drop/error. Pin disjoint blocks during traversal, write dirty pages back
  before reuse, and stream discounting and snapshots without full-size copies.
  Keep exact f32 bits, original DFS/action order, all deals, ICM/PKO and
  frequency sampling. Check small games against the resident implementation
  after forced eviction, including zero reaches and interrupted writes.
- Only after integration and admission: run this hand alone in release
  without smoke or a time limit. Use the Windows job runner for the actual
  resource (CPU or CUDA), not both. Record both revisions, actual device,
  peak working set and private bytes, elapsed time and last completed action.
  A storage probe is not a completed hand.

## Endpoints

Endpoints (prefix `/api/preflop/`): `estimate` (tree size preflight), `spot`
(build), `solve` `{"iterations":N}` (stops early when `gap_total` — the BR
gaps summed over the seats still LEARNING; a frozen/ruled seat's gap is its
bleed and never converges — drops below `target_gap`), `status`
(state/iteration/per-seat `gaps`+`evs` in bb/hand/`hero`/`frozen`;
`realization_note` is non-empty when "calibrated" could not load its fit and
the HU game was priced with the static model; `multiway_equity_model` identifies
the active continuation version), `session` (GET: the live game —
config, seats, iteration, hero/frozen, state), `stop` (returns at once; the
solve then ends with one last accuracy check, so `gaps` and
`accuracy_iteration` belong to the strategies it leaves; until `state` leaves
"running", `status` has `stopping: true` and, during that check, `phase:
"final_check"`; a build or load over a running solve skips the check),
`node` `{"path":[i,j,...]}` (action indices; returns actor, actions+freqs,
`strategy` as na×169 action-major flat array, per-class reach), `generate`
`{"seat":i,"stats":{...},"name":"..."}` (stat-driven profile from the CURRENT
solved equilibrium — solve a baseline first; returns `profile` + `implied`
readback), `table` `{"seats":[{"frozen":bool,"profile":obj|null}...]}` (rule
seats; a table where all non-hero seats are ruled makes a plain solve = hero
max-exploit; 409 while running), `hero`, `lock`/`unlock`, `save`/`load`/`saves`
(named baselines — save solved baselines, reloading beats re-solving),
`export` (send a HU flop node to the postflop solver).

`HudStats` for `generate`: `vpip, pfr, threebet, fold_to_3bet, squeeze,
fourbet?, flatten` (naiveté 0..1), `raise_size` ("min"/"max"), and measured
overrides `cont_vs_raise?` / `cont_squeeze?` (use these — the VPIP-derived
blend can't express sticky pools). Class order for 169-vectors: index
`= hi*13+lo` for suited, `lo*13+hi` for offsuit, and `rank*14` for pairs; see
`class_parts()` in `crates/solver/src/preflop/equity.rs`.

Archetypes (GET `/api/preflop/archetypes`) include the built-in generated
ones and the measured "Data · <type>" entries from `cache/archetypes.json`
(seven preflop types × optional `· station` / `· folder` postflop
modifiers; see `docs/player_types.md`). `HudStats` also takes the first-in
rates `open_raise?` / `open_limp?` and the vs-limpers rates `iso_raise?` /
`limp_behind?` (percent); blank falls back to PFR and VPIP − PFR, which
over-limps regs. Range ORDER comes from `preflop/reference.rs` (a clean
9-max reference solve: open / call / 3-bet propensity per class, regenerate
with `cargo run --release -p solver --example reference_order`), blended
toward raw card appeal by naiveté — never from the current solve.

The player-model editor paints these ranges by hand ("The ranges this player
plays"). Its brush is a mix: a percent each for call, raise and jam, the rest
folds (checks where checking is free), and a click or drag gives every hand
exactly that mix. A name (FOLD / CALL / RAISE / JAM) sets a brush that only
does that; right-click copies a hand's mix into the brush. A `BucketPolicy`
already stores `call` / `raise` / `jam` per class, so this is page-only
(`web/js/preflop_brush.js`, `node tools/test_preflop_brush.mjs`).

## Pre-solved GTO charts (Range Lab data)

The Preflop Lab's "Ranges from" choice can walk ready-made charts instead of
solving. The app calls them "Pre-solved GTO charts" everywhere a user reads
(never "Range Lab", which nobody outside the project knows, and no longer
"Canonical GTO charts"); the other choice reads "GTOpen's solver (Leafnet
model)". The charts come from
Pan's Range Lab trainer and code names keep `rangelab`
(`web/js/rangelab_ref.js`, `crates/server/src/rangelab.rs`). The data
is private and is NEVER committed (this repo is public): the
server reads `data.js` / `cash-data.js` / crawl JSON from `cache/rangelab/`
(gitignored) and `../Range Lab/` (`X:\Dev\Range Lab`), or the `;`-separated
folders in `GTOPEN_RANGELAB_DIR`, and reloads when those files change.
Endpoints: GET `/api/preflop/rangelab` (files, games, open sizes/stages with
their depths), `rangelab/node {tag, variant, depth, path, extend?}` (the charts
walked as a preflop tree, shaped like `/api/preflop/node`; seats without a
chart fold when later charts assume it, `extend` follows those folds and
returns the longer `path`) and `rangelab/export {…, rake_pct, rake_cap}` (a
heads-up flop in the `/api/preflop/export` shape). A seat folded that way has
`forced: true` in the history; the ribbon shows it as "no chart" / "Auto-fold"
with a tooltip saying why. The app no longer shows a chart under a solved grid;
the endpoints that served it remain for scripts: POST `rangelab/situations
{tag, variant, depth}`, `rangelab/spot {id}` (actions, `strategy` na×169 in
GTOpen class order, `ev_loss` in bb, `reach`) and `rangelab/match {tag,
players, line:["F","R",…], stack, open_to?}` (same kind-only action history,
then nearest open size and depth). Charts are
8-max cash (10% live rake; straddle game), 9-max chip-EV and 8-max ICM
tournaments, so they are a shape reference, not the same game as a GTOpen solve.

## The standard study recipe (used for everything in gtopen-studies)

Recent study outputs and a findings summary live in
`C:\Storage\dev\coinpoker\gtopen-studies\` (Windows) — read `FINDINGS.md` there
before redoing analysis that already exists.

1. Build the villain-realistic tree; solve a baseline (~400-500 iters); SAVE it.
2. `generate` per-seat profiles from the baseline (use per-seat measured stats —
   position-blind averages produce identical villains, a known trap).
3. `table` to rule all non-hero seats → `solve` (≈best response, fast) →
   read `status.evs[hero]` and walk `node` for ranges.
4. Iterate hero seats; reload the saved baseline before regenerating profiles.

Do not read strategy off a rare line. `node` returns `branch_probability` (how
often the line comes up) and each `history` step's action frequencies. Behind a
step taken under 0.1% of the time, or below a `branch_probability` of 1e-6, the
ranges are not solved (two solves of one game differ by tens of points there);
below 1e-4 they are rough. The UI marks these spots (`web/js/preflop_reach.js`,
`node tools/test_preflop_reach.mjs`). To study such a line, rule the seat with
a profile or lock that takes the action and solve again. The UI has no control
for point locks, so its "How to study this line" steps (beside the title of a
spot that is not solved; `web/js/preflop_study.js`, `node tools/test_preflop_study.mjs`)
use a player model only: they name the editor tab, brush and stat for the
step, and the user does them.

Caveats to carry into any writeup: EVs vs frozen profiles are ceilings;
calibrated HU realization is pessimistic on no-initiative flatting (call ranges
are the soft numbers; folds and value-raises are robust); ordinary villain fold-vs-raise remains fixed per bucket/band. New app-generated
profiles learn responses from 25% of stack, so keep HERO off for joint solves.
Adaptive-seat gaps respect their fixed actions; fully fixed/frozen gaps remain
bleed. Historical fully fixed results and old saves keep their original model.
See `docs/preflop_modeling_fix.md`; the Data sample is online, not live casino.

## Large-tree memory model (`seed 9001` / 34M-node 8-max PKO)

- `PreflopSolver::new` and `TreeEstimate::evaluate_admission` share
  `TreeEstimate::select_storage(profile, policy)`, which picks the first
  storage mode that fits the host's resident RAM ceiling (60% of available RAM)
  and temporary volume headroom without loosening admission checks:
  1. `Heap` (`f32` arenas in RAM) — bit-exact default for all small/medium
     games (and any game with `< 256 MiB` of f32 arenas).
  2. `File` (`f32` arenas on temporary mmap files) — bit-exact when both RAM
     and temp disk hold f32 tables.
  3. `CompactHeap` / `CompactFile` (`crates/solver/src/preflop/compact_arena.rs`,
     test override `PREFLOP_COMPACT_ARENA=1`) — quantized regrets (7-bit
     log-magnitude for `na == 2`, 8-bit log-magnitude for `na >= 3`, with
     per-action-node `pos_scale`/`neg_scale` in RAM) and strategy sums (12-bit
     log-weight + `p0` for `na == 2`, `na` bytes/hand for `na >= 3`, with
     per-action-node `w_max` in RAM) using deterministic unbiased rounding.
     DCFR discounting multiplies only the per-node scales in RAM (zero disk I/O
     and zero repeated rounding).
- Tree, ICM, and LeafNet resident RAM are reduced alongside the tables:
  - `PAction` is 16 B (`ActionKind` 1 B + `label_meta` 1 B + `to: f64`, zero
    heap `String`s; `PAction::label()` formats on demand).
  - `PNode` is 88 B using 8-byte `ThinSeats<T>` (`Arc`-deduplicated `invested`,
    `r`, `posf` via `BuildCache`) and 8-byte `ThinSidePots` (`None` when
    single-pot).
  - `IcmTables` stores `Term` / `StackOff` / `split` in flat pools (zero
    per-term heap `Vec`s) and `CountWalk` mirrors the 2M-slot direct-mapped
    deduplication cache.
  - `refresh_leaf_values` streams reached HU flop terminals in chunks of
    `LEAF_PRED_CHUNK = 2048` and reuses `st.corr` / `st.latest` in place.
- Recorded `seed 9001` budget (34,118,032 nodes, 16,216,726 action nodes,
  639,317 HU leafnet terminals, 8-max PKO) on `poker-rtx` (17.5 GiB free RAM,
  10.50 GiB 60% limit, 18.30 GiB free C:):
  - Before (`31fd7f8ab`): 25.10–25.70 GiB resident RAM, 42.96 GiB (43.46 GiB w/
    headroom) disk — rejected.
  - After: 8.83 GiB (2T) / 9.82 GiB (16T) resident RAM, 9.01 GiB (9.46 GiB w/
    headroom) disk — admitted under `CompactFile`.
- Relevant tests: `cargo test --release -p solver --lib preflop::stacks_tests`,
  `cargo test --release -p solver --lib preflop::icm::tests`,
  `cargo test --release -p solver --lib preflop::leaf_model`,
  `cargo test --release -p server preflop_memory`.
- CUDA `CompactTables` support (`crates/solver/src/preflop/gpu/compact.rs`,
  `compact.cu`):
  - `PreflopGpu` detects `CompactHeap` / `CompactFile` solvers automatically,
    uploads the quantized byte tables + per-action-node `pos_scale`/`neg_scale`/`w_max`
    + 64-bit `var_offsets` + exact CPU LUTs (`W5`/`W8`/`REG6`/`REG7`), and runs
    `pf_down_compact`, `pf_up_compact`, and `pf_discount_compact` bit-identical
    to `compact_arena.rs` (including unbiased SplitMix64 rounding via a device
    `d_iter_seed` slot so CUDA graphs remain reusable across iterations).
  - Supports normal mode (ICM + PKO bounties, side pots, LeafNet, blockers,
    node locks/profiles) and `large_game` chunked mode, plus `sync_to_cpu` /
    `sync_from_cpu` in 256 MiB chunks without duplicating gigabyte tables in RAM.
    The trust dial (`rnr`) and `preflop-research` experiments require `f32`
    arenas and return clean `Err` on compact solvers.
  - RTX 5060 Ti 16 GB VRAM (~14.5 GB usable) thresholds for 8-max trees:
    - PKO (ICM + bounties + side pots + LeafNet, normal mode): up to ~8.0M
      nodes with `CompactTables` (~14.2 GB) vs ~5.0M nodes with `f32` (~14.2 GB).
    - Cash/ChipEV (normal mode): up to ~9.0M nodes vs ~5.4M with `f32`.
    - Cash/ChipEV (`large_game` 48-part mode): up to ~26M nodes (removing the
      32-bit `arena_len` cap) vs ~9.0M with `f32`.
    - 34.1M-node `seed 9001` exceeds 16 GB VRAM even with `CompactTables`
      (~60.5 GB normal PKO; ~18.6 GB even without ICM/reach/val) because Tree
      SoA (5.46 GB) + CompactTables (9.88 GB) + LeafNet (0.87 GB) alone total
      16.21 GB; `PreflopGpu::new` rejects cleanly before touching CUDA and falls
      back to CPU `CompactFile`.
  - Relevant GPU tests: `cargo test -p solver --features gpu --lib preflop::gpu::compact::tests`.
