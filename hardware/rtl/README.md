# rtl: Verilog implementation

Verilog for the Omni-LUT datapath: the **LGU** (LUT Generation Unit, paper Sec. IV-C,
Fig. 8), the **PE with RAC units** (Sec. IV-D, Fig. 9), the 32×4 **array** with its
WS and OS-V dataflows, the **BQU** (Sec. IV-B) and the **KV-cache write path**.
Everything is checked **bit for bit** against the golden model in `software/omnilut/lut/`
(see [software/omnilut/lut/README.md](../../software/omnilut/lut/README.md) for the algorithm and number
formats). Synthesis is described in [hardware/syn/README.md](../syn/README.md).

## Files

| File | Description |
|---|---|
| `fp/fp_add.v` | Parameterized IEEE floating-point adder (FP16: `EW=5, MW=10`; FP32: `EW=8, MW=23`). Round to nearest even, subnormals, ±0, inf, NaN. Combinational. |
| `fp/fp_mul.v` | IEEE floating-point multiplier, same conventions (used as FP16). |
| `fp/fp16_to_fp32.v` | Exact FP16 → FP32 conversion (in front of the FP32 accumulator). |
| `lut/lgu.v` | LGU, three-stage pipeline, one (group, bit-plane) step per cycle. Stage 1: 4 FP16 multipliers `c_j = a_j·α_j` (+4 for `a_j·zp_j`). Stage 2: the 8 half-LUT entries with 6 adders and 6 subtractors, as in the paper, plus `z = (t0+t1)+(t2+t3)` on plane 0. Stage 3 (plane 0): z folded into the full 16-entry LUT (16 FP16 adders). Output: 16 entries; the full LUT with z on plane 0, otherwise the half-LUT in entries 0..7. |
| `lut/rac.v` | One RAC: reads the LUT with its 4 sign bits (plane 0: full LUT entry directly; other planes: half-LUT with sign flip), converts to FP32 and accumulates. The base of the add is `psum_in` (WS) or its own register (OS-V): the unified datapath of Fig. 9(a). |
| `lut/pe.v` | One PE: a 16-entry FP16 LUT register shared by `NRAC` RACs (default 32), a weight register (WS: loaded before the fold; OS-V: loaded from `w_stream` with every LUT), and `lut_out` / `w_out` to the next PE. |
| `array/lut_array.v` | The ROWS×COLS PE array (default 32×4, 32 RACs per PE) with one LGU per row, one Weight FIFO per row (split into one part per PE), and the output accumulator. |
| `array/lut_core.v` | The top module: buffers (activations, α, zp, step list, binary weights), the dataflow controller (FSM), `lut_array` and the OS-V output buffer. Start it, wait for `done`, read the results from the accumulator (WS) or the output buffer (OS-V). |
| `array/accumulator.v` | Output accumulator for WS: one bank per array column, 32 FP32 adders per bank. Adds the folds in three stages: read the bank, add, write the bank. |
| `array/kv_writer.v` | KV-cache write path. Places the BQU's bit-planes into `lut_core`'s buffers in the layout the array reads: a key token becomes a column of the key matrix (one column write per token, AS-Bit rows packed via a permutation table); value tokens become rows (4-token groups, one row write per bit-plane) plus their per-token zp and α. Any number of tokens can be written at a time: in decode one token is added, and a bit mask leaves the earlier tokens of its group unchanged. |
| `array/fifo.v` | Small show-ahead FIFO (the OS-V Weight FIFOs: one per row, split into one part per PE). |
| `bqu/bqu.v` | Binary-coding Quantization Unit. Quantizes one K or V head vector (D = 64 or 128 channels, FP16) per cycle: TSE (min/max tree with a register after every level, zp, step, α) for values, calibrated per-channel zp/α for keys (read from their buffer by each stage), then the greedy BEA, one bit-plane per pipeline stage. Latency log2(D) + 3 + BMAX (15 for D = 128, BMAX = 5, the size used for OPT-6.7B). |
| `baseline/fpe_pe.v` | One PE of the 64×64 FP16 baseline array (FP16 multiply + FP32 accumulate). Synthesis only. |
| `baseline/fpe_pe_overlap.v` | The same PE with a second weight register, for the clock energy in `hardware/syn/clock_energy.md`. Synthesis only. |
| `baseline/figlut_lgu.v` | FIGLUT's adder-only LUT generator (14 FP16 adds, 3 stages). Synthesis only. |
| `tb/tb_fp.v` | Checks each FP unit on about 240k vectors (random, close exponents, subnormals, cancellation, corner values); FP16→FP32 exhaustively. |
| `tb/tb_lgu.v` | Feeds every (step, activation row) of a golden case to the LGU and checks each 16-entry LUT word. |
| `tb/tb_pe_row.v` | One array row (LGU + 4 PEs × 32 RACs). Checks every partial sum after every step in OS-V mode and the final outputs, then again in WS mode with `psum_in` from the golden partial sums. |
| `tb/tb_bqu.v` | BQU on one golden case: every token's bit-planes, zp and α, and its latency; tokens back to back and with gaps. |
| `tb/tb_kv.v` | End to end: K and V tokens → BQU → `kv_writer` → cache, then Q·Kᵀ and P·V on the array in OS-V and WS; every output checked. |
| `tb/trace_core.v` | Prints what `tb_core`'s array does in every cycle, for the 8×8 example (`hardware/scripts/worked_example.py --rtl`). |
| `tb/tb_core.v` | The whole core on one golden case in one dataflow (`+mode=ws` / `+mode=osv`); checks every output and prints the cycle count. Array size set by parameters (`-Ptb_core.ROWS=4`, ...). |

Every file starts with a comment that says what the module does, its inputs and outputs, and its
timing. The comments use the same names as the paper and this README.

## Array dataflows

The mapping follows the paper (Sec. IV-D, Fig. 9) and the simulator (`hardware/sim/array.py`).

**WS (prefill).** Each PE row holds one LUT step (a 4-element group at one bit-plane).
Its binary weights are loaded into the PEs' weight registers by shifting them down the
columns (ROWS cycles). Row r's LGU builds the LUT of (token, the row's step); the LUT
moves one PE to the right per cycle and the partial sums one PE down per cycle. Token m
enters row r in cycle m + r, so its partial sum meets its next LUT. Row 0 starts from +0.
With more steps than rows, the step list is split into folds of ROWS steps and the
accumulator adds the folds in FP32. A row with no step in the last fold passes the
partial sum through. Column tiles of 128 outputs run one after another.

**OS-V (decode).** Every RAC keeps one output and accumulates in place over the whole step
list. One pass covers 32 × 4 × 32 = 4096 outputs, 128 per row.

* *Which LUT.* Only LGU 0 is active and its LUT goes to the first PE of every row, for the
  weight layers, Q·Kᵀ and P·V alike, as in the paper. With the option `sets` > 1 every block of
  128 outputs has its own weight scales and each row uses its own LGU; it is tested but not used
  by the reported configurations.
* *How it moves.* From the first PE the LUT moves one PE to the right per cycle, as in the
  paper's Fig. 5 and 9. PE c of a row therefore works c cycles behind PE 0.
* *Weights.* Row r takes its weights from its own Weight FIFO. The FIFO is split per PE, and each
  part gives its weights when the LUT arrives at that PE. The PE stores both in registers and
  uses them in the next cycle, so the FIFO read and the FP32 addition are in different cycles.
* *Read-out.* Each row has its own output line to the output buffer, as in the paper's Fig. 5
  and 9. Every PE puts one result per cycle on it, so the 32 results of each PE leave in 32
  cycles, for all rows at the same time.

**Reduction order.** OS-V adds the steps in order, exactly like the golden model
(`out.hex`). WS adds them in folds, which rounds differently; the golden model's
`lut_gemm_folded` reproduces this, and the test vectors include `out_ws_r32.hex`
(32-row array) and `out_ws_r4.hex` (small test array).

Cycle counts from `tb_core` (32×4 array): decode Q·Kᵀ with 64 keys and 64 steps takes
108 cycles (OS-V); prefill with 8 tokens × 64 keys and 52 steps takes 175 cycles (WS).

**Overlapped WS folds** (`lut_core #(.WS_OVERLAP(1))`, off by default). By default each WS
fold loads its weights, streams and empties before the next one starts. With the option,
every PE has a second weight register: the next fold's weights are written into it, one
row per cycle, while the current fold streams, and the swap travels with the new fold's
first LUT. A fold then starts every max(M, 32) cycles, which is what the simulator's
`fold_pipelining` assumes. Cost: 128 more register bits per PE, about 1 % of the core
(estimated from the synthesized FIFO's area per bit, not synthesized).

**Latency validation.** `python hardware/scripts/run_latency_check.py` runs the full 32×4×32
core in Verilator on operations of OPT-6.7B and counts the clock cycles from start to done. Each run
passes if every output is bit-exact with the golden model and the count equals these formulas
(`hardware/sim/rtl_timing.py`):

| Mode | Cycles | Where |
|---|---|---|
| OS-V (decode) | tokens × passes × (steps + 41) + 3 | passes = outputs / 4096, rounded up |
| WS (prefill), folds one by one | folds × (tokens + 78) + 3 | folds = (steps / 32) × (outputs / 128), each rounded up |
| WS (prefill), overlapped folds | (folds − 1) × max(tokens, 32) + tokens + 75 | same |

All runs pass. Explanation, all runs and results: [results/latency/latency_check.md](../../results/latency/latency_check.md).

## The BQU

Golden model: `software/omnilut/lut/golden_model/bqu.py` (tests in `software/tests/test_bqu.py`). Every
step is one FP16 operation, as in the RTL:

    Value (TSE):  x_min, x_max by a pairwise tree; zp = (x_max + x_min)·0.5;
                  δ = (x_max − x_min)·fp16(1/(2^b−1)); α_i = δ·2^(b−2−i)
    Key:          zp_c, α_{i,c} from calibration (α = 0 on planes a channel lacks)
    BEA:          r = x − zp;  s_i = sign(r) (sign(±0) = +1);  r = r − s_i·α_i

The min/max tree is a pipelined reduction tree, as the paper describes: it takes all
channels in parallel and has a register after each of its log2(D) levels, so a cycle does
one comparison. A new token still enters every cycle. The token waits in registers while
the tree runs. The Key path's calibrated zp and α are not stored in the BQU: every stage reads
the constants it needs from their buffer (`key_req`), as in the paper's Fig. 6. The number of the
calibration set (which layer and head) travels with the token, so tokens of different heads can follow
each other without a gap.

Because the software quantizers decide in FP32, the FP16 BQU picks the neighbouring
level for about 0.02–0.1 % of elements, always values within FP16 rounding of a decision
boundary (`software/tests/test_bqu.py` checks "at most one level off, under 0.3 %").

`kv_writer` and write ports on `lut_core` connect the BQU to the array. `tb_kv`
writes key and value tokens through the BQU into the cache, first a block (prefill) and then one token
at a time (decode), and runs Q·Kᵀ and P·V from the cache; every output is bit-exact in both dataflows.
Its three cases are KV3 and KV4 with 64 channels, and KV4 with AS-Bit on 128 channels (5
bit-planes, 136 key steps), the OPT-6.7B setting. The token count does not have to be a multiple of 4.
Buffers are modelled as banked memories (a whole key column or value row segment per cycle).

## Design choices where the paper is silent

* FP16 LUT entries and an **FP32 accumulator**.
* The LGU folds `z` into the LUT on plane 0, as the paper describes; with a half-LUT this
  means emitting the full 16 entries on plane 0 (bit-identical to adding `z` after a
  half-LUT read). Doing it in the LGU rather than in every RAC saves about 0.13 mm²
  (see [hardware/syn/README.md](../syn/README.md)).
* The zero-point dot product uses its own 4 multipliers and 3 adders, and the fold uses
  16 adders, all in the LGU.
* Option `ZP_END = 1` (off by default) adds the zero point once at the end instead, so every table has 8 entries:
  [hardware/syn/zp_end.md](../syn/zp_end.md), tests `hardware/scripts/run_zp_end_tests.py`.
* Step order: groups in order, planes 0..b−1 within a group, AS-Bit rows packed so empty
  (group, plane) steps are skipped.
* No fold overlap in WS by default (the next fold's weights load after the current fold);
  `WS_OVERLAP = 1` overlaps them, as the simulator's `fold_pipelining` does.
* The OS-V output line of a row is 4 × FP32 wide, so the array sends 128 outputs per cycle. The paper does
  not give the width (the simulator's calibrated `psum_drain_per_cycle = 4` is slower).
* PEs that hold no output columns are gated (no LUT load).
* RAC read + FP32 add is one combinational path, registered once. With Design Compiler it
  meets 500 MHz without wires and with no margin (see `hardware/syn/README.md`).
* One register per level in the BQU's min/max tree; the paper says the tree is pipelined
  but not into how many stages.
* FP16 arithmetic throughout the BQU; division by 2^b−1 is a multiply by the rounded
  reciprocal; a constant token gives δ = 0.

## Installation

* **Linux / WSL:** `sudo apt install iverilog`
* **Latency validation only:** Verilator 5 (`sudo apt install verilator`)
* **Windows:** install Icarus Verilog 12 from <https://bleyer.org/icarus/> and tick
  "Add executable folder(s) to the user PATH" (GTKWave is included). Check with
  `iverilog -V` and `vvp -V` in a new terminal.

## Running the tests

    python hardware/scripts/run_rtl_tests.py            # unit tests + small (4x2x8) array checks
    python hardware/scripts/run_rtl_tests.py --full     # adds the full 32x4x32 array (about 8 min more)
    python hardware/scripts/run_rtl_tests.py --regen    # regenerate the vectors first

The first run generates the test vectors in `results/test_vectors/`. Every line should
report PASS. Icarus is slow on the full array (about 15 s start-up per run, about 0.1 ms
per RAC update), so the small array is the default.

Vector generators: `hardware/scripts/gen_fp_vectors.py` (FP units, NumPy reference),
`hardware/scripts/export_test_vectors.py` (golden cases, plus `steps.txt` and `dims.txt` for the
testbenches), `hardware/scripts/export_bqu_vectors.py` and `hardware/scripts/export_kv_vectors.py`.

## Extensions (this branch, all off by default)

With the default parameters the design is the one described above. The checks of `run_rtl_tests.py`
run with the defaults.

### E3: integer LUT entries (`INT_LUT = 1`)

In the paper's design the table entries are FP16 and every RAC has an FP32 adder. E3 makes the entries
integers, so a RAC is an integer adder. One converter per output turns the final sum back into FP32.

1. **Grid.** Every activation row m has one exponent `lsb`. An integer v in that row stands for
   v × 2^lsb. The exponent comes from the row's largest activation and a bound computed offline
   (`choose_lsb` in `software/omnilut/lut/fixed.py`), so the entries never overflow. `lut_core` reads
   it from `lsb_mem[m]`.
2. **LGU.** Stage 1 is unchanged (FP16 multipliers). Stage 2 converts the 4 products, and on plane 0
   the 4 zero-point products, to integers and builds the table with integer adders. Stage 3 adds the
   zero-point term with integer adders.
3. **RAC.** `acc = base + entry`, or `base − entry` when the sign is flipped.
4. **Output.** `fix_to_fp32` computes `acc × 2^lsb`, rounded once.

| Parameter | Meaning | Value used |
|---|---|---|
| `INT_LUT` | 1 = integer entries | 1 |
| `EB` | bits per LUT entry | 24 |
| `AB` | bits of the accumulator | 32 |
| `PREINV` | 1 = the weight memory already holds the inverted index for negative patterns, which saves the inverters in the RAC | 0 |

Integer sums do not depend on the order of the additions, so WS and OS-V give the same bits. The cycle
counts are the same as with FP16 entries.

### E1 elastic bit-planes and E2 value-row skipping, decode (`E12 = 1`, `LANE_EN = 1`, `VEXT = 1`)

E1 gives each cached token a number of bit-planes that depends on its position (the attention sink
and the newest tokens get more, old tokens may get fewer). E2 skips the value rows of tokens whose
score cannot matter, so those rows are never fetched. Golden model:
`software/omnilut/lut/golden_model/elastic_hw.py`. Prefill is unchanged.

1. **Write.** Each token is written once, with the most planes it will ever be read with (up to 9): for
   values `alpha_i = delta·2^(bits−2−i)` continues the halving; for keys the extra planes are more
   calibrated alphas per channel. `bqu/bqu_loop.v` has 5 encoder stages, like `bqu.v`. A token with more
   planes goes through them a second time and takes one input cycle more. Later tokens can come out before
   its second part, so every part carries a tag with the position. `array/kv_writer_e1.v` stores both parts, and
   `bqu/bqu_feed.v` decides when the next token may enter: a signal from the writer back to the BQU is
   not needed. (`bqu.v` with `VEXT = 1` does the same with 9 stages; it is kept as the reference.) The tier of a
   position comes from a few comparators on the cache length (`e12/e12_walk.v`). Ageing is just
   reading fewer planes: nothing is re-encoded.
2. **Q·Kᵀ in two OS-V passes.** MAIN: the old tokens, all with the same planes. RING: the sink and
   recent tokens. In the ring pass the lanes are sorted by plane offset, so the lanes that read a step
   are always a prefix (`n < tier_cum[step_e[s]]`): each PE's FIFO entry carries how many of its RACs
   read the step (6 bits), and a RAC that does not read keeps its sum (`pe.v`, `LANE_EN`). Key rows are sorted by bit width and
   padded to groups of 4.
3. **Segments.** The steps run plane by plane. At every test plane of a tier the controller sends the
   tile out (`step_seg`), clears the sums and goes on, so each token has its score after n planes as
   a sum of segments. Each extra segment costs COLS + NRAC + 5 cycles per tile.
4. **Bound unit** (`e12/e2_bound.v`). For token 0 of tile 0 it takes LGU 0's output: the most a
   plane can add, `B = Σ|a_j·α_j|`, is the half-LUT entry at the sign pattern of the products, so no
   adder is needed. FP32 sums per (tier, plane), then the suffix sums U[t][n] (what the remaining
   planes can still add). Two pipeline stages (table read, then one FP32 add per cycle); U is ready
   PMAX cycles after the pass ends.
5. **Skip unit** (`e12/e2_skip.v`, one lane; the simulator uses 32). Pass 1 (with the softmax max):
   `M_j = max(x_j − U_j)` over all tokens. Then `th_j = M_j − tau`. Pass 2: a token is kept unless
   `x_jt + U_jt < th_jt`. This gives the same decisions as the software rule (maximum over survivors,
   test after every plane); `elastic_hw.py` has the argument and `test_elastic_hw.py` checks it.
   Pipelined with at most one FP32 add per stage: NSEG − 1 stages for the running segment sums, one
   for `x_j − U_j` and `x_jt + U_jt` side by side, one for the maximum or the keep bit (6 cycles from
   token to keep bit; the slot's configuration is read one stage early).
6. **P·V** on the kept rows only, listed by the address generator, sorted by planes. Planes beyond the
   native ones use the last native alpha halved, made by four exponent shifters in front of LGU 0
   (`fp/fp16_exp_shift.v`, `vext`, `vb`, `row_planes`).

**E2 simple version** (`e12/e2_final.v`, useful for longer context, not the default). It replaces steps 3 to
5: the final score needs no segments and no bound. Phase 0 finds the best score over 32 lanes with a
pipelined comparator tree, then `th = max − tau`, and in phase 1 a token is kept unless `score < th`. The
maximum can also come from the softmax unit (`OWN_MAX = 0`). It is checked as a unit on the golden
model's scores and is not wired into `lut_core`.

Not built: early exit on key planes (every key plane is read) and a cap on the skipped mass.

| File | Description |
|---|---|
| `e12/e2_bound.v` | E2 bound unit: per (tier, plane) FP32 sums of the LUT entry at the products' sign pattern, then suffix sums U. |
| `e12/e2_skip.v` | E2 skip unit, one lane: cumulative segment sums, running maxima, thresholds, keep bit and score per token. |
| `e12/e2_final.v` | Skip unit of the E2 simple version: maximum, threshold and keep bits for 32 scores per cycle. |
| `e12/e12_walk.v` | Tier comparators (sink / recent windows / old from the cache length) and the walker that lists the main, ring and kept-row tokens. |
| `fp/fp16_exp_shift.v` | `y = a·2^−k` in FP16, round to nearest even (value extension alphas). |
| `bqu/bqu_loop.v` | BQU of E1: 5 encoder stages, used twice for tokens with more than 5 planes. |
| `bqu/bqu_feed.v` | Lets the next token into the BQU: not while a token comes back, and value groups only as fast as they can be written. |
| `array/kv_writer_e1.v` | Cache writer of E1: takes a token in one or two parts, in any order the BQU gives; the cache is addressed by group and plane. |
| `tb/tb_bqu_loop.v` | `bqu_loop` against the golden model and `bqu.v`. |
| `tb/tb_e1_kv.v` | End to end: tokens → `bqu_feed` → `bqu_loop` → `kv_writer_e1` → cache, then both Q·Kᵀ passes and P·V on `lut_core`; every stored bit and every output checked. |
| `tb/tb_e12.v` | Both Q·Kᵀ passes on `lut_core` (every segment, U table), the skip unit fed from the core's output, the walker, and P·V with the value ladder. |
| `tb/tb_e2_final.v` | `e2_final` on the scores of every case, with idle cycles and a partly filled last beat. |

### Options that were tried and are not used

| Parameter | What it does | Why it is not used |
|---|---|---|
| `BFP_S` (`lgu`, `rac`, `pe`) | block floating point: one exponent per table instead of one per row; the RAC shifts each entry | the shifter in every RAC costs more than the narrower entries save ([formats study](../../results/extensions/E3_lut_formats.md)) |
| `ALPHA_MB` (`lgu`, `lut_array`, `lut_core`), `BW` (`fp_mul`) | the scales keep only m mantissa bits, so the 4 scale multipliers of the LGU shrink from 11 × 11 to 11 × (m+1) bits; the zero-point multipliers stay full | saves 0.7 % of the core area but costs 0.07 perplexity with W4 weights (code name E10) |

### Extra files

| File | Description |
|---|---|
| `fix/fp16_to_fix.v` | FP16 → `EB`-bit integer on the row's grid, rounded to nearest even (in the LGU). |
| `fix/fix_to_fp32.v` | Integer sum → FP32, one per output lane. |
| `pim/` | Two lookup / multiply units for DRAM banks, for an area comparison only. See [pim/README.md](pim/README.md). |
| `tb/tb_fix.v` | The two converters against the golden model. |
| `tb/tb_fp_mul_e10.v` | The smaller multiplier against the full one. |

`tb_lgu.v`, `tb_pe_row.v` and `tb_core.v` take the same parameters and run the extension cases.

### Checks

| Command | What is compared with the golden model | Result |
|---|---|---|
| `python hardware/scripts/run_e4_rtl_tests.py` | E3: converters, LGU, one PE row, small core in WS and OS-V | 122 of 122 pass |
| `python hardware/scripts/run_bfp_rtl_tests.py` | block floating point: one PE row in OS-V and WS | 7 of 7 pass |
| `python hardware/scripts/run_e10_rtl_tests.py` | mantissa-limited scales with m = 3 and 2: multiplier, LGU, PE row, small core | 68 of 68 pass |
| `python hardware/scripts/run_e12_rtl_tests.py --full` | E1 + E2: 5 policies (hand-set and auto-tuned) on the small and the full array, every segment sum, U table, skip decisions and scores, lane lists, P·V outputs; `bqu.v` with extension planes; the skip unit of the E2 simple version | 40 of 40 pass |
| `python hardware/scripts/run_bqu_loop_tests.py` | E1: the BQU that uses its stages twice, on golden and random tokens | 76 of 76 pass |
| `python hardware/scripts/run_e1_kv_tests.py` | E1: BQU, cache writer and array together, 5 policies, planes of the policy or random, a burst and then single tokens | 18 of 18 pass |

The scripts also run negative controls: cases with wrong settings that must fail.
