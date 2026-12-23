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
| `lut/pe.v` | One PE: a 16-entry FP16 LUT register shared by `NRAC` RACs (default 32), a weight register for WS, the `w_stream` input for OS-V, and `lut_out` / `w_out` to the next PE. |
| `array/lut_array.v` | The ROWS×COLS PE array (default 32×4, 32 RACs per PE) with one LGU and one Weight FIFO per row, and the output accumulator. |
| `array/lut_core.v` | Buffers (activations, α, zp, step list, binary weights), the dataflow controller (FSM) `lut_array` and the OS-V output buffer. Start it, wait for `done`, read the results from the accumulator (WS) or the output buffer (OS-V). |
| `array/accumulator.v` | Output accumulator for WS: one bank per array column, 32 FP32 adders per bank. Adds the folds. |
| `array/kv_writer.v` | KV-cache write path. Places the BQU's bit-planes into `lut_core`'s buffers in the layout the array reads: a key token becomes a column of the key matrix (one column write per token, AS-Bit rows packed via a permutation table); value tokens become rows (4-token groups, one row write per bit-plane) plus their per-token zp and α. Any number of tokens can be written at a time: in decode one token is added, and a bit mask leaves the earlier tokens of its group unchanged. |
| `array/fifo.v` | Small show-ahead FIFO (the OS-V Weight FIFOs: one per row, split into one part per PE). |
| `bqu/bqu.v` | Binary Quantization Unit. Quantizes one K or V head vector (D = 64 or 128 channels, FP16) per cycle: TSE (min/max tree with a register after every level, zp, step, α) for values, calibrated per-channel zp/α for keys (read from their buffer by each stage), then the greedy BEA, one bit-plane per pipeline stage. Latency log2(D) + 3 + BMAX (15 for D = 128, BMAX = 5, the size used for OPT-6.7B). |
| `baseline/fpe_pe.v` | One PE of the 64×64 FP16 baseline array (FP16 multiply + FP32 accumulate). Synthesis only. |
| `baseline/figlut_lgu.v` | FIGLUT's adder-only LUT generator (14 FP16 adds, 3 stages). Synthesis only. |
| `tb/tb_fp.v` | Checks each FP unit on about 240k vectors (random, close exponents, subnormals, cancellation, corner values); FP16→FP32 exhaustively. |
| `tb/tb_lgu.v` | Feeds every (step, activation row) of a golden case to the LGU and checks each 16-entry LUT word. |
| `tb/tb_pe_row.v` | One array row (LGU + 4 PEs × 32 RACs). Checks every partial sum after every step in OS-V mode and the final outputs, then again in WS mode with `psum_in` from the golden partial sums. |
| `tb/tb_bqu.v` | BQU on one golden case: every token's bit-planes, zp and α, and its latency; tokens back to back and with gaps. |
| `tb/tb_kv.v` | End to end: K and V tokens → BQU → `kv_writer` → cache, then Q·Kᵀ and P·V on the array in OS-V and WS; every output checked. |
| `tb/tb_core.v` | The whole core on one golden case in one dataflow (`+mode=ws` / `+mode=osv`); checks every output and prints the cycle count. Array size set by parameters (`-Ptb_core.ROWS=4`, ...). |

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

* *Which LUT.* For Q·Kᵀ and P·V only LGU 0 is active and its LUT goes to the first PE of every
  row. For the W4 weight layers every row uses its own LGU, because each block of 128 outputs has
  its own scale set (`sets` > 1). The paper describes only the first form.
* *How it moves.* From the first PE the LUT moves one PE to the right per cycle, as in the
  paper's Fig. 5 and 9. PE c of a row therefore works c cycles behind PE 0.
* *Weights.* Row r takes its weights from its own Weight FIFO. The FIFO is split per PE, and each
  part gives its weights when the LUT arrives at that PE.
* *Read-out.* Each row has its own output line to the output buffer, as in the paper's Fig. 5
  and 9. Every PE puts one result per cycle on it, so the 32 results of each PE leave in 32
  cycles, for all rows at the same time.

**Reduction order.** OS-V adds the steps in order, exactly like the golden model
(`out.hex`). WS adds them in folds, which rounds differently; the golden model's
`lut_gemm_folded` reproduces this, and the test vectors include `out_ws_r32.hex`
(32-row array) and `out_ws_r4.hex` (small test array).

Cycle counts from `tb_core` (32×4 array): decode Q·Kᵀ with 64 keys and 64 steps takes
108 cycles (OS-V); prefill with 8 tokens × 64 keys and 52 steps takes 171 cycles (WS).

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
| WS (prefill), folds one by one | folds × (tokens + 76) + 3 | folds = (steps / 32) × (outputs / 128), each rounded up |
| WS (prefill), overlapped folds | (folds − 1) × max(tokens, 32) + tokens + 73 | same |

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
* Step order: groups in order, planes 0..b−1 within a group, AS-Bit rows packed so empty
  (group, plane) steps are skipped.
* No fold overlap in WS by default (the next fold's weights load after the current fold);
  `WS_OVERLAP = 1` overlaps them, as the simulator's `fold_pipelining` does.
* In decode, the W4 weight layers use one LGU per row, one scale set per 128 outputs. This differs
  from the paper (Sec. IV-D), where one LGU serves the whole array in decode.
* The OS-V output line of a row is 4 × FP32 wide, so the array sends 128 outputs per cycle. The paper does
  not give the width (the simulator's calibrated `psum_drain_per_cycle = 4` is slower).
* PEs that hold no output columns are gated (no LUT load).
* RAC read + FP32 add is one combinational path, registered once; reaching 500 MHz
  needs faster adders or an extra pipeline stage (see `hardware/syn/README.md`).
* One register per level in the BQU's min/max tree; the paper says the tree is pipelined
  but not into how many stages.
* FP16 arithmetic throughout the BQU; division by 2^b−1 is a multiply by the rounded
  reciprocal; a constant token gives δ = 0.

## Installation

* **Linux / WSL:** `sudo apt install iverilog`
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

## Extension E10: mantissa-limited scales (off by default)

E10 keeps every scale that enters the LGU (key alphas, value steps, W4 weight
alphas) on an m-bit mantissa grid (`software/omnilut/quant/outliers.py` `round_mantissa`,
`w_scale_mant` in `software/omnilut/quant/weights.py`). The LGU's 4 scale multipliers
`c_j = a_j·α_j` then only need the top m fraction bits of α: an 11 × (m+1)
shift-add instead of an 11 × 11 multiply.

* `fp_mul #(.BW(m))` uses only the top `BW` fraction bits of `b` (default
  `BW = MW`: the original multiplier, same netlist). Identical to the full
  multiplier whenever the low `10 − m` fraction bits of `b` are zero.
* `lgu #(.ALPHA_MB(m))`, passed down from `lut_core` / `lut_array` (default 10 =
  off). The zero-point multipliers stay full FP16.
* Checks: `python hardware/scripts/run_e10_rtl_tests.py` (m = 3 and 2): the multiplier
  against the full one on every on-grid FP16 scale, then LGU, PE row and the
  small core (OS-V and WS) bit-exact against the golden model on E10 vectors
  (`hardware/scripts/export_e10_vectors.py`), plus a negative control (full-precision
  scales must fail).
* Synthesis: `python hardware/scripts/run_synth_e10.py` → `hardware/syn/results_e10.md`;
  simulator energy tables: `python hardware/scripts/e10_energy.py`.
