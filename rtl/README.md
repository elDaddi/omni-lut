# Track C RTL: LUT datapath (C1), the 32×4 array (C2), the BQU and KV-cache path (C3)

Verilog for the part of Omni-LUT that does the multiplications: the **LGU**
(LUT Generation Unit, paper Sec. IV-C, Fig. 8) and the **PE with RAC units**
(Sec. IV-D, Fig. 9). It is checked **bit for bit** against the A5 golden
model in `omnilut/lut/` (see `omnilut/lut/README.md` for the idea and the
number formats).

## Files

| File | What it is |
|---|---|
| `fp/fp_add.v` | IEEE floating-point adder, parameterized (FP16: `EW=5, MW=10`; FP32: `EW=8, MW=23`). Round to nearest even, subnormals, ±0, inf, NaN. Combinational. |
| `fp/fp_mul.v` | IEEE floating-point multiplier, same conventions (used as FP16). |
| `fp/fp16_to_fp32.v` | Exact FP16 → FP32 conversion (before the FP32 accumulator). |
| `lut/lgu.v` | LGU, three-stage pipeline, one (group, bit-plane) step per cycle. Stage 1: 4 FP16 multipliers `c_j = a_j·α_j` (+4 for `a_j·zp_j`). Stage 2: `p, m, P, Q` then the 8 half-LUT entries: 6 adders + 6 subtractors, as in the paper; plus `z = (t0+t1)+(t2+t3)` on plane 0. Stage 3 (plane 0): z folded into the full 16-entry LUT, `f[p] = ±e[..] + z` (16 FP16 adders). Output: 16 entries, full LUT with z on plane 0, else the half-LUT in entries 0..7. |
| `lut/rac.v` | One RAC: reads the LUT with its 4 sign bits (plane 0: full LUT entry directly; other planes: half-LUT with sign flip for the other half), converts to FP32 and accumulates. No adder in the read. Base of the add is `psum_in` (WS) or its own register (OS-V): the unified datapath of Fig. 9(a). |
| `lut/pe.v` | One PE: a LUT register (16 FP16 entries) shared by `NRAC` RACs (default 32, which gives the 4096 lookups/cycle of the 32×4 array), a weight register for WS, the `w_stream` input for OS-V, and `lut_out` / `w_out` for passing on to the next PE. |
| `array/lut_array.v` | C2: the ROWS×COLS PE array (default 32×4, 32 RACs per PE) with one LGU per row, one Weight FIFO per row and the output accumulator. WS and OS-V datapaths, see below. |
| `array/lut_core.v` | C2: buffers (activations, α, zp, step list, binary weights) + the dataflow controller (FSM) + `lut_array`. Start it, wait for `done`, read results from the accumulator. |
| `array/accumulator.v` | Output accumulator: one bank per array column, 32 FP32 adders per bank. Adds the WS folds; stores the OS-V tiles. |
| `array/kv_writer.v` | C3b: KV-cache write path. Puts the BQU's bit-planes into `lut_core`'s buffers in the layout the array reads: a Key token becomes a column of the Key matrix (one column write per token, AS-Bit packed rows via a permutation table); Value tokens become rows (4-token groups, one row write per bit-plane) plus their per-token zp and α. |
| `array/fifo.v` | Small show-ahead FIFO (the OS-V row Weight FIFOs). |
| `bqu/bqu.v` | C3: BCQ Quantization Unit. Quantizes one K or V head vector (D = 64 or 128 channels, FP16) per cycle: TSE (min/max tree, zp, step, α) for Values, calibrated per-channel zp/α for Keys, then the greedy BEA, one bit-plane per pipeline stage. Latency 4 + BMAX. |
| `tb/tb_fp.v` | Checks each FP unit on ~240k vectors (random, close exponents, subnormals, cancellation, corner values); FP16→FP32 exhaustively. |
| `tb/tb_lgu.v` | Feeds every (step, activation row) of a golden case to the LGU and checks each 16-entry LUT word (`lut16.hex`). |
| `tb/tb_pe_row.v` | One array row: LGU + 4 PEs × 32 RACs. Checks every partial sum after every step in OS-V mode (and the final outputs), then again in WS mode with `psum_in` taken from the golden partial sums. |
| `tb/tb_bqu.v` | BQU on one golden case (`scripts/export_bqu_vectors.py`): every token's bit-planes, zp and α. |
| `tb/tb_kv.v` | End to end: K and V tokens → BQU → `kv_writer` → cache, then Q·Kᵀ and P·V on the array in OS-V and WS; every output checked (`scripts/export_kv_vectors.py`). |
| `tb/tb_core.v` | The whole core on one golden case in one dataflow (`+mode=ws` / `+mode=osv`), checks every output, prints the cycle count. Array size by parameters (`-Ptb_core.ROWS=4` ...). |

## The array (C2)

Paper Sec. IV-D, Fig. 9 and the Track B simulator (`sim/array.py`) describe
the mapping; the RTL follows it.

**WS (prefill).** Each PE row holds one LUT step (a 4-element group at one
bit-plane): its binary weights are loaded into the PEs' weight registers by
shifting them down the columns (ROWS cycles). Row r's LGU builds the LUT of
(token, the row's step); the LUT moves one PE to the right per cycle and the
partial sums one PE down per cycle; token m enters row r in cycle m + r, so
its partial sum meets its next LUT. Row 0 starts from +0. With more steps
than rows the step list is cut into folds of ROWS steps; the accumulator
adds the folds (FP32). A row with no step in the last fold passes the
partial sum on. Column tiles of 128 outputs are run one after the other.

**OS-V (decode).** Only LGU 0 works; its LUT is broadcast to all 128 PEs.
Row r takes its weights from its own Weight FIFO; every RAC accumulates in
place over the whole step list. Then the partial sums are drained down the
columns into the accumulator (ROWS cycles). One pass covers
32 × 4 × 32 = 4096 outputs.

**Reduction order.** OS-V adds the steps in order, exactly like the A5
golden model (`out.hex`). WS adds them in folds, which rounds differently:
the golden model has `lut_gemm_folded` for it, and the vectors carry
`out_ws_r32.hex` (32-row array) and `out_ws_r4.hex` (small test array).

Choices the paper does not fix (all easy to change):
* no fold overlap (weights of the next fold load after the current fold);
  the simulator's `fold_pipelining` option models the overlapped version;
* OS-V drain through the psum chain, 128 outputs per cycle (the simulator's
  calibrated `psum_drain_per_cycle = 4` is much slower);
* PEs that hold no output columns are gated (no LUT load).

Cycle counts printed by `tb_core` (32×4 array): decode Q·Kᵀ with 64 keys and
64 steps = 105 cycles (OS-V); prefill 8 tokens × 64 keys, 52 steps = 170
cycles (WS).

Scripts: `scripts/gen_fp_vectors.py` (FP unit vectors, NumPy reference),
`scripts/export_test_vectors.py` (golden cases; now also writes `steps.txt`
and `dims.txt` for the testbenches), `scripts/run_rtl_tests.py` (builds and
runs everything).

## Install (Windows)

1. Download the Icarus Verilog installer from <https://bleyer.org/icarus/>
   (`iverilog-v12-...-x64_setup.exe`), run it, and tick **"Add executable
   folder(s) to the user PATH"**. It also installs GTKWave for waveforms.
2. Open a new Anaconda Prompt and check: `iverilog -V` and `vvp -V`.

(Linux/WSL: `sudo apt install iverilog`.)

## Run

    conda activate omnilut
    python scripts/run_rtl_tests.py            # unit + small (4x2x8) array checks
    python scripts/run_rtl_tests.py --full     # + the full 32x4x32 array (~8 min more)
    python scripts/run_rtl_tests.py --regen    # remake the vectors first

The first run makes the test vectors (`results/test_vectors/`, not in git).
Every line should say PASS. Icarus is slow on the full array (about 15 s of
start-up per run, ~0.1 ms per RAC update), hence the small array by default.

## Choices the paper leaves open (same as the golden model)

* FP16 LUT entries, **FP32 accumulator**. The LGU folds `z` into the LUT on
  plane 0, as the paper says; with a half-LUT that means sending the full
  16 entries on plane 0 (bit-identical to adding `z` after a half-LUT read,
  which the golden model also checks). The first C1 version added `z` in
  every RAC; moving it saved ~0.16 mm² (see `syn/README.md`).
* The zero-point dot product has its own 4 multipliers and 3 adders, and the
  fold 16 adders, in the LGU (the paper says the LGU does it, not with what).
* Step order: groups in order, planes 0..b-1 within a group, AS-Bit rows
  packed so empty (group, plane) steps are skipped.
* RAC read + FP32 add is one combinational path, registered once. Fine for function; pipelining for 500 MHz is a C4/C5 (synthesis) question.

## The BQU (C3)

Golden model: `omnilut/lut/golden_model/bqu.py` (tests: `tests/test_bqu.py`).
Every step is one FP16 operation, as in the RTL:

    Value (TSE):  x_min, x_max by a pairwise tree; zp = (x_max + x_min)·0.5;
                  δ = (x_max − x_min)·fp16(1/(2^b−1)); α_i = δ·2^(b−2−i)
    Key:          zp_c, α_{i,c} from calibration (α = 0 on planes a channel lacks)
    BEA:          r = x − zp;  s_i = sign(r) (sign(±0) = +1);  r = r − s_i·α_i

Choices the paper leaves open: FP16 arithmetic throughout; divide by 2^b−1
as a multiply by the rounded reciprocal; a constant token gives δ = 0
(software clamps δ to 1e-8). Because the A2–A4 software quantizers decide in
FP32 (values: exact comparison with the level centres), the FP16 BQU picks
the neighbouring level for about 0.02–0.1% of elements, always values
within FP16 rounding of a decision boundary (`tests/test_bqu.py` checks
"at most one level off, under 0.3%"). Not yet measured: whether that
changes perplexity (it should not; worth one run later).

C3b connects it to the array: `kv_writer` + write ports on `lut_core`.
`tb_kv` quantizes 64 Key and 64 Value tokens through the BQU into the
cache and runs Q·Kᵀ and P·V from it, bit-exact in both dataflows. The
buffers are modelled as banked memories (a whole Key column or Value row
segment per cycle); the real SRAM organisation is a synthesis question.
The Value token count must be a multiple of 4 (a partial last group would
need padding rows with α = 0).

## Next stages

* C4–C5: synthesis. Yosys reads and elaborates everything (`lgu`, `rac` and
  a small `lut_array` were synthesized to generic cells; no timing or area
  numbers yet). The buffers in `lut_core` are plain register arrays and
  become SRAM macros in synthesis.
