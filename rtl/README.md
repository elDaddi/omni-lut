# Track C RTL: LUT datapath (C1)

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
| `lut/lgu.v` | LGU, two-stage pipeline, one (group, bit-plane) step per cycle. Stage 1: 4 FP16 multipliers `c_j = a_j·α_j` (+4 for `a_j·zp_j`). Stage 2: `p, m, P, Q` then the 8 half-LUT entries: 6 adders + 6 subtractors, as in the paper; plus `z = (t0+t1)+(t2+t3)` on plane 0. |
| `lut/rac.v` | One RAC: reads the half-LUT with its 4 sign bits (sign flip for the other half), adds `z` on plane 0 (FP16), converts to FP32 and accumulates. Base of the add is `psum_in` (WS) or its own register (OS-V): the unified datapath of Fig. 9(a). |
| `lut/pe.v` | One PE: a LUT register shared by `NRAC` RACs (default 32, which gives the 4096 lookups/cycle of the 32×4 array), a weight register for WS, the `w_stream` input for OS-V, and `lut_out` / `w_out` for passing on to the next PE. |
| `tb/tb_fp.v` | Checks each FP unit on ~240k vectors (random, close exponents, subnormals, cancellation, corner values); FP16→FP32 exhaustively. |
| `tb/tb_lgu.v` | Feeds every (step, activation row) of a golden case to the LGU and checks each half-LUT and each `z`. |
| `tb/tb_pe_row.v` | One array row: LGU + 4 PEs × 32 RACs. Checks every partial sum after every step in OS-V mode (and the final outputs), then again in WS mode with `psum_in` taken from the golden partial sums. |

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
    python scripts/run_rtl_tests.py            # ~2 min, 16 checks
    python scripts/run_rtl_tests.py --regen    # remake the vectors first

The first run makes the test vectors (`results/test_vectors/`, not in git).
Expected end: `16/16 checks passed`.

## Choices the paper leaves open (same as the golden model)

* FP16 LUT entries, **FP32 accumulator**; RAC adds `z` to the read value in
  FP16 (bit-identical to a full 16-entry LUT with `z` folded in).
* The zero-point dot product has its own 4 multipliers and 3 adders in the
  LGU (the paper says the LGU does it, not with what).
* Step order: groups in order, planes 0..b-1 within a group, AS-Bit rows
  packed so empty (group, plane) steps are skipped.
* RAC read + FP16 `z` add + FP32 add is one combinational path, registered
  once. Fine for function; pipelining for 500 MHz is a C4/C5 (synthesis) question.

## Not in C1 (next stages)

* C2–C3: the 32×4 array, LUT passing / OS-V broadcast, weight FIFOs,
  dataflow control (WS / OS-V), accumulator, BQU (TSE + BEA).
* C4–C5: synthesis. Yosys already reads and synthesizes `lgu` and `rac`
  (generic cells only; no timing or area numbers yet).
