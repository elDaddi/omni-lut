# PIM bank units (area study only)

Two per-bank units with the same throughput (one 256-bit column read = 64
four-bit nibbles = 2 tokens per cycle), for the PIM study in
results/extensions/pim/:

- `pim_lut_unit.v`: ours. LUT registers for one head (32 groups x 5 planes x
  8 entries x 24 bit, E3/EB24 integer entries), 64 lookup lanes, sign flip,
  two 32-input adder trees, 32-bit score accumulators.
- `pim_mac_unit.v`: P3-LLM-style baseline. 128 x FP8 (E4M3) query registers,
  64 lanes of 4-bit x FP8 fixed-point products, the same adder trees and
  accumulators. Per-group scale multiplies left out (favours the baseline).

Area (Yosys `synth -flatten`, `dfflibmap`, `abc -D 2000`, `stat -liberty`,
ASAP7 RVT TT; `python hardware/scripts/get_asap7.py` first):

    yosys -q -p "read_verilog -sv hardware/rtl/pim/pim_lut_unit.v; synth -top pim_lut_unit -flatten; \
      dfflibmap -liberty hardware/syn/lib/asap7_rvt_tt.lib; abc -D 2000 -liberty hardware/syn/lib/asap7_rvt_tt.lib; \
      opt_clean; stat -liberty hardware/syn/lib/asap7_rvt_tt.lib"

| Unit | Cells | Area (um2, ASAP7) |
|---|---|---|
| pim_lut_unit (ours) | 344,010 | 32,521 |
| pim_mac_unit (P3-LLM-style) | 24,514 | 2,360 |

No timing closure, no power. Not tested for function: these exist only to
compare area.
