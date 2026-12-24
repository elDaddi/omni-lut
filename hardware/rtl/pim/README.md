# rtl/pim: units for DRAM banks (area comparison only)

These two units belong to a study of computing attention next to the DRAM banks (processing in memory,
PIM). The study is in [results/extensions/pim/](../../../results/extensions/pim/PIM_baselines.md) and
ended with a no-go. The units exist only to compare their area; they are not tested for function.

Both have the same throughput: one 256-bit column read per cycle holds 64 four-bit elements, which is
2 tokens × 32 channels.

* `pim_lut_unit.v`: our unit. Registers hold the lookup tables of one head (32 groups × 5 bit-planes
  × 8 entries × 24 bits, as in extension E3). 64 lanes look up an entry and flip its sign, two adder
  trees add 32 lookups each, and the scores are 32-bit integers.
* `pim_mac_unit.v`: the baseline, in the style of P3-LLM. Registers hold 128 query values in FP8
  (E4M3). 64 lanes multiply a 4-bit element by an FP8 value, followed by the same adder trees and
  accumulators. The scales of the key groups are left out, which favours the baseline.

Area (Yosys `synth -flatten`, `dfflibmap`, `abc -D 2000`, `stat -liberty`,
ASAP7 RVT TT; `python hardware/scripts/get_asap7.py` first):

    yosys -q -p "read_verilog -sv hardware/rtl/pim/pim_lut_unit.v; synth -top pim_lut_unit -flatten; \
      dfflibmap -liberty hardware/syn/lib/asap7_rvt_tt.lib; abc -D 2000 -liberty hardware/syn/lib/asap7_rvt_tt.lib; \
      opt_clean; stat -liberty hardware/syn/lib/asap7_rvt_tt.lib"

| Unit | Cells | Area (µm², ASAP7) |
|---|---|---|
| `pim_lut_unit` (ours) | 344,010 | 32,521 |
| `pim_mac_unit` (P3-LLM style) | 24,514 | 2,360 |

Our unit is about 14× larger. Timing is not closed and power was not estimated.
