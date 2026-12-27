# DRAM and SRAM energies

The synthesis covers only the logic. This folder replaces the assumed memory energies
(DRAM 4.5 pJ/bit, SRAM 0.02 / 0.025 pJ/bit) by values from named sources, following the
paper's method (Sec. V-C: DRAMPower for LPDDR5 at 51.2 GB/s, SRAM macros).

| | Assumed | Sourced | Source |
|---|---|---|---|
| DRAM read, pJ/bit | 4.5 | **4.00** (3.49 core + 0.51 I/O) | DRAMPower 6.3.1 + Micron LPDDR5-6400 currents |
| DRAM write, pJ/bit | 4.5 | **2.84** | same |
| DRAM standby + refresh, mW | 0 | **287** | same, 8 GB: one active rank, one in power-down |
| SRAM read / write, pJ/bit | 0.02 / 0.025 | **0.038 / 0.032** | CACTI 7.0, 32 KB, 64-bit port, 22 nm |
| SRAM, high case, pJ/bit | | 0.133 / 0.133 | 7 nm, 32 KB: Jouppi et al., ISCA 2021, Table 2 (8.5 pJ per 64 bits) |

```
python hardware/scripts/mem_energy.py --drampower <DRAMPower build>/bin/cli   # rerun DRAMPower, write the tables
python hardware/scripts/sim_combinations.py --memory sourced                  # E1-E4 (or sourced-sram7)
python hardware/scripts/sim_compare.py --all --energy hardware/configs/energy_synth_asap7_mem.yaml
```

`energy_synth_asap7_mem.yaml` holds the sourced values and `energy_synth_asap7_mem_sram7.yaml`
the high SRAM case; the `_e4_eb24_ab32` files are the same for E3. The older tables are unchanged.

## DRAM

* **Device.** Micron [MT62F1G64D8](https://mm.digikey.com/Volume0/opasdata/d220001/medias/docus/8885/441b-y31m-qdp-8dp-auto-lpddr5.pdf)
  (Rev. G, 10/2023, Table 7, AIT grade): 64 bits at 6400 Mb/s = 51.2 GB/s, 8 Gb x16 dies.
  The [32-bit part's datasheet](https://www.farnell.com/datasheets/3761270.pdf) lists the same currents.
  `lpddr5_6400_micron_y31m.json` is the DRAMPower input; timings are the JESD209-5 values for
  6400 Mb/s (as listed in Ramulator 2's LPDDR5 preset).
* **Traces.** 1 ms of whole-page (2 KB) reads, of writes, and of no accesses, each with refresh.
  Check by hand: (IDD4R - IDD3N) x V / 102.4 Gb/s = 3.51 pJ/bit against 3.49 from DRAMPower.
* The currents are the datasheet's worst-case maximums (the read I/O current is a typical value).

## SRAM

* 32 KB banks with 64-bit ports are an **assumption**: the paper gives no buffer sizes. One
  row of the array takes 4 FP16 activations = 64 bits.
* CACTI's smallest usable node is 22 nm. The value is **not scaled** to 7 nm.
  `sram_cacti7_22nm.json` has other sizes, ports and transistor types.
* CACTI and the published 7 nm value differ by 3.5 to 4 times. CACTI is the main value because it
  agrees with the paper's Fig. 11 (below); this choice was made after seeing that figure.
* The [ASAP7 SRAM macros](https://github.com/The-OpenROAD-Project/asap7_sram_0p0) were checked and
  not used: their library files give the same read energy for every macro from 0.5 to 10 KB.

## Check against the paper's Fig. 11(b)

OPT-6.7B, 512 output tokens, J. Paper values are read off the plot (one pixel = 0.2 % of the
bar's scale, so SRAM is uncertain by about 1 J at 8192 tokens and 3 J at 32768).

| Input tokens | DRAM KV4: paper / assumed / sourced | SRAM KV4: paper / assumed / sourced | DRAM FPE: paper / sourced |
|---|---|---|---|
| 1024 | 76 / 63 / 67 | 1.5 / 1.1 / 1.7 | 88 / 97 |
| 2048 | 79 / 66 / 71 | 2.1 / 1.6 / 2.6 | 100 / 109 |
| 4096 | 85 / 72 / 80 | 3.7 / 2.7 / 4.3 | 124 / 132 |
| 8192 | **97 / 84 / 97** | **6.9 / 5.0 / 8.2** | 172 / 180 |
| 16384 | 121 / 108 / 134 | 14 / 11 / 18 | 269 / 283 |
| 32768 | 169 / 161 / 221 | 26 / 25 / 42 | 462 / 508 |

At 32768 tokens the sourced DRAM energy is 31 % above the paper's: the run is long and mostly
compute-bound, and standby power (79 J) is charged throughout. The high SRAM case gives 31 J at
8192 tokens, 4.4 times the paper's.

## Effect on the results (synthesis logic energies)

Total energy, OPT-6.7B, 8192 input and 512 output tokens:

| | Assumed memory | Sourced | Sourced, high SRAM |
|---|---|---|---|
| Omni-LUT KV4 | 165.4 J | 181.7 J | 204.0 J |
| vs FPE (paper -50 %) | -36 % | -38 % | -34 % |
| vs FIGLUT (paper -38 %) | -28 % | -28 % | -26 % |
| E1 | -5 % | -5 % | -5 % |
| E2 | -4 % | -4 % | -4 % |
| E1 + E2 | -7 % | -7 % | -7 % |
| E3 | -32 % | -29 % | -26 % |
| E4, 16 requests | -34 % | -32 % | -29 % |
| E1 + E2 + E3 | -38 % | -35 % | -32 % |
| all four, 16 requests | -72 % | -67 % | -61 % |

All contexts: `results/extensions/combinations_mem.json` and `combinations_mem_sram7.json`.

**E4 needs more memory than this table charges for.** Sixteen requests at 8192 tokens need about
18 to 23 GB, so a 24 GB memory. Its four extra ranks in power-down add 12 to 14 J per request:
E4 becomes -25 % instead of -32 %, and all four -61 % instead of -67 %.

## Still open

* Wires and clock tree of the core (need place and route).
* SRAM: a real 7 nm macro, the true buffer sizes, and leakage (not counted).
* The SoC's memory controller and PHY (DRAMPower does not include them either).
* Bandwidth: the simulator uses the full 51.2 GB/s. The read trace reaches 93 % of it because of
  refresh and page changes, so memory-bound steps are up to about 7 % slower than reported.
