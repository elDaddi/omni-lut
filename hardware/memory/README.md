# DRAM and SRAM energies

The synthesis covers only the logic. This folder replaces the assumed memory energies
(DRAM 4.5 pJ/bit, SRAM 0.02 / 0.025 pJ/bit) by values from named sources, following the
paper's method (Sec. V-C: DRAMPower for LPDDR5 at 51.2 GB/s, SRAM macros).

| | Assumed | Sourced | Source |
|---|---|---|---|
| DRAM read, pJ/bit | 4.5 | **4.00** (3.49 core + 0.51 I/O) | DRAMPower 6.3.1 + Micron LPDDR5-6400 currents |
| DRAM write, pJ/bit | 4.5 | **2.84** | same |
| DRAM standby + refresh, mW | 0 | **287** | same, 8 GB: one active rank, one in power-down |
| each further 8 GB, mW | 0 | **138** | same, two more ranks in power-down |
| SRAM read / write, pJ/bit | 0.02 / 0.025 | **0.038 / 0.032** | CACTI 7.0, 32 KB, 64-bit port, 22 nm |
| SRAM, high case, pJ/bit | | 0.133 / 0.133 | 7 nm, 32 KB: Jouppi et al., ISCA 2021, Table 2 (8.5 pJ per 64 bits) |

```
python hardware/scripts/mem_energy.py --drampower <DRAMPower build>/bin/cli   # rerun DRAMPower, write the tables
python hardware/scripts/sim_combinations.py   # E1-E4; --memory assumed or sourced-sram7 for the other values
python hardware/scripts/sim_compare.py --all --energy hardware/configs/energy_synth_asap7_mem.yaml
```

`energy_synth_asap7_mem.yaml` holds the sourced values and is the main table;
`energy_synth_asap7_mem_sram7.yaml` is the high SRAM case. The `_e4_eb24_ab32` files are the same
for E3. The tables without `_mem` keep the assumed memory energies, unchanged.

**Memory size.** The simulator adds up the weights and the KV cache of all requests and charges
standby for that many 8 GB steps. Embeddings are left out. For OPT-6.7B, KV4 with one request fits
in 8 GB up to 32768 tokens; 16 requests of 8192 tokens need 24 GB. The FP16 KV cache of FPE and
FIGLUT needs 16 GB at 16384 tokens and 24 GB at 32768.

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
| 16384 | 121 / 108 / 134 | 14 / 11 / 18 | 269 / 319 |
| 32768 | 169 / 161 / 221 | 26 / 25 / 42 | 462 / 634 |

At 32768 tokens the sourced DRAM energy is 31 % above the paper's: the run is long and mostly
compute-bound, and standby power (79 J) is charged throughout. For FPE it is 37 % above, also
because of the 24 GB. The high SRAM case gives 31 J at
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
| E4, 16 requests | -34 % | -25 % | -23 % |
| E1 + E2 + E3 | -38 % | -35 % | -32 % |
| all four, 16 requests | -72 % | -61 % | -55 % |

Sourced values at the other input lengths:

| | 1024 | 8192 | 32768 |
|---|---|---|---|
| E4, 16 requests | -73 % | -25 % | **+36 %** |
| all four, 16 requests | -84 % | -61 % | -35 % |

At 32768 tokens, E4 alone **costs** energy: weights and 16 KV caches take 72 GiB (80 GB of memory),
and its standby power is charged for the whole run (with the assumed table E4 saved 9 % there).

All combinations: `results/extensions/combinations.json` (sourced), `combinations_mem_sram7.json`
(high SRAM). The results with the assumed memory energies are in
`results/extensions/before_sourced_memory/`.

## Still open

* Wires and clock tree of the core (need place and route).
* SRAM: a real 7 nm macro, the true buffer sizes, and leakage (not counted).
* The SoC's memory controller and PHY (DRAMPower does not include them either).
* Bandwidth: the simulator uses the full 51.2 GB/s. The read trace reaches 93 % of it because of
  refresh and page changes, so memory-bound steps are up to about 7 % slower than reported.
