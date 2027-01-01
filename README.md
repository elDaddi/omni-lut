<div align="center">

# Omni-LUT: an open reimplementation

**From quantized KV cache to synthesized hardware, rebuilt from the paper's text, with four extensions**

[![Paper](https://img.shields.io/badge/paper-ISCA%202026-1f6feb)](https://doi.org/10.1109/ISCA66397.2026.00037)
[![Hardware reference](https://img.shields.io/badge/docs-hardware%20reference-2ea043)](hardware/REFERENCE.md)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)
[![Extensions](https://img.shields.io/badge/extensions-E1%20to%20E4-d73a49)](EXTENSIONS.md)
![Verilog](https://img.shields.io/badge/RTL-Verilog-8957e5)

[Extensions](#extensions) · [Results](#results) · [Installation](#installation) · [Quick start](#quick-start) ·
[Reproduce the paper](#reproduce-the-papers-tables-and-figures) · [Hardware reference](hardware/REFERENCE.md) · [Citation](#citation)

</div>

This repository reimplements

> **Omni-LUT: Energy-Efficient LUT-based Accelerator with Hardware-Aware KV Cache Quantization** \
> Cheng-Han Tsai, Kuan-Chen Chou, Yu-Hsin Wang, Chieh-Dun Wen, Tsung Tai Yeh. ISCA 2026.

The paper has no public code. This is **not** the authors' repository: everything here is written from scratch
and checked against the numbers the paper reports, including the ones we could not confirm.

On top of it, this branch adds two ideas of our own, **elastic bit-planes (E1)** and **value-row skipping (E2)**, and two design choices, integer tables (E3) and
batched decode (E4).

<p align="center"><img src="results/extensions/figures/architecture_e1_e4.png" width="860" alt="Left: Omni-LUT as in the paper. Right: the same with the blocks that E1 to E4 change or add"></p>
<p align="center"><em>(a) Omni-LUT as built in our Verilog. (b) What E1 to E4 change. Dashed: only in the simulator. The four extensions are tested separately or in pairs, not in
one build (<a href="hardware/REFERENCE.md#limits-of-these-numbers">details</a>).</em></p>

## Highlights

* **Software.** The paper's quantizers for the KV cache and for 4-bit weights (BC-UQ, BCQ, AS-Bit), with perplexity and zero-shot evaluation on
  OPT-1.3B, OPT-6.7B and LLaMA2-7B.
* **Hardware.** The complete datapath in Verilog: table generator, 32×4 array with both dataflows, quantizer and KV-cache path. All 64 checks are
  bit-exact against a Python golden model.
* **Synthesis.** Design Compiler and PrimeTime on the open 7 nm library ASAP7. Every block meets 500 MHz.
* **Simulator.** Cycles and energy of whole models. Its array cycles equal the Verilog cycle counts in 18 of 18 runs.
* **One hardware reference.** Cycles, area and energy of every block down to one floating-point addition, each with its source:
  [hardware/REFERENCE.md](hardware/REFERENCE.md).

## How it works

LLM inference has two kinds of matrix products: activations × weights, and activations × activations in attention (Q·Kᵀ and P·V).
Omni-LUT runs both on one array that reads tables instead of multiplying.

1. **Quantize into signs and scales.** Every number becomes `zp + Σ sᵢ·αᵢ` with signs `sᵢ = ±1`. Values use uniform scales computed per token
   (**BC-UQ**). Keys use scales per channel, fitted offline (**BCQ**, the paper's Algorithm 1, or BC-UQ). **AS-Bit** gives the most sensitive key channels one more bit.
2. **Build a table.** The **LGU** multiplies 4 activations by their scales and computes all their signed sums.
3. **Look up and add.** Four sign bits select one entry, and a **RAC** adds it to a running sum. One table serves many outputs.
4. **Write the KV cache.** The **BQU** turns new keys and values into signs, one vector per cycle.

Prefill keeps the weights in the array (**WS**). Decode keeps the outputs in the array (**OS-V**).

## Extensions

Each one is an option that is off by default, so the default path gives the same results as `main`.

| | Idea | Result against the paper's own method |
|---|---|---|
| **E1** Elastic bit-planes | The first and the newest tokens get more bits, old ones fewer. Dropping bits needs no re-encoding. | At 3.16 bits per value, perplexity closes **55 % / 69 % / 78 %** of the gap between 3 and 4 bits (OPT-1.3B / OPT-6.7B / LLaMA2-7B). An automatic search improves it to **73 % / 108 % / 91 %** with one plan for all three models, measured with a 1K-token prompt (hand-set there: 55 % / 77 % / 69 %). |
| **E2** Value-row skipping | The lookup table already bounds how much a score can still change. Tokens that cannot matter are never fetched. | **54 %** of the value rows of OPT-6.7B and **57 %** of LLaMA2-7B are skipped with KV4, at equal perplexity. |
| **E3** Integer tables | 24-bit integer entries, so the FP32 adders become integer adders. | Core area **−46 %**, core power **−61 %**, perplexity within 0.06 %. |
| **E4** Batched decode | Several requests share one read of the weights. | **6.3×** decode throughput with 16 requests at 1K input. Needs a large memory at long contexts. |

E1 and E2 are our contributions. E3 and E4 follow known techniques and are not claimed as novel.

**Together**, OPT-6.7B, 512 output tokens, relative to the paper's design with a 4-bit KV cache. Rows with E4 serve 16 requests and count per request:

| Extensions | Decode speed at 1K / 8K / 32K input | Total energy at 1K / 8K / 32K |
|---|---|---|
| E1 | 1.01× / 1.07× / 1.18× | −1 % / −5 % / −11 % |
| E2 | 1.02× / 1.11× / 1.26× | −1 % / −4 % / −4 % |
| E3 | 1.00× / 1.00× / 1.00× | −10 % / −29 % / −43 % |
| E4 | 6.28× / 2.62× / 1.48× | −73 % / −25 % / +36 % |
| E1 + E2 | 1.01× / 1.13× / 1.33× | −2 % / −7 % / −13 % |
| E1 + E2 + E3 | 1.01× / 1.13× / 1.33× | −11 % / −35 % / −51 % |
| E1 + E2 + E4 | 6.78× / 3.72× / 2.33× | −74 % / −33 % / +4 % |
| E1 + E2 + E3 + E4 | 6.78× / 3.72× / 2.33× | −84 % / −61 % / −35 % |

E4 alone costs **more** energy at 32K, because 16 KV caches need an 80 GB memory whose standby power is charged.

![E1 elastic bit-planes vs static allocations](results/extensions/figures/fig_e1_elastic_planes.png)

*Perplexity against bits per value. Orange: E1. Grey: fixed allocations.*

**E1 and E2 also hold on newer models**: LLaMA3-8B, Llama-3.1-8B, Qwen3-8B, Qwen3-4B and Mistral-7B at 2K to 32K tokens.
There a simpler skip rule (a design choice) skips 74–96 % of the value rows on top of E1, and all four together reach 4.9–5.9× the decode speed at 8K and 32K input with 8 requests.
All results, including the ideas that did not work:
**[EXTENSIONS.md](EXTENSIONS.md)**. Hardware cost of each extension: [hardware/REFERENCE.md, section 14](hardware/REFERENCE.md#14-what-the-extensions-e1-to-e4-add-in-hardware).

**Improvements to the base design:** five changes outside E1 to E4, none of them in the default. The largest change to the hardware adds the zero point once at the
end instead of inside the first table: the core gets 9.8 % smaller and the 8K run needs 3.0 % less energy, at the same speed. List with limits:
[EXTENSIONS.md](EXTENSIONS.md#improvements-to-the-base-design).

## Results

These are the results of the reproduction, without extensions.

### Accuracy

| Model and metric | Setting | Ours | Paper |
|---|---|---:|---:|
| OPT-1.3B, WikiText-2 perplexity ↓ | KV4, BCQ keys | **14.73** | 14.74 |
| | KV3, BCQ keys | **15.27** | 15.22 |
| | W4 + KV4, BCQ keys | **15.16** | 15.19 |
| LLaMA2-7B, WikiText-2 perplexity ↓ | FP16 | **5.47** | 5.47 |
| | KV4, BC-UQ keys | **5.50** | 5.51 |
| | W4 + KV4, BC-UQ keys | **5.62** | 5.63 |
| OPT-6.7B, zero-shot average ↑ | KV4, BCQ keys | **69.31 %** | 69.20 % |
| | W4 + KV4, BCQ keys | **68.50 %** | 68.36 % |
| LLaMA2-7B, zero-shot average ↑ | KV4, BC-UQ keys | **74.42 %** | 74.20 % |
| | W4 + KV4, BC-UQ keys | **73.19 %** | 73.55 % |

All rows: [software/README.md](software/README.md#results).

![OPT-1.3B perplexity vs paper](results/figures/fig1_ppl_opt1.3b.png)

### Hardware

OPT-6.7B, 4-bit weights and KV cache, 8,192 input and 512 output tokens. Logic energy from our synthesis, DRAM and SRAM energy from
[DRAMPower and CACTI](hardware/memory/README.md).

| | Ours | Paper | |
|---|---:|---:|---|
| Peak throughput, W4 / KV3 | 4.1 / 5.46 TOPS | 4.1 / 5.46 TOPS | same |
| Latency | 78.1 s | about 84 s | close |
| Effective throughput | 1.70 TOPS | 1.78 TOPS | close |
| Core area | 0.80 mm² | 0.53 mm² | 1.5× larger; about a third is extra hardware, the rest is larger FP arithmetic, cause not separated |
| Total energy against FPE (FP16 array) | −44 % | −50 % | smaller saving |
| Total energy against FIGLUT | −32 % | −38 % | smaller saving |
| Compute energy, FPE / Omni-LUT | 1.84× | 2.55× | smaller saving |
| Compute energy, FIGLUT / Omni-LUT | 1.19× | 1.46× | smaller saving |

The paper's compute saving comes from the baselines' arrays running almost empty in decode, not from cheaper operations. How we charge that:
[hardware/syn/clock_energy.md](hardware/syn/clock_energy.md). Why the savings still differ, and every other claim we checked: [hardware/REFERENCE.md, section 11](hardware/REFERENCE.md#11-claims-of-the-paper-checked).

## Installation

Python 3.11 on Linux or Windows.

```bash
conda create -n omnilut python=3.11 -y
conda activate omnilut
# NVIDIA GPU: install the CUDA build of PyTorch first (the default Windows wheel is CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -m pytest -q                # all unit tests, no model download
```

* Models and WikiText-2 are downloaded from the Hugging Face Hub on first use. LLaMA2 requires accepting Meta's license there.
* Scripts run in FP32 on CPU and in FP16 on CUDA. An 8 GB GPU fits OPT-125m and OPT-1.3B. OPT-6.7B and LLaMA2-7B need at least 16 GB.
* The simulator needs only `pyyaml`; the figure scripts also need `matplotlib`; `lm_eval` is used for zero-shot only.

Hardware tools, each only for its own step:

| Step | Tool |
|---|---|
| Verilog simulation | Icarus Verilog 12 ([rtl/](hardware/rtl/README.md)) |
| Cycle validation on the full array | Verilator 5, Linux or WSL |
| Synthesis and power | Design Compiler, VCS and PrimeTime, or the open-source Yosys, OpenSTA and 7z ([syn/](hardware/syn/README.md)) |

## Quick start

Run every command from the repository root.

```bash
python software/scripts/ppl.py --model facebook/opt-125m --max-chunks 4      # perplexity on a small model
python hardware/scripts/worked_example.py                                    # one attention row by hand: every step, cycle and pJ
python hardware/scripts/run_rtl_tests.py                                     # Verilog against the golden model
python hardware/scripts/run_sim.py hardware/configs/omni_opt6.7b.yaml        # latency and energy of a whole model
```

## Reproduce the paper's tables and figures

| Paper | Command | Our result |
|---|---|---|
| Tables II, III: perplexity | `python software/scripts/ppl.py --config software/configs/a3_omni_opt1.3b.yaml` ([other models](software/README.md#perplexity)) | [software/README.md](software/README.md#results) |
| Tables II, III: zero-shot | `python software/scripts/zeroshot.py ...` ([configs](software/README.md#zero-shot-accuracy)) | [software/README.md](software/README.md#results) |
| Fig. 3: Q, K, V magnitudes | `python software/scripts/fig_qkv.py` | [fig6](results/figures/fig6_qkv_opt-1.3b_layer4.png) |
| Fig. 4: AS-Bit sweep | `python software/scripts/ppl.py --config software/configs/fig4_asbit_opt.yaml` | [fig7](results/figures/fig7_asbit.png) |
| Fig. 10: dataflows | `python hardware/scripts/sim_fig10.py` | [sim/README.md](hardware/sim/README.md) |
| Table VI, Fig. 11, 12: energy | `python hardware/scripts/sim_compare.py --all --energy hardware/configs/energy_synth_asap7_mem_clk.yaml` | [fig4](results/figures/fig4_energy.png) |
| Table VII: area | `python hardware/scripts/run_synth.py` (open-source flow) | [results_dc.md](hardware/syn/results_dc.md), [fig3](results/figures/fig3_area.png) |
| Fig. 13, 14, 15: end to end | `python results/make_figures.py` | [fig8](results/figures/fig8_area_efficiency.png), [fig9](results/figures/fig9_end_to_end.png), [fig10](results/figures/fig10_accuracy_efficiency.png) |
| Extensions (not in the paper) | `python hardware/scripts/sim_combinations.py`; software options in [EXTENSIONS.md](EXTENSIONS.md) | [EXTENSIONS.md](EXTENSIONS.md) |
| Cycle validation (not in the paper) | `python hardware/scripts/run_latency_check.py` | [latency_check.md](results/latency/latency_check.md) |

## Repository structure

```
ASSUMPTIONS.md       what we assumed, why, and its effect
software/            quantizers, calibration, evaluation, golden model
  omnilut/             the Python package
  configs/ scripts/ tests/
hardware/
  REFERENCE.md         cycles, area and energy of every block, with sources
  rtl/                 Verilog and testbenches
  syn/                 synthesis flow and results
  sim/                 cycle and energy simulator
  memory/              DRAM and SRAM energies and their sources
  examples/            the 8×8 example
  configs/ scripts/ tests/
results/             logs of the large runs, figures, latency validation
  extensions/          the same for the extensions
EXTENSIONS.md        what E1 to E4 do, all their results, and what did not work
```

| Document | Content |
|---|---|
| [hardware/REFERENCE.md](hardware/REFERENCE.md) | **start here for hardware numbers**: every block, the cycle formulas, a worked example, the paper's claims checked, questions and answers |
| [EXTENSIONS.md](EXTENSIONS.md) | the extensions and the improvements to the base design: ideas, results, combinations, failed ideas, names used in the code |
| [ASSUMPTIONS.md](ASSUMPTIONS.md) | everything the paper does not state: what we assumed, why, what changes if it is wrong |
| [software/README.md](software/README.md) | how to run the software, all accuracy tables, the weight fit |
| [software/omnilut/quant/](software/omnilut/quant/README.md), [lut/](software/omnilut/lut/README.md) | the quantizers; the golden model and its number formats |
| [hardware/README.md](hardware/README.md) | how to run RTL tests, synthesis and simulator; comparison with the paper |
| [hardware/rtl/](hardware/rtl/README.md), [syn/](hardware/syn/README.md), [sim/](hardware/sim/README.md), [memory/](hardware/memory/README.md) | details of each part |
| [results/README.md](results/README.md) | which log and figure backs which number |

**Branches.** `extensions` (this branch) is [`main`](../../tree/main), the reproduction, plus E1 to E4. `track-a` and `track-b` are snapshots of
14 December 2026; use `main` or `extensions` for current code.

## Differences from the paper

Where the paper is silent we made a choice. All of them, with the reason, the effect if they are wrong, and which ones were tuned to a figure of the
paper: [ASSUMPTIONS.md](ASSUMPTIONS.md). These affect reported numbers most:

* **BCQ key calibration.** The first token of each window is always kept, and the offset is fixed at the BC-UQ midpoint
  ([details](software/README.md)).
* **4-bit weights.** One (zp, α) set per input channel, shared by all outputs, as in the paper, so that one LGU serves the whole array in decode
  (Sec. IV-D). The paper does not say how the scales are fitted. We fit them with error compensation on calibration text (`w_fit: comp`), the idea
  of ShiftAddLLM, which the paper cites for this layout. On LLaMA2-7B the scales are then tuned on training text so that the output stays
  close to the FP16 model (`w_tune`, chosen on validation text).
* **Value groups.** One scale per token and head vector, as in the BQU (`v_group_size` 64 on OPT-1.3B, 128 on the others).
* **LLaMA keys** are quantized after the rotary embedding (`key_rope: post`), as the Q·Kᵀ tables read them. Before it, perplexity changes by at most 0.07.
* **Zero point in the table.** The paper adds it to every entry of the first bit-plane's table, and stores only half a table that sign flips complete.
  It does not say how both work together, because a flip would also flip the zero point. We assume 16 entries on the first bit-plane and 8 on all others.
* **Number formats.** FP16 table entries, FP32 running sums.

## Limitations

* No place and route: wires and the clock tree are missing from area and power.
* DRAM and SRAM energies are calculated with public tools and datasheets. The SRAM value is for 22 nm.
* The simulator takes its array cycles from our Verilog. In prefill the next weights load while the current ones are still used. That is an option of the Verilog and needs a
  second weight register in every PE; without it the run takes 79.7 s instead of 78.1 s. Nothing is tuned to the paper's Fig. 10 any more.
* The baselines FPE and FIGLUT are our models of them. Other baselines are quoted from the paper, not rerun.

## Citation

If you use the method, please cite the original paper:

```bibtex
@inproceedings{tsai2026omnilut,
  title     = {Omni-LUT: Energy-Efficient LUT-based Accelerator with Hardware-Aware KV Cache Quantization},
  author    = {Tsai, Cheng-Han and Chou, Kuan-Chen and Wang, Yu-Hsin and Wen, Chieh-Dun and Yeh, Tsung Tai},
  booktitle = {2026 ACM/IEEE 53rd Annual International Symposium on Computer Architecture (ISCA)},
  year      = {2026},
  doi       = {10.1109/ISCA66397.2026.00037}
}
```

## Acknowledgements

This work builds on [ASAP7](https://github.com/The-OpenROAD-Project/asap7), [Yosys](https://github.com/YosysHQ/yosys),
[OpenSTA](https://github.com/parallaxsw/OpenSTA), [Icarus Verilog](https://github.com/steveicarus/iverilog),
[Verilator](https://github.com/verilator/verilator), [DRAMPower](https://github.com/tukl-msd/DRAMPower), [CACTI](https://github.com/HewlettPackard/cacti),
[Hugging Face Transformers](https://github.com/huggingface/transformers) and
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).
