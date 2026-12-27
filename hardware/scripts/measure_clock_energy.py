"""Measure what registers cost when their block has no work (hardware/syn/clock_energy.md).

    python hardware/scripts/get_asap7.py              # once
    python hardware/scripts/measure_clock_energy.py   # about 2 min; needs yosys, iverilog, sta (OpenSTA)

Each block is synthesized with Yosys (ASAP7), runs on random inputs for 40 cycles, then its enables go to 0
and its inputs are held while the clock runs on. OpenSTA turns the recorded switching into power.
"shift" repeats this for the two PEs with new weights entering every cycle.
Prints the values that hardware/syn/clock_energy.json holds; it does not write the file.
"""
import os
import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

HW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RTL = os.path.join(HW, "rtl")
LIB = os.path.join(HW, "syn", "lib", "asap7_rvt_tt.lib")
FP = ["fp/fp_add.v", "fp/fp_mul.v", "fp/fp16_to_fp32.v"]
CLK_NS = 2.0

# block: top, files, parameters, inputs {name: width}, enables, weight load (enable, data)
PE_IN = dict(rst=1, mode_ws=1, lut_load=1, lut_in=256, first_in=1, w_load=1, w_in=16, w_stream=16, rac_en=1, rac_pass=1,
             acc_clr=1, fold_in=1, pass_in=1, psum_in=128, out_en=1, out_sel=8)
BLOCKS = {
    "fp16 pe": ("fpe_pe", FP + ["baseline/fpe_pe.v"], {}, dict(load=1, en=1, w_in=16, a_in=16, psum_in=32), ["load", "en"], None),
    "fp16 pe, second weight register": (
        "fpe_pe_overlap", FP + ["baseline/fpe_pe_overlap.v"], {},
        dict(load=1, swap=1, en=1, w_in=16, a_in=16, psum_in=32), ["load", "swap", "en"], ("load", "w_in", 16)),
    "lut pe, 4 RACs, second weight register": (
        "pe", FP + ["lut/rac.v", "lut/pe.v"], dict(NRAC=4, WS_OVERLAP=1), PE_IN,
        ["rst", "lut_load", "w_load", "rac_en", "acc_clr", "out_en"], ("w_load", "w_in", 16)),
    "lgu": ("lgu", FP + ["lut/lgu.v"], {}, dict(rst=1, in_valid=1, in_first=1, in_a=64, in_alpha=64, in_zp=64), ["rst", "in_valid"], None),
    "figlut lgu": ("figlut_lgu", FP + ["baseline/figlut_lgu.v"], {}, dict(en=1, x=64), ["en"], None),
    "weight fifo": ("fifo", ["array/fifo.v"], dict(W=128, DEPTH=8), dict(rst=1, push=1, din=128, pop=1), ["rst", "push", "pop"], None),
}


def sh(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cmd[0]} failed: {(r.stdout + r.stderr)[-800:]}")
    return r.stdout


def testbench(ins, off, load):
    decl = "\n".join(f"  reg [{w - 1}:0] {n} = 0;" for n, w in ins.items())
    rnd = " ".join(f"for (k = 0; k < {w}; k = k + 1) {n}[k] = $random;" for n, w in ins.items() if n != "rst")
    idle = " ".join(f"{n} = 0;" for n in off)
    shift = f"{load[0]} = 1; for (k = 0; k < {load[2]}; k = k + 1) {load[1]}[k] = $random;" if load else ""
    ports = ", ".join(f".{n}({n})" for n in ins)
    rst = "rst = i < 3;" if "rst" in ins else ""
    return f"""`timescale 1ns/1ps
module tb; reg clk = 1; integer i, k;
{decl}
  gate dut (.clk(clk), {ports});
  initial begin
    for (i = 0; i < 300; i = i + 1) begin
      #0.2; if (i < 40) begin {rnd} end else begin {idle} {shift} end
      {rst}
      if (i == 44) begin $dumpfile("a.vcd"); $dumpvars(0, dut); end
      #0.8 clk = 0; #1.0 clk = 1;
    end
    $finish;
  end
endmodule
"""


def measure(name, d):
    top, files, prm, ins, off, load = BLOCKS[name]
    d = tempfile.mkdtemp(dir=d)
    reads = "\n".join("read_verilog -DSYNTHESIS " + os.path.join(RTL, f) for f in files)
    chp = "chparam " + " ".join(f"-set {k} {v}" for k, v in prm.items()) + " " + top if prm else ""
    with open(os.path.join(d, "s.ys"), "w") as f:
        f.write(f"""{reads}
{chp}
hierarchy -check -top {top}
rename -top gate
synth -flatten -top gate
dfflibmap -liberty {LIB}
abc -D 2000 -liberty {LIB}
opt_clean -purge
hilomap -singleton -hicell TIEHIx1_ASAP7_75t_R H -locell TIELOx1_ASAP7_75t_R L
tee -o stat.txt stat
write_verilog -noattr -noexpr gate.v
""")
    sh(["yosys", "-q", "s.ys"], d)
    flops = sum(int(n) for n in re.findall(r"DFF\w+\s+(\d+)", open(os.path.join(d, "stat.txt")).read()))
    res = []
    for mode in [None] + ([load] if load else []):
        with open(os.path.join(d, "tb.v"), "w") as f:
            f.write(testbench(ins, off, mode))
        sh(["iverilog", "-g2005-sv", "-s", "tb", "-o", "t", "tb.v", "gate.v", "../cells.v"], d)
        sh(["vvp", "t"], d)
        with open(os.path.join(d, "p.tcl"), "w") as f:
            f.write(f"read_liberty {LIB}\nread_verilog gate.v\nlink_design gate\n"
                    f"create_clock -name clk -period {CLK_NS * 1000} [get_ports clk]\n"
                    "read_vcd -scope tb/dut a.vcd\nreport_power -digits 6\nexit\n")
        t = re.search(r"^Total\s+(\S+)\s+(\S+)", sh(["sta", "-no_splash", "-exit", "p.tcl"], d), re.M)
        res.append((float(t.group(1)) + float(t.group(2))) * CLK_NS * 1e-9 * 1e15)       # fJ per cycle, no leakage
    return flops, res, load[2] if load else 0


def main():
    with tempfile.TemporaryDirectory() as d:
        sh(["yosys", "-q", "-p", f"read_liberty -ignore_miss_func {LIB}; write_verilog -noattr cells.v"], d)
        with ThreadPoolExecutor(3) as pool:
            out = dict(zip(BLOCKS, pool.map(lambda n: measure(n, d), BLOCKS)))
    for n, (flops, res, bits) in out.items():
        s = f"{n:<42}{flops:>5} flops  {res[0] / flops:.3f} fJ per flop and cycle"
        print(s + (f", weight shift {(res[1] - res[0]) / bits:.2f} fJ per bit" if bits else ""))


if __name__ == "__main__":
    main()
