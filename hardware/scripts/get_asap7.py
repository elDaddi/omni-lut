"""Fetch the ASAP7 7.5-track standard cells (RVT, typical corner) for synthesis.

    python hardware/scripts/get_asap7.py            # -> hardware/syn/lib/asap7_rvt_tt.lib

ASAP7 (Arizona State University / ARM, BSD-3-Clause license):
https://github.com/The-OpenROAD-Project/asap7sc7p5t_28. The liberty files
come as .7z archives; this script needs git and 7z (Linux / WSL:
`sudo apt install p7zip-full`; Windows: 7-Zip on PATH). It downloads only the
RVT TT NLDM files, unpacks them and merges them into one liberty file (Yosys'
abc takes one). Nothing is changed in the cells.
"""
from __future__ import annotations

import glob
import re
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIB = os.path.join(ROOT, "syn", "lib")
REPO = "https://github.com/The-OpenROAD-Project/asap7sc7p5t_28.git"
GROUPS = ["AO", "OA", "INVBUF", "SEQ", "SIMPLE"]


def sh(cmd, cwd=None):
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, check=True)


TEMPLATE_KINDS = ("lu_table_template", "power_lut_template", "output_current_template",
                  "normalized_driver_waveform")


def templates(header):
    """(kind, name, text) of every table template group in a liberty header."""
    out, pos = [], 0
    pat = re.compile(r"^\s*(%s)\s*\(\s*([^)]*)\)\s*\{" % "|".join(TEMPLATE_KINDS), re.M)
    for m in pat.finditer(header):
        depth, j = 0, m.end() - 1
        while True:
            if header[j] == "{":
                depth += 1
            elif header[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        out.append((m.group(1), m.group(2).strip(), header[m.start():j + 1]))
    return out


def main():
    out = os.path.join(LIB, "asap7_rvt_tt.lib")
    if os.path.exists(out):
        print(f"{out} exists")
        return
    for tool in ("git", "7z"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found on PATH")
    src = os.path.join(LIB, "asap7sc7p5t_28")
    os.makedirs(LIB, exist_ok=True)
    if not os.path.exists(src):
        sh(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", REPO, src])
        sh(["git", "sparse-checkout", "set", "--no-cone"]
           + [f"/LIB/NLDM/asap7sc7p5t_{g}_RVT_TT_*.lib.7z" for g in GROUPS], cwd=src)
    raw = os.path.join(LIB, "raw")
    for g in GROUPS:
        (arc,) = glob.glob(os.path.join(src, "LIB", "NLDM", f"asap7sc7p5t_{g}_RVT_TT_*.lib.7z"))
        sh(["7z", "x", "-y", f"-o{raw}", arc])
    head, bodies, extra, seen = None, [], [], set()
    for f in sorted(glob.glob(os.path.join(raw, "*.lib"))):
        s = open(f).read()
        i = s.index("cell (")
        i = s.rfind("\n", 0, i) + 1
        # table templates of this file (the SEQ file names its own templates)
        for kind, name, block in templates(s[:i]):
            if (kind, name) not in seen:
                seen.add((kind, name))
                if head is not None:
                    extra.append(block)
        if head is None:
            head = s[:i]
        body = s[i:]
        bodies.append(body[:body.rstrip().rfind("}")])     # drop the library's closing brace
    head = head + "\n".join(extra) + "\n"
    lib_name = head[head.index("library (") + 9: head.index(")", head.index("library ("))]
    head = head.replace(f"library ({lib_name})", "library (asap7_rvt_tt)", 1)
    with open(out, "w", newline="\n") as f:
        f.write(head + "\n".join(bodies) + "\n}\n")
    print(f"written {out}")


if __name__ == "__main__":
    main()
