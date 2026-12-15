"""
make_test_samples.py - HARMLESS test executables for the scan-mode demo (Step 10).

The project never downloads or runs real malware, so scan mode normally only meets benign
files and (correctly) ALLOWs them. To show the BLOCK -> quarantine and REVIEW -> analyst-queue
paths on real files, this script writes two synthetic test PEs into samples/:

    demo_block_test.exe   -> scores ~0.99 with the quick-profile XGBoost model (BLOCK)
    demo_review_test.exe  -> scores ~0.70 (REVIEW band, between T_review and T_block)

What the files are (and are not):
  * valid 32-bit Windows PE files whose entry point is a single `ret` instruction (0xC3):
    if anyone ever ran one, it would exit immediately. No imports, no payload, no network,
    no file access - they cannot do anything;
  * their STATIC traits are chosen to resemble packed or stripped software that the model
    learned to distrust: no resource section, no signature, no imports, an unusual header,
    and (for the BLOCK file) high-entropy filler bytes;
  * they are TEST FILES, similar in spirit to the EICAR antivirus test file. Present them
    as such in the demo, never as real malware.

The exact scores depend on the trained model; the values above were measured with the
EMBER quick-profile models in results/. Re-run this script before each demo, because
`scan --quarantine` moves the BLOCK file into quarantine/.

Usage:
    python src/make_test_samples.py              # writes into samples/
    python src/pipeline_demo.py scan samples/ --quarantine
"""
from __future__ import annotations

import argparse
import random
import struct
from pathlib import Path


def build_test_pe(n_sections: int, filler_kb: int, entropy: float, timestamp: int,
                  subsystem: int, seed: int) -> bytes:
    """Return the bytes of a harmless 32-bit PE (entry point = `ret`).

    n_sections : number of sections (.text, .data, ...)
    filler_kb  : KB of filler per section
    entropy    : share of random (high-entropy) filler bytes; the rest are zeros
    timestamp  : COFF TimeDateStamp
    subsystem  : 2 = Windows GUI, 3 = console
    seed       : makes the filler (and therefore the file) reproducible
    """
    rng = random.Random(seed)
    FA, SA, BASE = 0x200, 0x1000, 0x400000                 # file / section alignment, image base
    sections, raw_off, rva = [], 0x400, 0x1000
    for i in range(n_sections):
        body = bytearray(b"\xC3" if i == 0 else b"")         # entry point: ret (does nothing)
        body += bytes(rng.randrange(256) if rng.random() < entropy else 0
                      for _ in range(filler_kb * 1024))
        raw = (len(body) + FA - 1) // FA * FA
        body += b"\0" * (raw - len(body))
        vsize = (raw + SA - 1) // SA * SA
        chars = 0x60000020 if i == 0 else 0x40000040         # code: read+exec / data: read
        name = [b".text", b".data", b".rsrc", b".x1", b".x2"][i]
        sections.append((name, vsize, rva, raw, raw_off, chars, bytes(body)))
        raw_off += raw
        rva += vsize
    dos = bytearray(64)
    dos[0:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 0x40)                  # e_lfanew -> PE header
    coff = struct.pack("<HHIIIHH", 0x14C, n_sections, timestamp, 0, 0, 0xE0, 0x0102)
    opt = struct.pack("<HBBIIIIIIIIIHHHHHHIIIIHHIIIIII", 0x10B, 14, 0, sections[0][3], 0, 0,
                      0x1000, 0x1000, 0x1000, BASE, SA, FA, 6, 0, 0, 0, 6, 0, 0, rva, 0x400, 0,
                      subsystem, 0, 0x100000, 0x1000, 0x100000, 0x1000, 0, 16) + b"\0" * 128
    header = dos + b"PE\0\0" + coff + opt
    for name, vsize, r, raw, off, chars, _ in sections:
        header += struct.pack("<8sIIIIIIHHI", name, vsize, r, raw, off, 0, 0, 0, 0, chars)
    return bytes(header + b"\0" * (0x400 - len(header)) + b"".join(s[6] for s in sections))


# The two variants selected by scoring 216 in-memory candidates with the deployed model.
SAMPLES = {
    "demo_block_test.exe": dict(n_sections=1, filler_kb=128, entropy=0.6,
                                timestamp=0x5B2A0000, subsystem=2, seed=1128),
    "demo_review_test.exe": dict(n_sections=2, filler_kb=128, entropy=0.0,
                                 timestamp=0x5B2A0000, subsystem=3, seed=2128),
}


def main(argv=None):
    p = argparse.ArgumentParser(description="Write harmless test PEs for the scan demo.")
    p.add_argument("--out", default="samples")
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, spec in SAMPLES.items():
        (out / name).write_bytes(build_test_pe(**spec))
        print(f"  wrote {out / name}  (harmless test file: entry point is `ret`)")


if __name__ == "__main__":
    main()
