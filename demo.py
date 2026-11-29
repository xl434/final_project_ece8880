#!/usr/bin/env python3
"""Interactive GPT-2 demo: pick CPU or FPGA, type a prompt, watch the answer
appear token by token together with live speed metrics.

  python3 demo.py [--n 40] [--threads 8] [--bitstream FILE.xclbin]

* CPU:  our C++ model (build/bin/cpu_main generate --stream). Speed is measured.
* FPGA: TODO. Will run the spatial decode kernel on a U55C board
  (build/bin/spatial_main --stream --bitstream=FILE.xclbin, one kernel call per
  token) once the hardware build and the board host are done. Until then the
  option only prints this note.
Tokenization runs on the host (Hugging Face GPT-2 tokenizer); greedy decoding.
Build first: make -C src/cpu
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from transformers import GPT2TokenizerFast

ROOT = os.path.dirname(os.path.abspath(__file__))
BIN = os.path.join(ROOT, "build", "bin")
OUT = os.path.join(ROOT, "results", "demo")
console = Console()


def command(backend, ids_file, args):
    if backend == "cpu":
        cmd = [os.path.join(BIN, "cpu_main"), "generate", "--stream", "--prompt", ids_file,
               "--n", str(args.n)]
        if args.threads:
            cmd += ["--threads", str(args.threads)]
        return cmd
    # TODO(board): the spatial kernel on the U55C
    return [os.path.join(BIN, "spatial_main"), "--stream", f"--prompt={ids_file}", f"--n={args.n}",
            f"--bitstream={args.bitstream}"]


def view(backend, prompt, answer, n_prompt, times, n_target, started, finished):
    """The live panel: prompt + answer, then the metrics."""
    body = Text()
    body.append(prompt, style="dim")
    body.append(answer, style="bold")
    if not finished:
        body.append(" ▌", style="blink")
    m = Table.grid(padding=(0, 3))
    m.add_column(style="cyan")
    m.add_column()
    n = len(times)
    m.add_row("generated", f"{n} / {n_target} tokens")
    if n == 0:
        m.add_row("waiting", f"{time.time() - started:.1f} s (loading model, reading the prompt)")
    else:
        m.add_row("time to first token", f"{times[0] / 1000:.3f} s  (prompt: {n_prompt} tokens)")
    if n >= 2:
        m.add_row("speed", f"{(n - 1) / ((times[-1] - times[0]) / 1000):.2f} tokens/s  (after the first token)")
        m.add_row("time per token", f"{(times[-1] - times[0]) / (n - 1):.1f} ms")
    title = {"cpu": "CPU (C++)", "fpga": "FPGA (U55C, spatial kernel)"}[backend]
    return Panel(Group(body, Text(""), m), title=title, border_style="green" if finished else "blue")


def run(backend, prompt, tok, args):
    ids = tok.encode(prompt)
    if not ids:
        return
    os.makedirs(OUT, exist_ok=True)
    ids_file = os.path.join(OUT, "prompt_ids.i32")
    np.asarray(ids, dtype=np.int32).tofile(ids_file)
    out_ids, times, answer = [], [], ""
    started = time.time()
    proc = subprocess.Popen(command(backend, ids_file, args), stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=ROOT)
    with Live(view(backend, prompt, "", len(ids), [], args.n, started, False),
              console=console, refresh_per_second=4) as live:
        for line in proc.stdout:
            if line.startswith("@tok "):
                _, tid, ms = line.split()
                out_ids.append(int(tid))
                times.append(float(ms))
                answer = tok.decode(out_ids)
            live.update(view(backend, prompt, answer, len(ids), times, args.n, started, False))
        proc.wait()
        live.update(view(backend, prompt, answer, len(ids), times, args.n, started, True))
    if proc.returncode != 0:
        console.print(f"[red]{backend} program exited with code {proc.returncode}[/red]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40, help="tokens to generate (default 40)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (default: all)")
    ap.add_argument("--bitstream", default="", help="FPGA image (.xclbin) for the board run (TODO)")
    args = ap.parse_args()

    console.print("[bold]GPT-2 (124M) demo[/bold]  —  greedy decoding, FP32")
    choice = console.input("Run on  [1] CPU   [2] FPGA  : ").strip()
    backend = "fpga" if choice == "2" else "cpu"
    if backend == "fpga" and not args.bitstream:
        # TODO(board): needs the hardware build (.xclbin) of the spatial kernel and the board host
        sys.exit("FPGA backend: not available yet (TODO: hardware build + U55C board run). "
                 "Use the CPU backend for now.")
    exe = os.path.join(BIN, "cpu_main" if backend == "cpu" else "spatial_main")
    if not os.path.exists(exe):
        sys.exit(f"{exe} not found: build it first (make -C src/{'cpu' if backend == 'cpu' else 'spatial'})")
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    while True:
        try:
            prompt = console.input("\n[bold cyan]Prompt[/bold cyan] (empty to quit): ")
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt.strip():
            break
        run(backend, prompt, tok, args)


if __name__ == "__main__":
    main()
