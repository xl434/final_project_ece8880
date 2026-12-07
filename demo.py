#!/usr/bin/env python3
"""Interactive GPT-2 demo: pick CPU or FPGA, type a prompt, watch the answer
appear token by token together with live speed metrics.

  python3 demo.py [--n 100] [--threads 8] [--bitstream FILE.xclbin] [--backend cpu|fpga|both]

* CPU:  our C++ model (build/bin/cpu_main generate --stream). Speed is measured.
* FPGA: the spatial decode kernel on the U55C board (build/bin/spatial_main
  --stream --bitstream=FILE.xclbin, one kernel call per token, weights and KV
  cache kept in HBM). Default image: build/kernels/spatial/spatial.xclbin
  (make -C kernels/spatial xclbin).
Tokenization runs on the host (Hugging Face GPT-2 tokenizer); greedy decoding.
Build first: make -C src/cpu (CPU), make -C src/spatial (FPGA host)
"""
import argparse
import os
import subprocess
import sys
import threading
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # tokenizer from the local cache: no network stall

import numpy as np
from rich.columns import Columns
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


def speed(times):
    return (len(times) - 1) / ((times[-1] - times[0]) / 1000) if len(times) >= 2 else 0.0


def run(backends, prompt, tok, args):
    """Runs one or more backends at the same time, one live panel each."""
    ids = tok.encode(prompt)
    if not ids:
        return
    os.makedirs(OUT, exist_ok=True)
    ids_file = os.path.join(OUT, "prompt_ids.i32")
    np.asarray(ids, dtype=np.int32).tofile(ids_file)
    st = {b: {"ids": [], "times": [], "answer": "", "done": False} for b in backends}
    started = time.time()

    def reader(b, proc):
        for line in proc.stdout:
            if line.startswith("@tok "):
                _, tid, ms = line.split()
                st[b]["ids"].append(int(tid))
                st[b]["times"].append(float(ms))
                st[b]["answer"] = tok.decode(st[b]["ids"])
        proc.wait()
        st[b]["rc"] = proc.returncode
        st[b]["done"] = True

    def render():
        panels = [view(b, prompt, st[b]["answer"], len(ids), st[b]["times"], args.n, started, st[b]["done"])
                  for b in backends]
        return panels[0] if len(panels) == 1 else Columns(panels, equal=True, expand=True)

    threads = []
    for b in backends:
        proc = subprocess.Popen(command(b, ids_file, args), stdout=subprocess.PIPE,
                                stderr=subprocess.DEVNULL, text=True, bufsize=1, cwd=ROOT)
        threads.append(threading.Thread(target=reader, args=(b, proc), daemon=True))
        threads[-1].start()
    with Live(render(), console=console, refresh_per_second=10) as live:
        while not all(st[b]["done"] for b in backends):
            time.sleep(0.05)
            live.update(render())
        live.update(render())
    for b in backends:
        if st[b].get("rc"):
            console.print(f"[red]{b} program exited with code {st[b]['rc']}[/red]")
    if len(backends) == 2 and speed(st["cpu"]["times"]) > 0 and speed(st["fpga"]["times"]) > 0:
        same = "same tokens" if st["cpu"]["ids"] == st["fpga"]["ids"] else "tokens differ"
        console.print(f"[bold]FPGA {speed(st['fpga']['times']):.1f} tok/s vs CPU {speed(st['cpu']['times']):.1f} "
                      f"tok/s  ->  {speed(st['fpga']['times']) / speed(st['cpu']['times']):.1f}x[/bold]  ({same})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100, help="tokens to generate (default 100)")
    ap.add_argument("--backend", choices=["cpu", "fpga", "both"], help="skip the menu")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (default: all)")
    ap.add_argument("--bitstream", default=os.path.join(ROOT, "build", "kernels", "spatial", "spatial.xclbin"),
                    help="FPGA image (default: build/kernels/spatial/spatial.xclbin)")
    args = ap.parse_args()

    console.print("[bold]GPT-2 (124M) demo[/bold]  —  greedy decoding, FP32")
    choice = args.backend or {"1": "cpu", "2": "fpga", "3": "both"}.get(
        console.input("Run on  [1] CPU   [2] FPGA   [3] both, side by side : ").strip(), "cpu")
    backends = ["cpu", "fpga"] if choice == "both" else [choice]
    if "fpga" in backends and not os.path.exists(args.bitstream):
        sys.exit(f"FPGA image {args.bitstream} not found: build it first (make -C kernels/spatial xclbin)")
    for b in backends:
        exe = os.path.join(BIN, "cpu_main" if b == "cpu" else "spatial_main")
        if not os.path.exists(exe):
            sys.exit(f"{exe} not found: build it first (make -C src/{'cpu' if b == 'cpu' else 'spatial'})")
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    while True:
        try:
            prompt = console.input("\n[bold cyan]Prompt[/bold cyan] (empty to quit): ")
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt.strip():
            break
        run(backends, prompt, tok, args)


if __name__ == "__main__":
    main()
