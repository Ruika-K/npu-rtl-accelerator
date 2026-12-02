# ASIC Flow (SKY130)

RTL to GDS with the open-source flow, run in GitHub Actions (`.github/workflows/asic.yml`). This document covers
the flow, the first hardened block (`conv_engine`), the SRAM-macro memory configuration, and the open items.

## 1. Flow

| Item | Choice |
| --- | --- |
| Flow | LibreLane 3.0.17 (Yosys with the slang front end, OpenROAD, Magic, Netgen, KLayout), from its Nix flake and the FOSSi binary cache |
| PDK | SKY130A, `sky130_fd_sc_hd` standard cells, fetched by Ciel on the runner and cached |
| Where | `asic.yml`: runs when `asic/` changes or on demand; one job per configuration in the matrix |
| Configuration | `asic/<design>/config.json`; the matrix overrides the clock period |
| Results | `asic/summary.py` (area, timing per corner, power, DRC / LVS / antenna, fails if not clean), `asic/sta_digest.py` (worst setup and hold paths, slew / cap / fanout violators) in the job log; GDS, metrics and the sign-off STA reports as an artifact |

Sign-off rules used here, stricter than the flow's defaults:

- Setup and hold must be met at **every** STA corner (`TIMING_VIOLATION_CORNERS: ["*"]`; LibreLane's default for
  SKY130 only fails on typical-corner violations). The corners are ss 100 °C 1.60 V, tt 25 °C 1.80 V and
  ff -40 °C 1.95 V, each with min / nom / max parasitics.
- The resizer repairs again after global routing (`RUN_POST_GRT_RESIZER_TIMING`, `RUN_POST_GRT_DESIGN_REPAIR`), with
  more hold margin than the defaults.
- The `clkdlybuf4s*` delay cells are excluded from repair (`EXTRA_EXCLUDED_CELLS`); the resizer had used them as
  fanout buffers on the critical path.

## 2. conv_engine (compute core)

The 8x8 systolic array, the eight requantization units and the engine's control: the logic that dominates the
design and has no memories (its buffer ports are pins).

| Metric | Result (CLOCK_PERIOD 30 ns) |
| --- | --- |
| Die / standard-cell area | 2.97 mm² / 1.58 mm² (188,532 cells, 54% utilization) |
| Routing DRC, Magic DRC, KLayout DRC | 0, 0, 0 |
| LVS errors, antenna violations | 0, 0 |
| Worst setup slack, all corners | +1.01 ns (ss 100 °C 1.60 V): **34.5 MHz** sign-off |
| Setup slack, typical corner | +15.6 ns: about 70 MHz at tt 25 °C 1.80 V |
| Worst hold slack, all corners | +0.12 ns |
| Run time | about 4.5 hours on a 4-core GitHub runner |

**How it got there.** Four runs; each table row is a full RTL-to-GDS run.

| Run | Change | Slowest-corner result |
| --- | --- | --- |
| 1 | Defaults, 25 ns | -5.6 ns setup, hold violated at ss, 29k slew violations |
| 2 | Post-route timing and design repair on; 30 ns / AREA and 25 ns / DELAY synthesis | -3.9 ns (29.5 MHz); the DELAY strategy gained nothing and took 2 hours longer |
| 3 | Place-and-route corners set to ss / tt / ff, every corner signed off | identical to run 2: the resizer steps already use every STA corner |
| 4 | RTL: input register stage in `requant_unit`; no delay cells in repair | **+1.0 ns at 30 ns, clean at every corner** |

The critical path of runs 1 to 3 was structural: the tile-queue head selects the column bank, which picks each
requant unit's bias through a 256-bit-wide mux behind a tree of fanout buffers, and the 32-bit bias add followed in
the same cycle. No flow setting fixes that; stage 0 of `requant_unit` now registers the accumulator, the bias and
the per-sample constants (`RQ_PIPE_LAT` 6 to 7), which costs one cycle per drained layer (MNIST 18760, CIFAR-10
24360 cycles per image) and leaves every simulation result unchanged.

## 3. SRAM macros

`rtl/mem/sky130/sram_1r1w.sv` has the ports and behaviour of the behavioural `rtl/mem/sram_1r1w.sv` and builds it
from OpenRAM macros (VLSIDA/sky130_sram_macros, Apache-2.0):

| Use | Geometry | Macro |
| --- | --- | --- |
| act_buffer banks | 8 bits x depth | `sky130_sram_1kbyte_1rw1r_8x1024_8` |
| descriptor table | 32 bits x 256 | `sky130_sram_1kbyte_1rw1r_32x256_8` |
| weight buffer | 64 bits x depth | `sky130_sram_2kbyte_1rw1r_32x512_8`, two columns |

Two behaviours differ from the model and are handled in the wrapper or checked:

- A macro's output is only valid in the cycle after a read; the model holds the last read data. A hold register in
  the wrapper keeps the model's behaviour without adding latency.
- A read and a write of the same word in one cycle are undefined in the macros. `tb/sva/sram_1r1w_sva.sv` asserts
  that the design never does it, in every testbench (it found a bug in `act_buffer_tb`'s stimulus filter, not in
  the design).

`make integ-sky130` runs the 103 layer cases and both networks on the macros' own models (all bit-exact, 100 of 100
images agree with the integer model); it is part of `make ci`.

The macros' timing models come from OpenRAM's analytical model and are optimistic (511 MHz); timing that goes
through a macro will be reported as such.

## 4. Open items

- **Max slew / cap / fanout.** 28,972 / 60 / 204 design-rule violations remain, all reported as warnings by the
  flow; the slew ones are fanout-buffer inputs at the slow corner, above its 0.75 ns limit. STA uses the actual
  slews, so the setup and hold results stand, but a strict sign-off fixes them.
- **Power.** The flow's figure is vectorless (default activity on every net) and moved from 206 to 887 mW between
  runs 3 and 4 for a 2% change in cells, so it is not quoted. Power will come from switching activity of an MNIST
  inference.
- **Whole `npu_top`.** Next: an ASIC memory configuration that still runs both networks (act_buffer 16 KB,
  weight_buffer 64 KB: 49 macros, about 12.5 mm² of SRAM), hardened with the macros; the run is expected to need
  more than one 6-hour job, so the flow will be split across jobs.
