# Project Status

Shared handoff between work sessions. Update it after every meaningful change; project facts live here, not in chat history.

## Current milestone

M1 to M7 are merged: both networks (MNIST and CIFAR-10) run bit-exact in `make ci`, the ECP5 flow places and routes
the core at 58.5 MHz on the worst of three seeds (`docs/synthesis.md`), and verification runs SVA with cover
closure, a pyuvm and a SystemVerilog UVM environment in CI (ADR-019 to ADR-021). The current work is M8, RTL to GDS
on SKY130 (`docs/asic.md`, ADR-022). Step 1 (branch `feat/asic-flow`): LibreLane in GitHub Actions; `conv_engine`
hardened with zero DRC / LVS / antenna errors and setup / hold met at every corner (34.5 MHz slow corner, about
70 MHz typical); `sram_1r1w` on SKY130 OpenRAM macros, both networks bit-exact on the macro models. Step 2: the
whole `npu_top` with an ASIC memory configuration (act_buffer 16 KB, weight_buffer 64 KB) and the macros.

## Completed

- Repository skeleton: RTL / testbench / filelist / docs layout, Verilator-based CI, VCS make targets, MIT license.
- v1 architecture defined (2026-10-29): `docs/architecture.md`, `docs/programming_model.md`, `docs/verification.md`,
  `docs/decisions.md`. Key points: descriptor-driven, INT8 integer inference, 8x8 output-stationary systolic array,
  AXI4-Lite host interface, bit-exact Python golden model, Verilator CI.
- M1 (2026-11-03):
  - RTL: `rtl/npu_pkg.sv` (parameters, opcodes, error codes, `desc_t`, address-map constants),
    `rtl/compute/requant_unit.sv` (3-stage pipeline), `rtl/compute/pe.sv`. All three tops lint clean under Verilator `-Wall`.
  - Model: `model/npu_ref.py` (`requant`, `quantize_multiplier`, `pe_mac` / `pe_tile`),
    `model/gen_requant_vectors.py`, `model/test_npu_ref.py` (21 hand-computed cases).
  - Testbenches: `tb/common/npu_tb_pkg.sv` (SV reference functions), `tb/unit/requant_unit_tb.sv`, `tb/unit/pe_tb.sv`.
  - Flow: Makefile targets `lint` / `model-test` / `vectors` / `unit` / `smoke` / `ci` and `vcs-unit-<module>`;
    one filelist per unit testbench; GitHub Actions runs `make ci`.

- M2 (2026-11-03):
  - RTL: `rtl/compute/systolic_array.sv`: N x N grid of `pe`, per-row and per-column input skew, column drain
    from the shadow registers through a mux, `P >= N` tile-period contract. Lint clean under `-Wall`.
  - Model: `matmul_int` in `model/npu_ref.py`; `model/gen_gemm_vectors.py` (9 directed + random GEMM cases).
  - Testbench: `tb/unit/systolic_array_tb.sv` drives GEMMs tile by tile exactly as `conv_engine` will and checks
    data, column order, drain continuity and the exact drain start cycle.

- M3 (2026-11-03):
  - RTL: `rtl/host/axil_slave.sv` (AXI4-Lite to the internal req/ack bus, write wins same-cycle arbitration),
    `rtl/host/npu_regs.sv` (registers, 16 x 10-word descriptor table with byte strobes and reserved masks,
    host routing to the memory windows with busy rejection, argmax result, irq), `rtl/ctrl/npu_sequencer.sv`
    (layer loop, all static descriptor checks in a fixed order, FC as 1x1 CONV2D, three perf counters).
    `npu_pkg` gained the descriptor word mapping and parameter limits. All lint clean under `-Wall`.
  - Model: `desc_pack` / `desc_unpack` / `desc_check` in `model/npu_ref.py`, mirroring the sequencer's checks;
    `model/gen_desc_vectors.py`.
  - Testbenches: `tb/common/axil_master_bfm.sv` (reusable AXI4-Lite master), `tb/unit/axil_slave_tb.sv`,
    `tb/unit/npu_regs_tb.sv`, `tb/unit/npu_sequencer_tb.sv`.
  - Spec refinements recorded in `programming_model.md`: START clears DONE / ERR / ERR_CODE / RESULT.VALID;
    error 0x02 also covers PAD > 7, RQ_SHIFT, RQ_MULT range and ACT_MIN > ACT_MAX; check order documented.

- M4 (2026-11-03):
  - RTL: `rtl/mem/sram_1r1w.sv`, `act_buffer.sv` (8 byte banks, unaligned 8-byte access, 2-cycle reads),
    `weight_buffer.sv`; `rtl/host/host_mem_adapter.sv`; `rtl/compute/conv_engine.sv` (tile loops with
    incremental addressing, latency-matched pipeline into the systolic array, tile queue, double-buffered bias
    prefetch, 8 requant lanes, write-back), `pool_engine.sv`, `argmax_engine.sv`; `rtl/npu_top.sv` wiring the
    host path, sequencer, engines, memories and the busy-driven port muxes. All lint clean under `-Wall`.
  - Spec refinement: `b_base` is 8-byte aligned (sequencer, model, docs).
  - Model: `conv2d_layer`, `fc_layer`, `maxpool2x2`, `argmax`, memory-image helpers; `model/gen_layer_vectors.py`.
  - Testbenches: `tb/unit/act_buffer_tb.sv`, `conv_engine_tb.sv`, `pool_engine_tb.sv`, `argmax_engine_tb.sv`
    (real memories, guard bands); `tb/integration/npu_top_tb.sv` replaces the reset smoke test and drives
    everything through AXI4-Lite (`make integ`).

- M5 (2026-11-03):
  - `model/train_lenet.py`: float32 LeNet-5 trained with numpy only (im2col, Adam); MNIST 4 epochs reach 98.7% on
    the 10k test set in about 3 minutes on 4 cores.
  - `model/quantize.py`: calibration on 500 training images, per-tensor symmetric weights, asymmetric activations,
    folded zero points, mult / shift, memory layout and descriptors; exports `model/data/mnist/program.txt`
    (descriptors, 16208 weight words, 100 images with the integer model's prediction, full traces of two images),
    `net.json`, float16 checkpoint. Integer program accuracy 97.9% on 2000 images, equal to float32.
  - `model/npu_ref.py`: `run_program`, the memory-level executor used for every expected value.
  - `tb/integration/npu_lenet_tb.sv` (`make integ-mnist`): weights and descriptors once, then per image load,
    run, compare the class with the model; layer traces byte for byte; perf counters printed.
  - README performance table from the counters: 18635 cycles per image, 35% of peak.
  - CIFAR-10 (2026-11-04): `train_lenet.py` also reads the fast.ai mirror (`cifar10.tgz`, one PNG per image) and
    puts its test set in a fixed interleaved order (10 images per class in every 100); float32 63.0% on the 10k
    test set after 20 epochs; int8 61.8% against float32 61.75% on 2000 images; `model/data/cifar10/`
    committed; `NETS = mnist cifar10`; 24355 cycles per image (after timing round three), 42% of peak.

- M6 (2026-11-03):
  - Synthesis: `synth/` scripts and `.github/workflows/synth.yml` (sv2v + Yosys `synth_xilinx` with a per-module
    table, Yosys `synth_ecp5 -abc9` + nextpnr-ecp5 on an out-of-context wrapper with a critical-path summary),
    results and history in `docs/synthesis.md`.
  - Synthesis-driven RTL changes (ADR-016): one-hot or power-of-two-stride selects of wide arrays, running
    addresses in `conv_engine`, a narrow and then two-stage requant tail (latency 4), a shared descriptor-check
    datapath pipelined over three stages, and the sequencer fetching the current descriptor word by word through
    the register file's read port. xc7 51.2K -> 21.5K LUT; ECP5 from 173% to 42% of the LUT4s, routed.
  - `rtl/chip/`: `rst_sync`, `clk_gate`, `cdc_sync`, `async_fifo` (Gray pointers), `apb2axil`, `pix_writer`,
    `chip_regs`, `chip_top`; `npu_top` gained a stream write port granted while idle.
  - Testbenches: `tb/unit/async_fifo_tb.sv` (six clock ratios, 24k words), `tb/unit/pix_writer_tb.sv` (208 frames),
    `tb/integration/chip_top_tb.sv` (`make integ-chip`: APB loads the program, frames on the pixel clock, a frame
    during a run, rude source, clock gate; 5 MNIST images agree with the model).
  - DMA: `rtl/host/npu_dma.sv` (AXI4 master, 64-bit INCR bursts of up to 16 beats, no 4 KB crossing, load and
    store for both buffers, parameter and response errors), five DMA registers in `npu_regs`, DMA and program
    execution mutually exclusive; `npu_top` and `chip_top` expose the AXI4 master port.
  - Testbenches: `tb/common/axi4_slave_mem.sv` (byte-array memory, random stalls, error window, protocol checks);
    a DMA phase in `npu_top_tb` (operands of the largest conv and FC cases loaded by DMA, layer run, output stored
    and compared, host conflict, both error codes).
  - Timing round four (2026-11-05): `keep` on the 17 layer-constant registers of each `requant_unit` in
    `synth/ecp5.ys` (ADR-018); `conv_engine` setup products in a three-stage free-running pipeline; running
    bias prefetch pointer. ECP5 worst seed 55.9 -> 57.1 MHz, cycle counts unchanged.
  - Timing round five (2026-11-06): requant shift over two stages (RQ_PIPE_LAT 6), `conv_engine` flush window
    `2N + ABUF_RD_LAT + RQ_PIPE_LAT`, the current layer's cycle count in a local register, critical-path source
    lines and raw path in the synthesis report. ECP5 worst seed 57.1 -> 58.5 MHz; xc7 18.0K -> 16.1K LUT.
  - Timing round six (2026-11-06): register-file address windows decoded with equality tests only (exact
    for any base and size); a requant multiply split into four DSP-sized products, measured and reverted; place
    and route stopped after 45 minutes. ECP5 worst seed 58.5 -> 58.8 MHz.

- M7, step 1 (2026-11-11):
  - `tb/sva/`: eleven checker modules bound to `axil_slave`, `npu_dma`, `async_fifo`, `pix_writer`,
    `requant_unit`, `act_buffer`, `weight_buffer`, `systolic_array`, `conv_engine`, `npu_sequencer` and `npu_top`
    (92 assertions and assumptions, 76 cover properties), enabled in all 16 testbenches; `make lint-sva`.
  - Cover closure: `tb/common/verilator_main.cpp` (one `main()` for all Verilator testbenches, writes the cover
    database), `tb/sva/cover_report.py`, `make cover` in `make ci`, the table in the CI job summary; `tb/sva/mutation_run.py`.
  - Tests added for unreached scenarios: B / R back-pressure (`axil_slave_tb` phase 4), DMA bursts cut by a
    4 KB boundary and single-beat bursts in both directions (`npu_top_tb`), a NUM_DESC-layer program
    (`npu_sequencer_tb`).
- M7, step 2 (2026-11-26):
  - `tb/cocotb/`: pyuvm environment for `npu_top`: AXI4-Lite agent, AXI4 slave memory for the DMA, a
    register-level reference model driven by the monitor (golden model on shadow buffers), scoreboard, coverage
    model (104 bins, cocotb-coverage), four tests and a closure test; `make cocotb` in `make ci` and CI.
  - RTL fix: STATUS / DMA_STATUS include the done / err pulse of the read cycle; `npu_top_sva` checks status
    coherence, `npu_regs_tb` sweeps the end of a run over a STATUS read.
  - `tb/sva/mutation_run.py --cocotb`: the three detectors compared on 20 injected defects.
- M7, step 3 (2026-11-26):
  - `tb/uvm/`: SystemVerilog UVM environment for `npu_top`: AXI4-Lite agent and register adapter, reactive AXI4
    slave memory, register model of the whole map (descriptor register files, both buffers as `uvm_mem`) with an
    explicit predictor and check-on-read, scoreboard fed by the golden-model files, five covergroups, eight
    tests (UVM built-in reset / bit-bash / memory-walk, layers, descriptor errors, DMA, MNIST, all in one).
  - `make uvm` (Verilator 5.052+, stock Accellera UVM 2020.3.1) as its own CI job with a cached Verilator 5.054
    build; `make uvm-elab` (slang) in `make ci`; `make vcs-uvm` for VCS.
  - `gen_layer_vectors.py`: every kernel size with every padding class, a gap the covergroups exposed.
- M8, step 1 (2026-11-30):
  - `asic/`: LibreLane 3.0.17 configuration for `conv_engine`, `asic/summary.py` and `asic/sta_digest.py`;
    `.github/workflows/asic.yml` runs it on GitHub Actions (Nix with the FOSSi cache, SKY130A from Ciel).
  - Sign-off at every STA corner; post-route timing and design repair; no delay cells in repair.
  - RTL: `requant_unit` input register stage (`RQ_PIPE_LAT` 7), one cycle per drained layer; ECP5 keep rule
    updated (28 registers).
  - `rtl/mem/sky130/sram_1r1w.sv` on OpenRAM macros, `make integ-sky130` in `make ci`;
    `tb/sva/sram_1r1w_sva.sv` (no read and write of one word in a cycle), which found a stimulus-filter bug in
    `act_buffer_tb`.

## Milestone plan

| Milestone | Scope | Status |
| --- | --- | --- |
| M1 | `npu_pkg`, `requant_unit`, `pe`, Python requant model, unit testbenches | Done |
| M2 | `systolic_array` GEMM checked against the Python integer model | Done |
| M3 | `axil_slave`, `npu_regs`, `npu_sequencer`, error codes | Done |
| M4 | Memories, `conv_engine`, `pool_engine`, `argmax_engine`, `npu_top`; single layers bit-exact | Done |
| M5 | LeNet-5 end to end on MNIST and CIFAR-10, training and quantization scripts, CI green, README performance table | Done |
| M6 | Synthesis flow and numbers, `chip_top` (CDC / APB bridge / clock gating), AXI4 master DMA | Done |
| M7 | Verification hardening: SVA checkers and cover closure, cocotb / pyuvm environment with functional coverage, SystemVerilog UVM environment | Done |
| M8 | RTL to GDS on SKY130 with the open flow (ASIC memory configuration, SRAM macros, DRC / LVS, frequency / area / power) | Step 1 done (`conv_engine` signed off, SRAM wrapper); step 2: whole `npu_top` |

## Verification evidence

| Date | Tool | Command | Result |
| --- | --- | --- | --- |
| 2026-11-03 | Verilator 5.020, Python 3.13 | `make lint` | `npu_top`, `requant_unit`, `pe`: zero warnings under `-Wall` |
| 2026-11-03 | Python 3.13 | `make model-test` | 21 hand-computed requant cases, PE extreme-value tiles, `quantize_multiplier` normalization all pass |
| 2026-11-03 | Verilator 5.020 | `make unit-requant_unit` (seed 1) | PASS, 120034 checked: 22 hand-computed, 20000 random, 100012 Python vectors; latency fixed at 3 cycles |
| 2026-11-03 | Verilator 5.020 | `make unit-pe` (seed 1) | PASS, 2006 tiles including K = 1 and int8 extremes; forwarding delay checked every cycle |
| 2026-11-03 | Verilator 5.020 | `make unit SEED=7 REQUANT_N=20000` (testbench seed and Python vectors regenerated) | Both testbenches PASS |
| 2026-11-03 | Verilator 5.020 | Negative test: one Python vector's expected value corrupted | Testbench reports FAIL, proving the checker works |
| 2026-11-03 | Verilator 5.020 | `make clean && make ci` | All pass; this is the full GitHub Actions flow |
| 2026-11-03 | Verilator 5.020 | `make smoke` | SMOKE PASS |
| 2026-11-03 | Verilator 5.020 | `make unit-systolic_array` (seed 1) | PASS, 250 GEMM cases (11 directed, 200 random, 39 Python), 2343 tiles, 110113 elements checked; drain start cycle exact in every tile |
| 2026-11-03 | Verilator 5.020 | `make unit-systolic_array SEED=7` | PASS with regenerated Python vectors |
| 2026-11-03 | Verilator 5.020 | Negative test: one Python GEMM expected value corrupted | Testbench reports FAIL (SV-vs-Python cross-check) |
| 2026-11-03 | Verilator 5.020 | Negative test: testbench copy with one expected matrix element off by one | Monitor reports the mismatching element in every case (RTL-vs-expected check) |
| 2026-11-03 | Verilator 5.020 | `make clean && make ci` after M2 | All pass |
| 2026-11-03 | Verilator 5.020 | `make unit-axil_slave` (seed 1) | PASS, 2023 checks: 980 writes, 1041 reads, every AW/W ordering, random back-pressure, same-cycle arbitration |
| 2026-11-03 | Verilator 5.020 | `make unit-npu_regs` (seed 1) | PASS, 1153 checks: reset values, W1P / W1C / RO, descriptor words, memory windows, SLVERR cases, HOST_CONFLICT, 500 random accesses |
| 2026-11-03 | Verilator 5.020 | `make unit-npu_sequencer` (seed 1) | PASS, 2928 checks: LeNet program, NOP, start while busy, every error code, engine error, cycle-exact counters, 2000 Python descriptors with matching codes |
| 2026-11-03 | Verilator 5.020 | The three M3 testbenches with `SEED=7` | PASS |
| 2026-11-03 | Verilator 5.020 | Negative tests: one Python descriptor code flipped; register TB copy with a wrong expected ID | Both report FAIL |
| 2026-11-03 | Verilator 5.020 | `make clean && make ci` after M3 | All pass, 47 s |
| 2026-11-03 | Verilator 5.020 | `make unit-act_buffer` | PASS, 13386 unaligned reads against a byte model, 2-cycle latency |
| 2026-11-03 | Verilator 5.020 | `make unit-conv_engine` | PASS, 40 CONV2D / FC cases (K 1..7, pad 0..3, partial tiles, FC up to 400x120) bit-exact, 17648 bytes incl. guard bands; cycle counts match the section 5.5 model (FC 400->120: 6115 cycles) |
| 2026-11-03 | Verilator 5.020 | `make unit-pool_engine`, `make unit-argmax_engine` | PASS, 14 pool cases incl. odd sizes, 14 argmax cases incl. ties |
| 2026-11-03 | Verilator 5.020 | `make integ` | PASS, 68 single-layer cases through AXI4-Lite, 21870 checks; error descriptor, host access while busy, perf counters, irq |
| 2026-11-03 | Verilator 5.020 | The M4 testbenches with `SEED=7` | PASS |
| 2026-11-03 | Verilator 5.020 | Negative test: one expected output byte corrupted in the layer vectors | `make integ` reports FAIL |
| 2026-11-03 | Verilator 5.020 | `make clean && make ci` after M4 | All 12 testbenches pass, 78 s |
| 2026-11-03 | numpy 2.5 | `python3 model/train_lenet.py --net mnist` | float32 test accuracy 98.68% after 4 epochs |
| 2026-11-03 | Python 3.13 | `python3 model/quantize.py --net mnist --report 2000` | int8 program 97.9% on 2000 images, float32 97.9% on the same images |
| 2026-11-03 | Verilator 5.020 | `make integ-mnist` (100 images) | PASS: 100 of 100 predictions equal the integer model, 99 match the label, 14 layer traces byte-exact, 18635 cycles per image |
| 2026-11-03 | Verilator 5.020 | `make unit-async_fifo`, `make unit-pix_writer` (seeds 1 and 7) | PASS: 24005 words over six clock ratios; 208 frames incl. sof errors |
| 2026-11-03 | Verilator 5.020 | `make integ-chip` | PASS: 5 images through APB and the pixel stream agree with the model; back-pressure, clock gate, SOF_ERR, OVERRUN checked |
| 2026-11-03 | Verilator 5.020 | `make clean && make ci` after chip_top | 16 testbenches pass, 106 s |
| 2026-11-03 | Verilator 5.020 | `make integ-layers` with the DMA phase | PASS: 68 cases, 22068 checks; 385 AR and 3 AW bursts, zero protocol errors, DMA error codes 2 and 3 |
| 2026-11-03 | Verilator 5.020 | `make clean && make ci` after the DMA | 16 testbenches pass, 106 s |
| 2026-11-03 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | `make synth-ecp5` | Fails in placement: TRELLIS_COMB 145254 of 83640 (173%), FF 15508, DP16KD 80, MULT18X18D 130 |
| 2026-11-03 | Yosys 0.33 (GitHub Actions) | `make synth-xilinx`, per-module table | First report 51217 LUT (sequencer 19926, regs 14926); after the M6 area work 21112 LUT, 4287 MUXF, 16878 FF, 112 DSP48E1, 40 RAMB36 (`docs/synthesis.md`) |
| 2026-11-03 | Verilator 5.020, Python 3.13 | requant narrow tail: `make unit-requant_unit` plus an off-line algorithm check | PASS 122557 checks incl. 2523 saturation-boundary vectors; 415620 algorithm cases equal the golden model; two mutations fail the testbench |
| 2026-11-03 | Verilator 5.020 | Shared descriptor check: `make unit-npu_sequencer DESC_N=60000` with seeds 11 and 12 | PASS, 120000 random descriptors agree with the Python model; a mutation fails the testbench |
| 2026-11-03 | Verilator 5.020 | Descriptor fetch: `make unit-npu_sequencer`, `make unit-npu_regs` | PASS: 20650 fetched words with 6917 grant stalls; the table walked twice through the read port under host reads; mutations of the grant priority and of the word order fail |
| 2026-11-03 | Verilator 5.020 | `make clean && make ci` after the descriptor fetch | 16 testbenches pass; MNIST 18723 cycles per image (+11 per layer for the descriptor fetch), array busy 16288 |
| 2026-11-03 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | `make synth-ecp5` (`synth_ecp5 -abc9`, out-of-context wrapper) | Routed: `d08daa1` 33752 LUT4 cells (40%), 28.8 MHz; `95e6fe1` 42.4 MHz; `cd30631` (router2) 35590 (42%), 17360 FF, 116 MULT18X18D, 80 DP16KD, 34.8 MHz; critical path now the host register read through the descriptor mux |
| 2026-11-05 | Verilator 5.020 | Registered `act_buffer` requests, split check stage O: unit testbenches, `make clean && make ci` | PASS; mutations (rotation from the wrong stage, wait count of three) fail; MNIST 18755 cycles per image (+1 per layer), array busy 16288 |
| 2026-11-05 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | Three-seed sweep of `93eac9a` | 62.0 / 60.9 / 55.9 MHz, worst 55.9 (was 50.8); xc7 17866 LUT, 14469 FF; ECP5 24516 LUT4 cells (29%) |
| 2026-11-05 | Verilator 5.020 | `conv_engine` setup pipeline and running prefetch pointer: `make clean && make ci` | PASS, MNIST 18755 and CIFAR-10 24355 cycles per image (unchanged); six mutations (no max, K instead of K * K, OH * OH, pointer frozen, step of two, reloaded per n_tile) fail `conv_engine_tb`; a tile period that settles 16 cycles late fails it as well |
| 2026-11-05 | Yosys 0.33 | `keep` selection on a small eight-unit example | Exactly 17 register cells selected; without `keep` the identical registers merge, with it every unit keeps its copy |
| 2026-11-05 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | Three-seed sweeps of `f46e958`, `d64fd0c`, `99104df` | Worst 54.9, 50.2, then 57.1 MHz; `99104df`: 57.1 / 60.5 / 57.6 MHz, xc7 17987 LUT, 14491 FF, 110 DSP48E1; ECP5 27310 LUT4 cells (32%), 14964 FF |
| 2026-11-06 | Verilator 5.020, Python 3.13 | Requant shift over two stages: `make clean && make ci`, an off-line check, mutations | PASS, MNIST 18755 and CIFAR-10 24355 cycles per image (unchanged); the two-step saturated value equals the one-step value on 491164 cases (every shift amount, every boundary); dropping the range flag, a logical fine shift, the sign from the low part, wrong fine-shift bits, no room for the fine shift, and a flush window one cycle short each fail; the low part one bit short survives, an equivalent mutant (it only changes values that clamp anyway) |
| 2026-11-06 | Verilator 5.020 | Local layer cycle count: `make ci`, mutations | PASS, per-layer counts unchanged; a count that runs on across layers, restarts at 1, or is not cleared at START fails `npu_sequencer_tb` |
| 2026-11-06 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | Three-seed sweeps of `dc3b7cc` and `1e543d1` | Worst 56.0, then 58.5 MHz; `1e543d1`: 67.2 / 58.5 / 58.8 MHz, xc7 16112 LUT, 2040 MUXF, 14971 FF; ECP5 21910 LUT4 cells (26%), 15437 FF |
| 2026-11-06 | Verilator 5.020 | Address windows by equality: exhaustive comparison with the old decode, `make ci`, mutations | 1064960 comparisons agree (all 2^20 addresses, all 4096 register offsets), also with 24 KB and 96 KB buffers; all testbenches pass; a descriptor window one granule short, a logits window without its first granule, a halved register space, or a descriptor offset without its low bits fails `npu_regs_tb` |
| 2026-11-06 | Verilator 5.020 | Four DSP-sized partial products (reverted): `make ci`, mutations | PASS, cycle counts unchanged; the low sum part read as signed, the low-low term sign-extended, or the weights 2^16 and 2^17 swapped fail `requant_unit_tb` |
| 2026-11-06 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | Three-seed sweeps of `b9210b7` and `a1352bc` | `b9210b7`: 59.4 / 58.8 / 60.6 MHz, xc7 16050 LUT, 1936 MUXF; ECP5 21653 LUT4 cells (25%). `a1352bc`: seed 1 did not finish routing in two hours, seeds 2 and 3 at 59.0 and 58.2 MHz; reverted |
| 2026-11-11 | Verilator 5.020 | SVA checkers in all testbenches: `make clean && make ci` | All 16 testbenches and both networks pass with the assertions enabled; `make lint-sva` clean; 120 s against 113 s without assertions |
| 2026-11-11 | Verilator 5.020 | `make cover`, first report | 69 of 77 cover properties reached; unreached: B and R waiting for the master, DMA single-beat and 4 KB-split bursts (read and write), a 16-layer program, a blocked pixel write |
| 2026-11-11 | Verilator 5.020 | `make cover` after the added tests | 76 of 76 reached, no waivers; the new DMA transfers across 4 KB boundaries move the data correctly |
| 2026-11-11 | Verilator 5.020 | Mutation run for the assertions: 19 RTL defects, one at a time, each run with and without `--assert` | An assertion fails in all 19 (AXI hold rules, joint AW/W accept, response data, 4 KB crossing, WLAST, AWLEN, Gray code, FIFO read hold, latencies, output range, drain start, shared weight port, memory access while idle, counter sum, busy without done, pixel grant, write without grant, beat outside a tile). Without assertions the testbenches catch 16; three are seen only by assertions (an extra beat in a padded tile, the pixel grant during a DMA, a pixel write without the grant), all interface-contract violations that the current environment masks |
| 2026-11-26 | Verilator 5.020, cocotb 1.9.2, pyuvm 5.0.0, cocotb-coverage 1.2.0 | `make cocotb` | 4 tests and closure pass: 21090 scoreboard checks, 94 runs, 233 DMA transfers, 0 errors; functional coverage 104 of 104 bins; 30 s |
| 2026-11-26 | Verilator 5.020, cocotb | First runs of the pyuvm environment | Scoreboard: STATUS (and DMA_STATUS) read as all clear right after a run; traced to busy falling one edge before DONE is registered. With the fix reverted, `npu_top_sva.a_status_coherent` fires in the pyuvm run and the new `npu_regs_tb` sweep fails |
| 2026-11-26 | Verilator 5.020 | `make clean && make ci` with the pyuvm environment | All SystemVerilog testbenches, both networks and the pyuvm tests pass; cover properties 78 of 78 over 17 runs; 190 s |
| 2026-11-26 | pyslang 12.2.0, Accellera UVM 2020.3.1 | `make uvm-elab` | `tb/uvm` with RTL and SVA checkers: 0 errors, 0 warnings; also 0 / 0 against IEEE 1800.2-2017. Injected type, member and covergroup errors are reported |
| 2026-11-26 | Verilator 5.020 | `npu_vectors.svh` readers on the real files (UVM stubbed) | 68 layer cases with packed descriptors equal to `desc_pack`, 2000 descriptor vectors, MNIST program: 8 layers, 16208 weight words, 100 images, 7 traces on image 0 |
| 2026-11-26 | Verilator 5.054 (source build), Accellera UVM 2020.3.1 | `make uvm` | 8 of 8 tests pass: reset values, bit-bash, memory walk of both buffers, 103 layer cases, 732 error and 302 NOP descriptor vectors, 33920 DMA bytes each way, 100 MNIST images agree with the integer model; `npu_full_test` coverage 100% on all five covergroups; about 5 minutes |
| 2026-11-27 | LibreLane 3.0.17, SKY130A (GitHub Actions) | `conv_engine`, 25 ns, defaults | Flow complete; DRC, LVS, antenna clean; setup -5.6 ns and hold -0.16 ns at ss_100C_1v60 (typical +9.4 ns) |
| 2026-11-28 | LibreLane 3.0.17 | `conv_engine`, post-route repair; 30 ns AREA 0 / 25 ns DELAY 1 | -3.9 ns at ss (29.5 MHz), hold clean / -6.8 ns, hold violated, job time limit in KLayout |
| 2026-11-28 | LibreLane 3.0.17 | `conv_engine`, PnR corners ss / tt / ff, every corner signed off, 33 / 30 ns | Identical to the run before at 30 ns (the resizer already uses every corner); -3.7 ns at 33 ns |
| 2026-11-30 | LibreLane 3.0.17 | `conv_engine` with the requant input stage, no delay cells, 30 / 40 ns | **Clean at every corner**: worst setup +1.01 ns at 30 ns (34.5 MHz ss), typical +15.6 ns, hold +0.12 ns; DRC / LVS / antenna 0; 2.97 mm² die, 188,532 cells; 28,972 / 60 / 204 max slew / cap / fanout warnings remain |
| 2026-11-30 | Verilator 5.020 | `make unit integ`, `make integ-sky130` with the requant input stage | All pass; MNIST 18760, CIFAR-10 24360 cycles per image (+1 per drained layer); both networks 100 of 100 on the SRAM macro models |
| 2026-11-30 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | Three-seed sweep of `48e79c6` | 58.5 / 70.6 / 75.4 MHz; xc7 16075 LUT, 1909 MUXF, 16011 FF; ECP5 21463 LUT4 cells (25%), 16246 FF |
| 2026-11-26 | Verilator 5.054 | `mutation_run.py --uvm-only`, 20 defects, assertions off | The UVM environment alone catches 14, the same set as the pyuvm scoreboard; hangs end at the handshake watchdogs, DMA defects at the AXI4 rule checks (the 4 KB defect was first seen only through coverage closure, which led to the rule checks) |
| 2026-11-26 | Verilator 5.054 | First full UVM run | `cg_layer` at 81.9%: the layer vectors never used kernel sizes 2, 4, 6 or padding above 3. 35 directed cases added; `npu_top_tb` (103 cases), `conv_engine_tb` (75) and the UVM tests match the model on all of them |
| 2026-11-26 | Verilator 5.020, cocotb | `mutation_run.py --cocotb`, 20 defects | SVA checkers 19, SystemVerilog testbenches alone 17, pyuvm scoreboard alone 14; every defect caught by at least one (details in `docs/verification.md` 2.3) |
| 2026-11-04 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | Three-seed sweep of `main` (`5cc8e3d`) | 56.2 / 45.9 / 40.4 MHz, three different critical paths |
| 2026-11-04 | Verilator 5.020 | Registered pool write port, channel mask in the tile queue, two-stage requant multiply: unit testbenches, `make clean && make ci` | PASS; mutations (early capture, off-by-one mask, signed low half) fail; cycle counts unchanged |
| 2026-11-04 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | Three-seed sweep of `cb95def` | 60.5 / 50.8 / 52.6 MHz, worst 50.8 (was 40.4); xc7 17886 LUT, 14012 FF; ECP5 24247 LUT4 cells (28%) |
| 2026-11-04 | Verilator 5.020 | Descriptor table in a RAM: `make unit-npu_regs`, `make clean && make ci` | PASS (2595 checks incl. never-written words, first strobed writes, a second reset); dropping the valid masking or the first-write fill fails the testbench; 16 testbenches pass, MNIST cycles unchanged (18747) |
| 2026-11-04 | Yosys 0.33, nextpnr-ecp5 0.6 (GitHub Actions) | Synthesis workflow on `75472a4` | xc7 18364 LUT, 3277 MUXF, 12885 FF, 111 DSP48E1, 40 RAMB36 + 1 RAMB18; ECP5 24970 LUT4 cells (29%), 12546 FF, 81 DP16KD, 116 MULT18X18D, 56.2 MHz (router2) |
| 2026-11-03 | Verilator 5.020 | requant_unit split into 4 stages: `make clean && make ci` | 16 testbenches pass; requant latency checked at 4 cycles on every vector; MNIST cycles unchanged (18747) |
| 2026-11-04 | numpy 2.5, Pillow 12.3 | `python3 model/train_lenet.py --net cifar10` (fast.ai mirror, channel means 125.3 / 123.0 / 113.9 as published) | float32 test accuracy 62.96% after 20 epochs |
| 2026-11-04 | Python 3.13 | `python3 model/quantize.py --net cifar10 --report 2000` | int8 program 61.80%, float32 61.75% on the same 2000 images |
| 2026-11-05 | Verilator 5.020 | `make integ-cifar10` after merging timing round three | PASS: 100 of 100 predictions equal the integer model, 24355 cycles per image (+1 per layer), array busy 21888 |
| 2026-11-04 | Verilator 5.020 | `make integ-cifar10`, `make clean && make ci` | PASS: 100 of 100 predictions equal the integer model, 59 match the label, 14 layer traces byte-exact, 24347 cycles per image; a program copy with one changed prediction fails; all testbenches and both networks pass |
| 2026-11-03 | Verilator 5.020 | Pipelined descriptor check: `make unit-npu_sequencer` (2000 descriptors, and 60000 each with seeds 11 and 12), `make clean && make ci` | PASS; a mutation of the error priority fails; MNIST 18747 cycles per image (+3 per layer), array busy 16288 |

## Next steps

1. M8 step 2: `npu_top` with an ASIC memory configuration (act_buffer 16 KB, weight_buffer 64 KB, both networks
   still fit) and the SRAM macros, the flow split across jobs to stay inside the 6-hour limit.
2. M8: fix the remaining max-slew / cap / fanout warnings; power from the switching activity of an MNIST inference.
3. Optional: the UVM tests on Vivado XSim (free, UVM 1.2) or VCS as a second simulator.
4. Timing, if more is wanted: physical measures only (`docs/synthesis.md`).

## Known limitations

- The open flow is Verilator (5.020 packaged, 5.054 built from source for UVM); a commercial simulator is not
  required for any result in this repository.
- The SystemVerilog UVM environment compiles out the UVM HDL backdoor (no Verilator backend in the Accellera
  release); nothing in it uses backdoor access.
- The design is derived from the requirements documented in `docs/`; no third-party proprietary specifications are used.

## Decision log

Full reasoning in `docs/decisions.md`; this is an index.

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-07-13 | Use the `.sv` extension for SystemVerilog | Unambiguous language, simulator friendly |
| 2026-07-13 | Keep RTL and testbenches in separate trees | Clear synthesis boundary, separate organization of verification code |
| 2026-07-13 | The local repository is the single source of truth | Nothing is taken from the machine that hosts the commercial simulator |
| 2026-10-29 | Descriptor-driven programmable compute core (ADR-001) | One RTL for different networks |
| 2026-10-29 | INT8 integer inference, TFLite-style requantization (ADR-002/003) | Small area, bit-exact |
| 2026-10-29 | 8x8 output-stationary systolic array (ADR-004/005/006) | Simple memory access, no partial-sum SRAM |
| 2026-10-29 | AXI4-Lite host interface, DMA deferred to M6 (ADR-007) | SoC integration standard; verify the compute core first |
| 2026-10-29 | Verilator as the primary simulator (ADR-010) | Reproducible by anyone, runs in CI |
| 2026-10-29 | Support both MNIST and CIFAR-10 (ADR-011) | Demonstrates programmability, covers the RGB path |
| 2026-10-29 | One branch and one pull request per milestone (ADR-013) | The PR history records the engineering process |
| 2026-11-03 | Synthesis-driven RTL changes: decoded selects, running addresses, descriptor fetch (ADR-016) | The first per-module report showed two thirds of the LUTs in unintended muxes |
| 2026-11-04 | Descriptor table in a 1R1W RAM with per-word valid bits (ADR-017) | Removes the critical register-read mux and 5K flip-flops, keeps reset value and latencies |
| 2026-11-05 | Keep every requant unit's copy of the layer constants in ECP5 synthesis (ADR-018) | Merged copies drove eight units from one register; 896 flip-flops buy a local route |
| 2026-11-11 | Assertions in bound checkers, cover-property closure as a CI gate (ADR-019) | RTL stays free of verification code; unreached scenarios become a measured, failing fact |
| 2026-11-26 | A pyuvm environment with a register-level reference model driven by the monitor (ADR-020) | UVM structure in CI with the open simulator; checks bus behaviour against the spec, whatever the stimulus |
| 2026-11-26 | A SystemVerilog UVM environment fed by golden-model files, run on Verilator 5.054 in CI (ADR-021) | Register model and built-in register sequences; one source of expected data; reproducible without a commercial simulator |
| 2026-11-30 | LibreLane on SKY130 in GitHub Actions, signed off at every corner; requant input stage (ADR-022) | Reproducible RTL-to-GDS; the slow-corner path was structural, so the fix is in the RTL |

## VCS run log

| Date | Commit | VCS version | Test | Result | Notes |
| --- | --- | --- | --- | --- | --- |
| - | - | - | - | Not yet run | - |
