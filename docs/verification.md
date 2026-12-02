# NPU v1 Verification Plan

One goal: every layer output of the RTL matches the Python integer golden model bit for bit, and anyone who clones
the repository can reproduce that with a single command.

## 1. Reference model and data

Directory `model/`:

| File | Purpose | Depends on |
| --- | --- | --- |
| `train_lenet.py` | Trains fp32 LeNet-5 with numpy only (im2col convolutions, Adam), one run each for MNIST and CIFAR-10; writes `model/out/<net>/fp32.npz`, `calib.npz`, `test.npz` | numpy; MNIST downloads automatically, CIFAR-10 needs the Toronto archive. Optional: simulation runs without it |
| `quantize.py` | Post-training quantization: symmetric per-tensor weights, activation range from a calibration set (post-ReLU ranges start at 0); computes RQ_MULT / RQ_SHIFT; folds the zero point into the bias; builds the memory layout and descriptors; writes `model/data/<net>/program.txt`, `net.json` and a float16 copy of the checkpoint | numpy, reads the trainer's output or the committed float16 checkpoint |
| `npu_ref.py` | Pure-integer golden model: requant, GEMM, conv2d / fc / maxpool / argmax layers, memory-image helpers, descriptor checks, and `run_program`, which executes a descriptor list against the two memories exactly like the hardware | none |
| `gen_requant_vectors.py`, `gen_gemm_vectors.py`, `gen_desc_vectors.py`, `gen_layer_vectors.py` | Unit and single-layer vectors generated into `build/` at build time | none |
| `data/<net>/program.txt` | Committed: descriptors, the weight-buffer image, 100 test images with the integer model's prediction and label, and every layer's output bytes for the first two images | - |

Rules:

- `npu_ref.py` is the only source of truth. PyTorch only produces weights; every expected value after that comes from the integer model.
- Committed data files are generated with a fixed random seed; the scripts can regenerate them and the result can be diffed.
- Committed data stays small: one `program.txt` per network (weights, 100 images, two full traces) plus the
  float16 checkpoint. Unit-level random vectors are generated into `build/` at build time and are not committed.
- `model/test_npu_ref.py` holds hand-computed cases and runs with `make model-test`; the same hand-computed values
  are repeated in the matching SystemVerilog testbench, giving a four-way cross-check:
  hand calculation, Python, SV reference function, RTL.

## 2. Verification levels

### 2.1 Unit level (one self-checking testbench per module, `tb/unit/<module>_tb.sv`)

| Module | Stimulus | Check |
| --- | --- | --- |
| `requant_unit` | Random acc / bias / mult / shift / zero point, plus directed cases for saturation, rounding exactly at 0.5 and shift extremes, and boundary vectors on both sides of the internal 14-bit saturation and of the int8 window for every shift | Compared one by one with the SV integer reference function; that function is in turn cross-checked against Python |
| `pe` | Random int8 sequences with first / last flags | Accumulated value and shadow timing |
| `systolic_array` | GEMMs driven tile by tile as `conv_engine` will: M up to 64, K from 1 to 512, N up to 32, partial tiles with random garbage in unused lanes, random idle cycles anywhere, N-K idle cycles after tiles with K < N; data modes include all -128 and random extremes | Every drained element equals the SV integer matrix product (itself cross-checked against Python GEMM vectors); column order 0..N-1; `drain_valid_o` never drops mid-drain; the drain starts exactly N-1 edges after the last beat |
| `act_buffer` | Random unaligned 8-byte reads and writes with byte enables, same-cycle read and write to different rows, read the cycle after a write, buffer-edge wrap, back-to-back reads | Compared with a byte-array model in SV; fixed 2-cycle latency |
| `conv_engine`, `pool_engine`, `argmax_engine` | Single-layer cases from `model/gen_layer_vectors.py` (directed kernel sizes, paddings, partial tiles, FC shapes, odd pool sizes, argmax ties, plus random), with the real memories; images loaded through the memory write ports, a guard band around the output region | Output region bit-exact with the Python model, guard bands untouched, no writes outside the region or while idle; argmax index and logits |
| `axil_slave` | `tb/common/axil_master_bfm.sv` drives every AW/W ordering, random response back-pressure and a same-cycle read/write; a responder model answers after random delays and flags errors by address | Data and strobes reach the responder, read data and response codes, AXI4-Lite rules (valid held until ready, readies only with valids, no simultaneous read and write accept), one internal-bus transaction at a time, write wins arbitration |
| `npu_regs` (behind `axil_slave`) | Testbench plays the sequencer, the argmax engine and both memories; directed register sequences plus random mixed traffic against a reference | Reset values, RW / RO / W1P / W1C, START side effects, irq, descriptor words with byte strobes and reserved masks, never-written words reading 0, a first strobed write clearing the other bytes (also after a second reset, when the RAM still holds old words), the sequencer's descriptor read port (the whole table walked twice while the host keeps reading descriptor words: grant only without a same-cycle host read, data one cycle after the grant), memory-window routing, SLVERR for unmapped / misaligned / busy accesses, HOST_CONFLICT |
| `npu_sequencer` | Stub engines with random latency or injected errors, a model of the register file's descriptor read port with random grant stalls, a LeNet-5 program, NOP layers, start while busy, one directed case per check, descriptors from `model/gen_desc_vectors.py` | Engine order and forwarded descriptors (FC view), done / busy / cur_layer timing, every error code with the failing layer, the three counters against a cycle-exact model, error codes equal to the Python model on 2000 random descriptors, descriptor requests only for the current layer and in word order |
| `pool_engine`, `argmax_engine` | Random tensors | Match numpy |
| `async_fifo` | Two unrelated clocks swept over six ratios, random stalls on both sides, 24k words | Order and content against a queue model, no underflow, occupancy from the DUT pointers never above DEPTH |
| `pix_writer` | Random frames at random bases with lengths that are not multiples of 8, random port stalls, a byte before sof, a sof inside a frame | Bytes land exactly in the frame region (guard bytes untouched), frame-done count, error pulses |
| `npu_dma` (inside `make integ-layers`) | The biggest layer case replayed with DMA loads of image, weights and biases from `axi4_slave_mem`, the layer run, the output stored back by DMA; a host access and a START during a DMA; misaligned length, out-of-range destination, SLVERR on read and on write | Stored output equals the model; HOST_CONFLICT and ignored START; error codes 2 and 3; the memory model sees no protocol violation |
| `chip_top` (`make integ-chip`) | Two clocks (100 MHz system, about 37 MHz pixel); APB loads the program through the bridge; frames arrive on the pixel stream; a frame streamed during a run; a rude source; the clock gate | Every prediction equals the integer model; FRAME_DONE and PIX_FRAMES; back-pressure through the FIFO; SOF_ERR and OVERRUN; PSLVERR on the core window while gated |

### 2.2 Integration level (`tb/integration/npu_top_tb.sv`, `make integ`)

1. Single CONV2D, FC, MAXPOOL and ARGMAX layers from the same layer vectors: images loaded over AXI4-Lite with
   32-bit writes and strobes, descriptor and LAYER_CNT written, START, STATUS polled, output region and guard bands
   read back and compared with the golden model; ARGMAX checked through RESULT and LOGITS. (M4)
2. Around the cases: ID, an error descriptor in layer 1 of a 2-layer program (ERR, ERR_CODE, CUR_LAYER) followed by
   normal runs, a host memory read rejected while busy with HOST_CONFLICT, perf counters, DONE W1C and irq. (M4)
3. Full 8-layer LeNet-5 (`tb/integration/npu_lenet_tb.sv`, `make integ-<net>`): weights and descriptors loaded
   once, then per image the input is written, the run started and RESULT compared with the integer model's
   prediction; every prediction must agree (bit-exact end to end, not merely the same accuracy). For the first two
   images every layer's output region is read back and compared byte for byte. The per-layer cycle counts of the
   first image are printed for the README table. (M5: MNIST and CIFAR-10, each with its own data files)
4. Error injection: at least one case per error code at the unit level (M3) and an error descriptor with recovery
   at the top level (M4).

### 2.3 Assertions and cover properties (SVA in `tb/sva/`, bound to the RTL)

One checker module per RTL module, attached with `bind`, so the RTL files carry no verification code and every
testbench that contains the module runs its checker (`--assert`). Three kinds of property, by name prefix:

- `m_*` (`assume`): what the environment must do, for example AXI valid held until ready, the tile period of at
  least ARR_N, an acknowledge no earlier than the cycle after the request. In simulation they check the
  testbenches and the neighbouring RTL.
- `a_*` (`assert`): what the module guarantees.
- `c_*` (`cover`): scenarios the regression must reach.

| Checker | Asserted |
| --- | --- |
| `axil_slave_sva` | AXI4-Lite handshakes on all five channels; AW and W accepted together; one transaction in flight; each response belongs to an accepted and acknowledged request and carries its error flag and read data (a small reference model); one request pulse per transaction with the accepted payload |
| `npu_dma_sva` | AXI4 master handshakes; every burst 64-bit INCR, aligned, at most MAX_BURST beats, never across a 4 KB boundary; WLAST on the last beat; one burst outstanding; done only with exactly `len` bytes moved and no error response; nothing driven while idle |
| `async_fifo_sva` | Gray pointers are the code of the binary pointers and change one bit per step; occupancy never above DEPTH; `rd_valid_o` only with a word stored; the read word held until taken |
| `pix_writer_sva` | Writes only with the grant; byte enables a run of low lanes; no stream byte taken while a pack waits |
| `requant_unit_sva` | `valid_o` is `valid_i` delayed by RQ_PIPE_LAT; `q_o` inside [act_min, act_max] |
| `act_buffer_sva`, `weight_buffer_sva` | Read valid exactly ABUF_RD_LAT / WBUF_RD_LAT cycles after the request |
| `sram_1r1w_sva` (every bank of both buffers and the descriptor table) | No read and write of the same word in one cycle (undefined in the SKY130 SRAM macros, `docs/asic.md`) |
| `systolic_array_sva` | The drain starts exactly N cycles after the last beat, only then, and presents columns 0..N-1 in order without a gap |
| `conv_engine_sva` | Tile queue never overflows or underflows and is empty at done; exactly K_total beats per tile; the weight port is never claimed by a beat and a bias prefetch together; writes only with requant results; memory accesses only while busy |
| `npu_sequencer_sva` | Engine starts are exclusive single pulses with the matching opcode (FC in its 1x1 view); a run ends with exactly one of done or err, in the cycle busy falls; the per-layer counts add up to the total |
| `npu_top_sva` | One engine at a time; DMA and a run exclusive; host memory accesses only while idle; the weight buffer never written during a run |

The properties use `|->`, `|=>`, `$stable`, `$onehot0` and `$countones`: the subset Verilator 5.020 supports
(no `##` delays, no property `and`). Multi-cycle facts are expressed with a few
reference registers inside the checker, which also keeps them independent of the DUT's state encoding.

**Cover closure.** Every run writes its cover-property counts (`+cov=`, `tb/common/verilator_main.cpp`);
`make cover` merges them over all testbenches and fails if a cover property was never reached, unless
`tb/sva/cover_waivers.txt` lists it with a reason (a waiver for a property that is reached fails too). The first
report found eight scenarios no test reached: B and R waiting for BREADY / RREADY (the BFM's response delay was
shorter than the slave's response time), a single-beat DMA burst and a burst cut by a 4 KB boundary in either
direction, a program using all 16 descriptors, and a blocked pixel write. Tests were added for the first seven
(`axil_slave_tb` phase 4, the burst-shape transfers of the DMA phase, the NUM_DESC program in
`npu_sequencer_tb`); the last became an environment assumption plus a cover in `pix_writer_sva`.

**Do the checks fire?** `tb/sva/mutation_run.py --cocotb --uvm` injects one RTL defect at a time and runs four
detectors on it: the affected SystemVerilog testbench with the assertions, the same testbench without them, the
pyuvm environment of section 2.4 without them (its scoreboard only), and the SystemVerilog UVM environment of
section 2.5 without them (`npu_full_test`: register model, scoreboard, AXI rule checks, sequence checks, coverage
closure). Of 20 defects:

| Detector | Caught | Missed |
| --- | ---: | --- |
| SVA checkers (in the SystemVerilog regression) | 19 | the STATUS gap of section 2.4 (its property is bound at `npu_top`; the unit testbench catches it, and the assertion fires in the pyuvm run) |
| SystemVerilog testbench checks alone | 17 | an extra beat in a padded tile, the pixel grant during a DMA, a pixel write without the grant |
| pyuvm scoreboard alone | 14 | both FIFO defects and the pixel writer (outside `npu_top`), the per-layer cycle counter (not predicted), the extra beat in a padded tile, the pixel grant during a DMA |
| SystemVerilog UVM environment alone | 14 | the same six: the pixel port is tied off in its top level, and neither environment predicts cycle counts or the timing of a padded tile |

Every defect is caught by at least one detector, and the three layers miss different things: the assertions see
interface-contract violations that do not change any result today; the scoreboard checks the bus behaviour a
host sees, independent of how the tests were written; the procedural testbenches check exact internal timing
that neither of the others predicts. Four of the scoreboard's catches are test timeouts (the DUT stops
answering), which is what the per-test simulated-time limit is for. In the UVM environment the same hangs are
reported by the handshake watchdogs of its driver and slave memory (`AXIL/HANG`, `AXI/HANG`), and the DMA defects
by its AXI4 rule checks (`AXI/4K`, `AXI/WLAST`). Verilator 5.052 and later enable assertions by default, so the
UVM column is built with `--no-assert`.

### 2.4 cocotb / pyuvm environment for `npu_top` (`tb/cocotb/`, `make cocotb`)

A class-based environment in the UVM structure, written with pyuvm on cocotb so that it runs with the open
simulator in CI. The DUT is `npu_top` with the SVA checkers of section 2.3 bound in.

| Component | File | Role |
| --- | --- | --- |
| AXI4-Lite agent | `npu_env/axil.py` | Sequencer, driver (AW / W together, AW first or W first; random BREADY / RREADY delay), passive monitor that rebuilds every transaction from the pins and publishes it on an analysis port |
| AXI4 slave memory | `npu_env/axi_mem.py` | Answers the DMA master: random stalls on all five channels, one burst at a time, a sparse memory whose unwritten bytes read as a function of their address |
| Reference model | `npu_env/ref_model.py` | Register-level model of `npu_top` driven only by monitored traffic (below) |
| Scoreboard | `npu_env/scoreboard.py` | Compares every read response, every write response and every DMA store with the model; prints the recent transactions with the first mismatch |
| Coverage model | `npu_env/coverage.py` | cocotb-coverage points and crosses, sampled from what the model predicts and the monitor observes |
| Sequences | `npu_env/sequences.py` | Host procedures of `programming_model.md` (load a buffer over AXI4-Lite or by DMA, write a program, START, poll, read results), composed into the test sequences |
| Stimulus | `npu_env/layers.py` | Random layers and chained programs the golden model accepts, plus directed corner layers |

**Reference model.** It keeps shadows of the registers, the descriptor table and both buffers, updated from every
completed write the monitor reports. An accepted START runs the whole program on the shadows with
`model/npu_ref.py` (`desc_check` first, so an invalid layer stops the run with its error code and layer index); an
accepted DMA start moves the bytes between the shadows and the memory model, or predicts the parameter error.
Completion is not visible on the bus, so after a start the model is "maybe busy": a memory access may then be
rejected (SLVERR, which sets HOST_CONFLICT in the model too) or succeed, and a STATUS read with BUSY clear, or a
successful memory access, resolves it. Performance counters are not predicted (their consistency is an SVA
property).

**Tests** (`test_npu.py`, one environment per test, each reset):

- `RandomLayerTest`: 20 directed corner layers (every kernel size, every padding, K_total exactly 8, full and
  partial output tiles, odd pool sizes, 1, 9 and 16 logits) and 40 random single layers; inputs loaded over
  AXI4-Lite or by DMA, outputs read back over AXI4-Lite or stored by DMA, at random.
- `ProgramTest`: chained programs of 3, 5, 8, 12 and 16 descriptors (conv, pool, FC, ARGMAX, NOP), the data
  ping-ponging between two act_buffer regions.
- `ErrorTest`: an invalid field in a random layer of a random program (every error code), layer counts 0, 17
  and 31, misaligned and unmapped accesses, and memory accesses rejected during a run.
- `DmaTest`: loads and stores of 8 to 2048 bytes to both buffers, half of them starting just below a 4 KB
  boundary, and the rejected parameter cases.
- `coverage_closure`: fails unless every bin of the coverage model was hit; the database is written to
  `build/cocotb/functional_coverage.yml`.

**Functional coverage** (104 bins): opcode x outcome, error code and position, program length; kernel size,
padding, K_total below / at / above N, partial output tiles, more than one n_tile, ReLU, shift range and input
zero point of CONV2D / FC; odd pool sizes; ARGMAX lengths; DMA direction x buffer, length, 4 KB crossing,
rejected parameters; AXI4-Lite write order, response wait, window x kind x response, misaligned accesses.

**What it found.** The host sequences poll STATUS until BUSY clears, as a driver would, while the SystemVerilog
testbenches poll DONE. The scoreboard reported STATUS reads with BUSY, DONE and ERR all clear right after a run:
the engines drop busy in the cycle they pulse done and the register file set DONE an edge later, so a read
answered in that cycle missed both. The same gap existed for DMA_STATUS. The register file now includes the
pulse in the read; `npu_top_sva` checks the property and `npu_regs_tb` has a directed test for it.

### 2.5 SystemVerilog UVM environment for `npu_top` (`tb/uvm/`, `make uvm`)

The same DUT in a SystemVerilog UVM environment on the Accellera UVM library, written to the common subset of
UVM 1.2 and IEEE 1800.2. It runs on Verilator 5.052 or later (the first releases that run UVM; CI builds
5.054) and on VCS (`make vcs-uvm`). Where the pyuvm environment of section 2.4 brings its own reference model, this one
takes every expected value from the golden-model files and puts the register checking into a UVM register model.

| Component | File | Role |
| --- | --- | --- |
| Interfaces | `axil_if.sv`, `axi_if.sv`, `irq_if.sv` | Clocking blocks for the driver, the monitor and the slave memory; idle levels during reset |
| AXI4-Lite agent | `axil_agent.svh` | `axil_item` with random handshake timing (drawn at creation, see below), sequencer, driver (AW first, W first or both), monitor publishing each completed transaction, a handshake watchdog, and `axil_reg_adapter` (byte enables pass through) |
| AXI4 slave memory | `axi_slave_mem.svh` | Reactive slave for the DMA: random stalls, one burst per direction, an SLVERR window, a sparse memory with a backdoor; checks the burst rules (64-bit INCR, at most 16 beats, aligned, no 4 KB crossing, WLAST) and has a watchdog inside bursts; publishes every burst with its data |
| Register model | `npu_reg_model.svh` | Every register and field of `programming_model.md`, the 16 descriptors as register files (W0..W9, fields named as in section 3), act_buffer and weight_buffer as `uvm_mem` |
| Golden data | `npu_vectors.svh` | Readers for `gen_layer_vectors.py`, `gen_desc_vectors.py` and `program.txt` files; the environment has no model of its own |
| Scoreboard | `npu_scoreboard.svh` | Expectations posted by the sequences, compared with what the monitors observe: buffer bytes read over AXI4-Lite, register words, bytes the DMA writes to external memory. An expectation never observed fails the test |
| Coverage | `npu_coverage.svh` | Covergroups: window x direction x response and misalignment; op x kernel x padding and ReLU of every descriptor at START (read from the register model's mirror); run outcome and program length; DMA direction x buffer and outcome; burst length class and bursts ending on a 4 KB boundary |
| Sequences, tests | `npu_seq_lib.svh`, `npu_tests.svh` | Below |

**Register checking.** The map runs with an explicit `uvm_reg_predictor` fed by the monitor and with
`check_on_read`, so every observed read of a non-volatile field, from any sequence, is compared with the mirror.
Status, result, logit and performance fields are volatile and excluded; START bits are write-1-to-pulse and are
modelled as WO, which the compare skips. Descriptors are written by setting fields and calling `update()`, which
writes only the words whose desired value differs from the mirror.

**Tests** (`+UVM_TESTNAME`):

- `npu_reg_reset_test`, `npu_reg_bit_bash_test`, `npu_mem_walk_test`: the UVM built-in reset-value, bit-bash and
  walking-pattern sequences on the register model and both buffers.
- `npu_layer_test`: every case of the layer vectors from a random descriptor slot behind NOP descriptors (so
  programs of 1 to 16 entries), inputs written with byte strobes at their unaligned bases, outputs read back;
  ARGMAX cases check RESULT and the logits.
- `npu_desc_err_test`: every error vector of `gen_desc_vectors.py` must stop with its code at layer 0, NOP vectors
  must finish, LAYER_CNT 0 and 17 give code 4, unmapped and misaligned accesses give SLVERR.
- `npu_dma_test`: random loads into both buffers read back over AXI4-Lite, stores of the same bytes checked on
  the AXI4 write channel, sources just below 4 KB boundaries and stores ending on one, parameter errors, SLVERR on
  loads and stores, and host accesses to both buffers rejected during a transfer.
- `npu_lenet_test`: weights and images by DMA, descriptors through the register model, completion by interrupt;
  RESULT must equal the integer model's prediction for every image, and for images with TRACE lines every layer
  output (stored to external memory by the DMA) and the logits are compared too.
- `npu_full_test`: reset values and the four test sequences in one run; it fails unless every covergroup is at
  100% (functional-coverage closure).

**Running it on Verilator.** `make uvm` compiles the stock Accellera UVM 2020.3.1 with the design, the bound
checkers and `tb/uvm`, and runs every test (about 5 minutes). Three things were needed:

- The UVM DPI library's HDL backdoor (`uvm_hdl.c`) only has VCS, Questa and Xcelium backends. The environment
  does not use backdoor access, so it is compiled out (`+define+UVM_HDL_NO_DPI`) and
  `tb/uvm/uvm_dpi_verilator.cc` builds the rest (command line, regular expressions).
- Verilator solves `randomize()` with an external SMT solver, about 20 ms a call. The AXI4-Lite items of
  register and memory accesses have fixed address and data, so their handshake timing is drawn with `$urandom`
  when the item is created; a solve per transaction would have cost more than the simulation.
- UVM 1800.2-2020 warns each time the mirror of a volatile field is read, which `check_on_read` does on every
  STATUS and DMA_STATUS read (128 000 warnings in one test). Those fields are excluded from the compare, so the
  base test switches that one message off.

Verilator also rejected a declaration with an initializer before `super.new` (IEEE 1800-2023 8.15), which slang
had accepted.

**What the covergroups found.** The first full run reached 81.9% on `cg_layer`: the layer vectors only ever used
kernel sizes 1, 3, 5, 7 and padding up to 3, although the descriptor allows K 1..7 and PAD 0..7.
`gen_layer_vectors.py` now emits every kernel size with padding 0..3 and one above 3 (35 cases); the RTL matched
the model on all of them in every testbench that reads the vectors, and every covergroup is now at 100%.

**Results** (Verilator 5.054, seed 1):

| Test | Checked |
| --- | --- |
| `npu_reg_reset_test`, `npu_reg_bit_bash_test` | Reset value of every register; every RW bit set and cleared on its own (10 812 writes and reads) |
| `npu_mem_walk_test` | Every word of both buffers (81 918 writes, 40 960 reads) |
| `npu_layer_test` | 103 layer cases |
| `npu_desc_err_test` | 732 error vectors, 302 NOP vectors, LAYER_CNT errors, SLVERR accesses |
| `npu_dma_test` | 33 920 bytes loaded and read back, the same stored and checked on the AXI4 write channel |
| `npu_lenet_test` | 100 MNIST images: 100 agree with the integer model, 14 layer traces, 16 188 bytes stored by DMA |
| `npu_full_test` | All of the above in one run, 52 384 buffer bytes, 41 620 external bytes, coverage 100% on all five covergroups |

`make uvm-elab` additionally compiles and elaborates the environment with slang (`pyslang`), warnings fatal; it
was also elaborated against IEEE 1800.2-2017. UVM 1.2 is the version the VCS target defaults to and is not
checked here.

## 3. Tools and how to run

| Tool | Use | Where |
| --- | --- | --- |
| Verilator 5 (`--timing`) | Lint, unit and integration simulation | Local, GitHub Actions |
| VCS | Additional run of the same filelists, recorded in `docs/STATUS.md` | Separate machine available to the author |
| Python 3 + numpy | Golden model, vector generation | Local, GitHub Actions |
| cocotb 1.9, pyuvm, cocotb-coverage | Class-based environment for `npu_top` with functional coverage (section 2.4) | Local, GitHub Actions |
| Verilator 5.054 (built from source), Accellera UVM 2020.3.1 | SystemVerilog UVM tests (section 2.5) | Local, GitHub Actions (`uvm` job) |
| slang (pyslang 12.2) | Compile and elaboration check of the SystemVerilog UVM environment | Local, GitHub Actions |
| VCS with UVM 1.2 or IEEE 1800.2 | Optional second simulator for the UVM tests (`make vcs-uvm`) | Not required |
| PyTorch | Training only, not in CI | Local, optional |

Constraints:

- The unit and integration testbenches use the SystemVerilog subset Verilator supports: procedural testbenches,
  queues, `$readmemh`, `$fopen` / `$fscanf`; no classes and no UVM. The class-based environments are the pyuvm
  one of section 2.4 and the SystemVerilog UVM one of section 2.5; both run in CI.
- Shared reference functions live in `tb/common/npu_tb_pkg.sv` and correspond one to one with `model/npu_ref.py`.
- Stimulus is driven on the falling clock edge with blocking assignments, and checks happen on the falling edge too.
  The DUT then samples identical values under Verilator and VCS, avoiding the semantic difference of non-blocking
  assignments inside initial blocks between simulators.
- Every testbench ends with a `PASS:` or `FAIL:` line and exits via `$finish` / `$fatal`; the Makefile judges by the `PASS` line in the log.
- Each unit testbench has its own filelist `sim/filelists/unit_<module>.f`, shared by Verilator and VCS;
  `make unit-<module>` runs Verilator, `make vcs-unit-<module>` runs VCS.
- `make lint`, `make model-test`, `make unit`, `make integ`, `make cocotb`, `make uvm-elab` and `make cover` make
  up `make ci`, which GitHub Actions runs in full. `make cocotb` needs the Python packages of
  `tb/cocotb/requirements.txt`, `make uvm-elab` those of `tb/uvm/requirements.txt` (it fetches the UVM library).
  `make uvm` needs Verilator 5.052 or later and is a separate CI job (`uvm`), which builds Verilator 5.054 once
  and keeps it in the Actions cache; `make ci` stays runnable with the packaged Verilator.
- RTL lint is `-Wall` with warnings fatal; testbench builds tolerate warnings, but known checker-style warnings are
  annotated with a local `lint_off` and a reason.
- Coverage: functional scenarios are cover properties in `tb/sva` with a closure check (section 2.3); code
  coverage is not chased.

## 4. Definition of done per milestone

| Milestone | Done when |
| --- | --- |
| M1 | `requant_unit` and `pe` unit testbenches pass; the requant function of `npu_ref.py` agrees with the SV reference function on 100k random samples |
| M2 | `systolic_array` is bit-exact on 200 random GEMMs, including K < 8 and K > 256 |
| M3 | `axil_slave`, `npu_regs` and `npu_sequencer` unit testbenches pass; every error code is covered; descriptor checks agree with the Python model |
| M4 | Single-layer CONV2D / FC / MAXPOOL / ARGMAX cases are bit-exact at the engine level and through AXI4-Lite at the top level |
| M5 | LeNet-5 is bit-exact end to end on every tested image (MNIST and CIFAR-10, 100 images each in CI); CI green; README has the performance tables |
| M6 | Optional items each define their own: DMA integration testbench, chip_top CDC testbench, FPGA synthesis report |
