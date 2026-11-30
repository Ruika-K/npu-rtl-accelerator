`default_nettype none

// Requantization unit: one int32 accumulator value -> one int8 activation.
//
// Implements docs/architecture.md section 3.3 as a fixed 7-stage pipeline:
//   S0  acc, bias registered                                   (the bias is selected
//       through a wide mux in conv_engine; the add gets a cycle of its own)
//   S1  sum     = acc + bias                                   (33-bit signed)
//   S2a lo      = sum * mult[15:0], hi = sum * mult[31:16]     (two halves)
//   S2b prod    = hi * 2^16 + lo  ( = sum * mult)              (65-bit signed)
//   S3a t       = prod >>> 8c, where shift-1 = 8c + f          (kept: 21 low bits, range flag)
//   S3b k       = sat(t >>> f) = sat(prod >>> (shift-1))       (14-bit signed)
//   S4  rounded = (k + 1) >>> 1, i.e. (prod + 2^(shift-1)) >>> shift (round half up)
//       q       = clamp(rounded + z_out, act_min, act_max)     (int8)
//
// S3a / S3b / S4 avoid the 65-bit rounding add and keep the tail narrow:
//   - for shift >= 1, (prod + 2^(shift-1)) >>> shift == ((prod >>> (shift-1)) + 1) >>> 1
//     (floor division: write prod >>> (shift-1) as k, then both sides are floor((k+1)/2));
//   - prod >>> (shift-1) is saturated to SAT_W bits first. Any value outside that
//     range is at least 4096 away from zero after rounding, so with an int8 zero
//     point it compares the same way against every int8 act_min / act_max, and the
//     clamp result is unchanged. The zero-point add and the compares are SAT_W+1 bits.
//
// Contract:
//   - mult is a positive int32 in [2^30, 2^31); shift is in 1..62.
//     shift == 0 is outside the documented range but kept well defined:
//     no rounding term and no shift.
//   - act_min <= act_max. If violated the result is act_max when the value is
//     above act_max, else act_min when below act_min, else the value.
//   - valid_o is valid_i delayed by exactly RQ_PIPE_LAT cycles; q_o is only
//     meaningful when valid_o is high.
module requant_unit
  import npu_pkg::*;
(
  input  logic                        clk_i,
  input  logic                        rst_ni,

  input  logic                        valid_i,
  input  logic signed [ACC_W-1:0]     acc_i,
  input  logic signed [ACC_W-1:0]     bias_i,
  input  logic signed [ACC_W-1:0]     mult_i,
  input  logic [RQ_SHIFT_W-1:0]       shift_i,
  input  logic signed [ACT_W-1:0]     z_out_i,
  input  logic signed [ACT_W-1:0]     act_min_i,
  input  logic signed [ACT_W-1:0]     act_max_i,

  output logic                        valid_o,
  output logic signed [ACT_W-1:0]     q_o
);

  localparam int unsigned SUM_W  = ACC_W + 1;          // 33
  localparam int unsigned MUL_W  = SUM_W + ACC_W;      // 65
  localparam int unsigned SAT_W  = 14;                 // saturated width of the shifted product

  // ---------------------------------------------------------------------------
  // Stage 0: input registers
  // ---------------------------------------------------------------------------
  logic                    s0_valid_q;
  logic signed [ACC_W-1:0] s0_acc_q, s0_bias_q, s0_mult_q;
  logic [RQ_SHIFT_W-1:0]   s0_shift_q;
  logic signed [ACT_W-1:0] s0_z_q, s0_min_q, s0_max_q;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      s0_valid_q <= 1'b0;
      s0_acc_q   <= '0;
      s0_bias_q  <= '0;
      s0_mult_q  <= '0;
      s0_shift_q <= '0;
      s0_z_q     <= '0;
      s0_min_q   <= '0;
      s0_max_q   <= '0;
    end else begin
      s0_valid_q <= valid_i;
      if (valid_i) begin
        s0_acc_q   <= acc_i;
        s0_bias_q  <= bias_i;
        s0_mult_q  <= mult_i;
        s0_shift_q <= shift_i;
        s0_z_q     <= z_out_i;
        s0_min_q   <= act_min_i;
        s0_max_q   <= act_max_i;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 1: bias add
  // ---------------------------------------------------------------------------
  logic signed [SUM_W-1:0] sum_c;
  assign sum_c = $signed({s0_acc_q[ACC_W-1], s0_acc_q}) + $signed({s0_bias_q[ACC_W-1], s0_bias_q});

  logic                     s1_valid_q;
  logic signed [SUM_W-1:0]  s1_sum_q;
  logic signed [ACC_W-1:0]  s1_mult_q;
  logic [RQ_SHIFT_W-1:0]    s1_shift_q;
  logic signed [ACT_W-1:0]  s1_z_q, s1_min_q, s1_max_q;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      s1_valid_q <= 1'b0;
      s1_sum_q   <= '0;
      s1_mult_q  <= '0;
      s1_shift_q <= '0;
      s1_z_q     <= '0;
      s1_min_q   <= '0;
      s1_max_q   <= '0;
    end else begin
      s1_valid_q <= s0_valid_q;
      if (s0_valid_q) begin
        s1_sum_q   <= sum_c;
        s1_mult_q  <= s0_mult_q;
        s1_shift_q <= s0_shift_q;
        s1_z_q     <= s0_z_q;
        s1_min_q   <= s0_min_q;
        s1_max_q   <= s0_max_q;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 2a: the product in two halves. mult = mult[31:16] * 2^16 + mult[15:0]
  // with the high half signed and the low half unsigned, so each half is a
  // 33 x 16-bit product and stage 2b only adds them.
  // ---------------------------------------------------------------------------
  localparam int unsigned PLO_W = SUM_W + 17;    // sum * mult[15:0]
  localparam int unsigned PHI_W = SUM_W + 16;    // sum * mult[31:16]
  logic signed [PLO_W-1:0] plo_c;
  logic signed [PHI_W-1:0] phi_c;
  assign plo_c = $signed({{17{s1_sum_q[SUM_W-1]}}, s1_sum_q})
               * $signed({{(PLO_W-16){1'b0}}, s1_mult_q[15:0]});
  assign phi_c = $signed({{16{s1_sum_q[SUM_W-1]}}, s1_sum_q})
               * $signed({{SUM_W{s1_mult_q[ACC_W-1]}}, s1_mult_q[ACC_W-1:16]});

  logic                      s2a_valid_q;
  logic signed [PLO_W-1:0]   s2a_lo_q;
  logic signed [PHI_W-1:0]   s2a_hi_q;
  logic [RQ_SHIFT_W-1:0]     s2a_shift_q;
  logic signed [ACT_W-1:0]   s2a_z_q, s2a_min_q, s2a_max_q;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      s2a_valid_q <= 1'b0;
      s2a_lo_q    <= '0;
      s2a_hi_q    <= '0;
      s2a_shift_q <= '0;
      s2a_z_q     <= '0;
      s2a_min_q   <= '0;
      s2a_max_q   <= '0;
    end else begin
      s2a_valid_q <= s1_valid_q;
      if (s1_valid_q) begin
        s2a_lo_q    <= plo_c;
        s2a_hi_q    <= phi_c;
        s2a_shift_q <= s1_shift_q;
        s2a_z_q     <= s1_z_q;
        s2a_min_q   <= s1_min_q;
        s2a_max_q   <= s1_max_q;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 2b: prod = hi * 2^16 + lo; the shift amount becomes shift - 1 (0 when
  // shift is 0) and a no-shift flag, next to the add rather than after it
  // ---------------------------------------------------------------------------
  logic signed [MUL_W-1:0] prod_c;
  assign prod_c = $signed({s2a_hi_q, 16'h0000})
                + $signed({{(MUL_W-PLO_W){s2a_lo_q[PLO_W-1]}}, s2a_lo_q});

  logic                      s2_valid_q;
  logic signed [MUL_W-1:0]  s2_prod_q;
  logic [RQ_SHIFT_W-1:0]     s2_shm1_q;      // shift - 1, or 0 when shift is 0
  logic                      s2_noshift_q;   // shift was 0: no rounding step
  logic signed [ACT_W-1:0]   s2_z_q, s2_min_q, s2_max_q;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      s2_valid_q   <= 1'b0;
      s2_prod_q    <= '0;
      s2_shm1_q    <= '0;
      s2_noshift_q <= 1'b0;
      s2_z_q       <= '0;
      s2_min_q     <= '0;
      s2_max_q     <= '0;
    end else begin
      s2_valid_q <= s2a_valid_q;
      if (s2a_valid_q) begin
        s2_prod_q    <= prod_c;
        s2_shm1_q    <= (s2a_shift_q == '0) ? '0 : s2a_shift_q - RQ_SHIFT_W'(1);
        s2_noshift_q <= (s2a_shift_q == '0);
        s2_z_q       <= s2a_z_q;
        s2_min_q     <= s2a_min_q;
        s2_max_q     <= s2a_max_q;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Stages 3a / 3b: prod >>> (shift - 1), saturated to SAT_W bits, in two steps.
  // Write shift - 1 = 8c + f with f in 0..7. Stage 3a shifts by 8c (t = prod >>> 8c)
  // and keeps only what stage 3b needs: the low LO_W = SAT_W + 7 bits of t, a flag
  // that t[MUL_W-1:LO_W-1] are all equal, and the sign. Stage 3b shifts the low
  // part by f. This is exact: t >>> f fits SAT_W bits iff t[MUL_W-1:SAT_W-1+f] are
  // all equal, i.e. iff the flag is set and t[LO_W-1:SAT_W-1+f] equal t[LO_W-1]
  // (SAT_W-1+f <= LO_W-1); in that case the value is lo >>> f with lo the low
  // LO_W bits of t as a signed number, and out of range the result saturates by
  // the sign of prod.
  // ---------------------------------------------------------------------------
  localparam int unsigned FINE_W = 3;
  localparam int unsigned LO_W   = SAT_W + (1 << FINE_W) - 1;   // 21

  logic signed [MUL_W-1:0]  coarse_c;    // prod >>> 8c
  assign coarse_c = s2_prod_q >>> {s2_shm1_q[RQ_SHIFT_W-1:FINE_W], {FINE_W{1'b0}}};

  logic                      s3a_valid_q;
  logic signed [LO_W-1:0]    s3a_lo_q;
  logic                      s3a_hieq_q;     // coarse_c[MUL_W-1:LO_W-1] all equal
  logic                      s3a_sign_q;     // sign of prod
  logic [FINE_W-1:0]         s3a_fine_q;     // f
  logic                      s3a_noshift_q;
  logic signed [ACT_W-1:0]   s3a_z_q, s3a_min_q, s3a_max_q;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      s3a_valid_q   <= 1'b0;
      s3a_lo_q      <= '0;
      s3a_hieq_q    <= 1'b0;
      s3a_sign_q    <= 1'b0;
      s3a_fine_q    <= '0;
      s3a_noshift_q <= 1'b0;
      s3a_z_q       <= '0;
      s3a_min_q     <= '0;
      s3a_max_q     <= '0;
    end else begin
      s3a_valid_q <= s2_valid_q;
      if (s2_valid_q) begin
        s3a_lo_q      <= coarse_c[LO_W-1:0];
        s3a_hieq_q    <= (coarse_c[MUL_W-1:LO_W-1] == '0) || (coarse_c[MUL_W-1:LO_W-1] == '1);
        s3a_sign_q    <= s2_prod_q[MUL_W-1];
        s3a_fine_q    <= s2_shm1_q[FINE_W-1:0];
        s3a_noshift_q <= s2_noshift_q;
        s3a_z_q       <= s2_z_q;
        s3a_min_q     <= s2_min_q;
        s3a_max_q     <= s2_max_q;
      end
    end
  end

  logic signed [LO_W-1:0]   shr_c;        // lo >>> f
  logic                     in_range_c;   // prod >>> (shift - 1) fits in SAT_W bits
  logic signed [SAT_W-1:0]  sat_c;

  always_comb begin
    shr_c      = s3a_lo_q >>> s3a_fine_q;
    in_range_c = s3a_hieq_q
              && ((shr_c[LO_W-1:SAT_W-1] == '0) || (shr_c[LO_W-1:SAT_W-1] == '1));
    if (in_range_c) begin
      sat_c = shr_c[SAT_W-1:0];
    end else begin
      sat_c = s3a_sign_q ? {1'b1, {(SAT_W-1){1'b0}}} : {1'b0, {(SAT_W-1){1'b1}}};
    end
  end

  logic                     s3_valid_q;
  logic signed [SAT_W-1:0]  s3_sat_q;
  logic                     s3_noshift_q;
  logic signed [ACT_W-1:0]  s3_z_q, s3_min_q, s3_max_q;

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      s3_valid_q   <= 1'b0;
      s3_sat_q     <= '0;
      s3_noshift_q <= 1'b0;
      s3_z_q       <= '0;
      s3_min_q     <= '0;
      s3_max_q     <= '0;
    end else begin
      s3_valid_q <= s3a_valid_q;
      if (s3a_valid_q) begin
        s3_sat_q     <= sat_c;
        s3_noshift_q <= s3a_noshift_q;
        s3_z_q       <= s3a_z_q;
        s3_min_q     <= s3a_min_q;
        s3_max_q     <= s3a_max_q;
      end
    end
  end

  // ---------------------------------------------------------------------------
  // Stage 4: round, zero point, clamp
  // ---------------------------------------------------------------------------
  /* verilator lint_off UNUSEDSIGNAL */
  logic signed [SAT_W:0]    inc_c;        // bit 0 is dropped by the >>> 1
  /* verilator lint_on UNUSEDSIGNAL */
  logic signed [SAT_W-1:0]  rounded_c;
  logic signed [SAT_W:0]    with_zp_c;
  logic signed [SAT_W:0]    min_x_c, max_x_c;
  logic signed [ACT_W-1:0]  q_c;

  always_comb begin
    inc_c = $signed({s3_sat_q[SAT_W-1], s3_sat_q}) + $signed((SAT_W+1)'(1));
    if (s3_noshift_q) begin
      rounded_c = s3_sat_q;                    // shift 0: no rounding term, no shift
    end else begin
      rounded_c = inc_c[SAT_W:1];              // (k + 1) >>> 1
    end
    with_zp_c = $signed({rounded_c[SAT_W-1], rounded_c})
              + $signed({{(SAT_W+1-ACT_W){s3_z_q[ACT_W-1]}}, s3_z_q});
    min_x_c   = $signed({{(SAT_W+1-ACT_W){s3_min_q[ACT_W-1]}}, s3_min_q});
    max_x_c   = $signed({{(SAT_W+1-ACT_W){s3_max_q[ACT_W-1]}}, s3_max_q});

    if (with_zp_c > max_x_c) begin
      q_c = s3_max_q;
    end else if (with_zp_c < min_x_c) begin
      q_c = s3_min_q;
    end else begin
      q_c = with_zp_c[ACT_W-1:0];
    end
  end

  always_ff @(posedge clk_i or negedge rst_ni) begin
    if (!rst_ni) begin
      valid_o <= 1'b0;
      q_o     <= '0;
    end else begin
      valid_o <= s3_valid_q;
      if (s3_valid_q) begin
        q_o <= q_c;
      end
    end
  end

endmodule

`default_nettype wire
