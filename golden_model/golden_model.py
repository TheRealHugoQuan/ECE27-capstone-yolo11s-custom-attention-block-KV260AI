"""
C2PSA Attention Block — Fixed-Point Golden Model
=================================================

PURPOSE:
    This is the ground-truth reference implementation of the C2PSA (Cross-Stage
    Partial with Spatial Attention) block used in YOLO11. Both the HLS C++ and
    Verilog RTL implementations must match this model's outputs to within
    fixed-point rounding tolerance.

    This file uses ONLY integer arithmetic — no floating point anywhere in the
    datapath. Every multiply, add, and nonlinear function operates on integers
    exactly as the hardware will.

FIXED-POINT FORMAT:
    We use Q4.4 for weights and activations (8-bit signed: 4 integer bits, 
    4 fractional bits). This means:
        - Range: [-8.0, +7.9375] in steps of 0.0625
        - To convert float → fixed: int(round(x * 16))
        - To convert fixed → float: x / 16.0
    
    Accumulator uses Q16.16 (32-bit) to prevent overflow during MAC operations.
    Final results are requantized back to Q4.4.

    You can adjust FRAC_BITS and TOTAL_BITS to experiment with precision.

ARCHITECTURE:
    Single-head self-attention for YOLO11's C2PSA block:
    
    1. Linear projections:  Q = X @ Wq,  K = X @ Wk,  V = X @ Wv
    2. Attention scores:    scores = Q @ K^T
    3. Scale:               scores = scores / sqrt(d_head)
    4. Softmax:             weights = softmax(scores)  [LUT-based]
    5. Context:             output = weights @ V
    6. Output projection:   output = output @ Wo
    7. Residual:            output = output + X

USAGE:
    python c2psa_golden_model.py                    # run with default dimensions
    python c2psa_golden_model.py --seq_len 400      # custom sequence length
    python c2psa_golden_model.py --export           # export test vectors for HLS/Verilog

    The --export flag writes binary files that can be loaded directly into
    HLS C-sim testbenches and Verilog $readmemh testbenches.

AUTHOR: [Your Name] — University of Waterloo ECE Capstone
DATE:   2025
"""

import argparse
import math
import os
import struct
import sys
from typing import List, Tuple


# =============================================================================
# FIXED-POINT CONFIGURATION
# =============================================================================
# Change these to experiment with precision vs resource tradeoff.
# Q4.4 is the primary target for INT8 deployment.

ACTIVATION_TOTAL_BITS = 8       # This matches INT8 quantization from Vitis AI. The DPU already processes everything in INT8, so your attention block needs to consume and produce INT8 to connect cleanly.
ACTIVATION_FRAC_BITS = 4        # fractional bits for activations and weights
#When you multiply two 8-bit numbers and add them up many times, the result grows. If d_head is 32, you are summing 32 products. Each product is 16 bits (8×8), and summing 32 of them could add 5 more bits (log2(32)=5). So you need at least 21 bits. Using 32 bits gives comfortable headroom and maps directly to a 32-bit DSP accumulator register on the KV260.
ACCUMULATOR_TOTAL_BITS = 32     # total bits for MAC accumulator 
ACCUMULATOR_FRAC_BITS = 16      # fractional bits for accumulator

# Derived constants
ACT_SCALE = (1 << ACTIVATION_FRAC_BITS)                    # the real value multiplied by 16 and gets the integer for Q4.4
ACT_MIN = -(1 << (ACTIVATION_TOTAL_BITS - 1))              # -128 for 8-bit
ACT_MAX = (1 << (ACTIVATION_TOTAL_BITS - 1)) - 1           # +127 for 8-bit
ACC_SCALE = (1 << ACCUMULATOR_FRAC_BITS)

# Softmax LUT configuration
SOFTMAX_LUT_SIZE = 256          # one entry per possible INT8 input value
SOFTMAX_LUT_FRAC_BITS = 12     # precision of exp() LUT entries (Q4.12)
SOFTMAX_LUT_SCALE = (1 << SOFTMAX_LUT_FRAC_BITS)


# =============================================================================
# FIXED-POINT ARITHMETIC PRIMITIVES
# =============================================================================
# These functions are the building blocks. Each one corresponds to a hardware
# operation. No floating point is used anywhere below this line.

def float_to_fixed(value: float, frac_bits: int = ACTIVATION_FRAC_BITS, 
                   total_bits: int = ACTIVATION_TOTAL_BITS) -> int:
    """Convert a floating-point number to fixed-point integer representation.
    
    This is used ONLY for initialization (converting pretrained weights).
    The actual datapath never calls this function.
    
    Example: float_to_fixed(1.5, frac_bits=4) = 24  (1.5 * 16 = 24)
    Example: float_to_fixed(-0.5, frac_bits=4) = -8 (-0.5 * 16 = -8)
    """
    scale = (1 << frac_bits)
    min_val = -(1 << (total_bits - 1))
    max_val = (1 << (total_bits - 1)) - 1
    #This runs once when loading weights. Multiply by 16 to shift the decimal point, round to the nearest integer, then clamp to the valid range. 
    # This is what the Vitis AI quantizer does to your trained model weights.
    result = int(round(value * scale))
    # Saturate to representable range (clamp, not wrap)
    return max(min_val, min(max_val, result))


def fixed_to_float(value: int, frac_bits: int = ACTIVATION_FRAC_BITS) -> float:
    """Convert a fixed-point integer back to float for display/verification.
    
    This is used ONLY for debugging and result comparison.
    The actual datapath never calls this function.
    """
    return value / (1 << frac_bits)


def fixed_multiply(a: int, b: int, 
                   a_frac: int = ACTIVATION_FRAC_BITS,
                   b_frac: int = ACTIVATION_FRAC_BITS,
                   out_frac: int = ACCUMULATOR_FRAC_BITS) -> int:
    """Multiply two fixed-point numbers, returning result in accumulator precision.
    
    When you multiply Q4.4 * Q4.4, the raw product is Q8.8.
    We shift to align with the accumulator format (Q16.16).
    
    Hardware equivalent: single DSP multiply + barrel shift.
    
    a: first operand (activation or weight)
    b: second operand (activation or weight)  
    a_frac: fractional bits of a
    b_frac: fractional bits of b
    out_frac: desired fractional bits of output
    """
    product = a * b  # raw product has (a_frac + b_frac) fractional bits
    input_frac = a_frac + b_frac
    
    if out_frac > input_frac:
        # Need more fractional bits: shift left
        return product << (out_frac - input_frac)
    else:
        # Need fewer fractional bits: shift right with rounding
        shift = input_frac - out_frac
        # Round-to-nearest (add 0.5 in the bits being discarded)
        return (product + (1 << (shift - 1))) >> shift
    
    #The raw integer result is 256 but the real answer is 1.0. If Q4.4 means divide by 16, then 256 ÷ 16 = 16, not 1.0. Something is wrong.
    #The issue is that when you multiply two Q4.4 numbers, the result has 8 fractional bits (4+4), not 4. 
    # So you actually need to divide 256 by 256 (2⁸) to get 1.0. That is correct.


def fixed_mac(accumulator: int, a: int, b: int,
              a_frac: int = ACTIVATION_FRAC_BITS,
              b_frac: int = ACTIVATION_FRAC_BITS,
              acc_frac: int = ACCUMULATOR_FRAC_BITS) -> int:
    """Multiply-accumulate: accumulator += a * b
    
    This is the most common operation in neural network hardware.
    Hardware equivalent: one DSP slice performing fused multiply-add.
    
    accumulator: running sum in accumulator precision
    a: activation value
    b: weight value
    """
    product = fixed_multiply(a, b, a_frac, b_frac, acc_frac)
    return accumulator + product


#requantize back to 8 bits after  accumulation 
def requantize(value: int, 
               in_frac: int = ACCUMULATOR_FRAC_BITS,
               out_frac: int = ACTIVATION_FRAC_BITS,
               out_bits: int = ACTIVATION_TOTAL_BITS) -> int:
    """Reduce precision from accumulator back to activation format.
    
    After a dot product, the result is in Q16.16 accumulator format.
    This function converts it back to Q4.4 with rounding and saturation.
    
    Hardware equivalent: barrel shift + saturating clamp.
    """
    shift = in_frac - out_frac
    # Round to nearest
    if shift > 0:
        rounded = (value + (1 << (shift - 1))) >> shift
    else:
        rounded = value << (-shift)
    
    # Saturate to output range
    out_min = -(1 << (out_bits - 1))
    out_max = (1 << (out_bits - 1)) - 1
    return max(out_min, min(out_max, rounded))


# =============================================================================
# MATRIX OPERATIONS (all fixed-point, no floats)
# =============================================================================

def matmul_fixed(A: List[List[int]], B: List[List[int]],
                 a_frac: int = ACTIVATION_FRAC_BITS,
                 b_frac: int = ACTIVATION_FRAC_BITS) -> List[List[int]]:
    """Fixed-point matrix multiplication: C = A @ B
    
    Returns result in ACCUMULATOR precision (Q16.16).
    Caller must requantize if needed.
    
    A: [M x K] matrix of fixed-point values
    B: [K x N] matrix of fixed-point values
    Returns: [M x N] matrix in accumulator precision
    
    Hardware equivalent: systolic array or MAC array with K cycles per output.
    """
    M = len(A)
    K = len(A[0])
    N = len(B[0])
    
    assert len(B) == K, f"Dimension mismatch: A is {M}x{K}, B is {len(B)}x{N}"
    
    C = [[0] * N for _ in range(M)]
    
    for i in range(M):
        for j in range(N):
            acc = 0
            for k in range(K):
                acc = fixed_mac(acc, A[i][k], B[k][j], a_frac, b_frac)
            C[i][j] = acc
    
    return C


def matmul_fixed_requantized(A: List[List[int]], B: List[List[int]],
                              a_frac: int = ACTIVATION_FRAC_BITS,
                              b_frac: int = ACTIVATION_FRAC_BITS) -> List[List[int]]:
    """Fixed-point matrix multiplication with requantization back to activation format.
    
    C = requantize(A @ B)
    
    This is what the hardware actually produces at each layer output.
    """
    raw = matmul_fixed(A, B, a_frac, b_frac)
    M = len(raw)
    N = len(raw[0])
    
    result = [[0] * N for _ in range(M)]
    for i in range(M):
        for j in range(N):
            result[i][j] = requantize(raw[i][j])
    
    return result


def transpose(matrix: List[List[int]]) -> List[List[int]]:
    """Matrix transpose. No arithmetic, just index rearrangement.
    
    Hardware equivalent: address remapping in BRAM, or transposition buffer.
    """
    M = len(matrix)
    N = len(matrix[0])
    return [[matrix[i][j] for i in range(M)] for j in range(N)]


def matrix_add(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
    """Element-wise addition with saturation.
    
    Used for residual connection: output = attention_output + input.
    Hardware equivalent: parallel adders with saturation logic.
    """
    M = len(A)
    N = len(A[0])
    
    result = [[0] * N for _ in range(M)]
    for i in range(M):
        for j in range(N):
            raw = A[i][j] + B[i][j]
            result[i][j] = max(ACT_MIN, min(ACT_MAX, raw))
    
    return result


# =============================================================================
# SOFTMAX — LUT-BASED IMPLEMENTATION
# =============================================================================
# This is the most hardware-critical function. In RTL, this becomes a BRAM
# lookup table with 256 entries. The Verilog module exp_lut.v implements this.

def build_exp_lut() -> List[int]:
    """Pre-compute the exponential lookup table.
    
    For every possible INT8 input value (-128 to +127), compute e^x
    in fixed-point. Since inputs are Q4.4, the actual float range is
    [-8.0, +7.9375].
    
    We store exp(x) in Q4.12 format (12 fractional bits) for precision
    in the softmax normalization step.
    
    Hardware equivalent: 256-entry BRAM, addressed by input value + 128.
    
    Returns: list of 256 integers, each representing exp(x) in Q4.12.
    """
    lut = []
    for raw_input in range(ACT_MIN, ACT_MAX + 1):
        # Convert fixed-point input to actual float value
        x_float = raw_input / ACT_SCALE
        
        # Compute exp(x) — this is the ONLY place float math is used,
        # and it happens offline during LUT generation, not at runtime.
        # The hardware has this table burned into BRAM.
        exp_val = math.exp(x_float)
        
        # Convert to fixed-point Q4.12, clamping to prevent overflow
        exp_fixed = int(round(exp_val * SOFTMAX_LUT_SCALE))
        exp_fixed = max(0, min((1 << 24) - 1, exp_fixed))  # 24-bit unsigned max
        
        lut.append(exp_fixed)
    
    return lut


def build_reciprocal_lut(max_sum: int = (1 << 20), num_entries: int = 1024) -> List[int]:
    """Pre-compute reciprocal lookup table for softmax normalization.
    
    Instead of dividing each exp(x) by the sum (division is expensive in HW),
    we look up 1/sum and multiply. This table stores 1/x in Q0.16 format.
    
    Hardware equivalent: 1024-entry BRAM, addressed by quantized sum value.
    
    In practice the sum is right-shifted to fit into the LUT address range.
    """
    lut = []
    recip_scale = (1 << 16)  # Q0.16 for reciprocal
    
    for i in range(num_entries):
        if i == 0:
            lut.append(recip_scale - 1)  # avoid division by zero
        else:
            # Map LUT index back to actual sum value
            sum_val = (i * max_sum) // num_entries
            if sum_val == 0:
                sum_val = 1
            recip = (recip_scale * SOFTMAX_LUT_SCALE) // sum_val
            recip = min(recip, (1 << 24) - 1)
            lut.append(recip)
    
    return lut


# Global LUTs — built once at startup (burned into BRAM in hardware)
EXP_LUT = build_exp_lut()
RECIP_LUT = build_reciprocal_lut()


def softmax_fixed(row: List[int]) -> List[int]:
    """Compute softmax of a single row using only integer operations + LUTs.
    
    Steps (each maps to a hardware pipeline stage):
    1. Find max value in the row           → reduction tree
    2. Subtract max from each element      → parallel subtractors
    3. Look up exp(x - max) from LUT       → BRAM read
    4. Sum all exp values                  → reduction tree
    5. Compute 1/sum via reciprocal LUT    → BRAM read
    6. Multiply each exp by 1/sum          → parallel multipliers
    7. Requantize to output precision       → shift + saturate
    
    row: list of fixed-point integers (Q4.4 format, i.e. activation precision)
    Returns: list of fixed-point integers representing softmax probabilities
             in Q0.8 format (0 to 255, where 255 ≈ 1.0)
    """
    seq_len = len(row)
    
    # ---- Stage 1: Find max (for numerical stability) ----
    # Hardware: binary reduction tree, log2(seq_len) comparator stages
    row_max = row[0]
    for val in row[1:]:
        if val > row_max:
            row_max = val
    
    # ---- Stage 2: Subtract max from each element ----
    # Hardware: parallel subtractors (one per element)
    shifted = []
    for val in row:
        diff = val - row_max  # now all values are <= 0
        # Clamp to LUT input range
        diff = max(ACT_MIN, min(ACT_MAX, diff))
        shifted.append(diff)
    
    # ---- Stage 3: Lookup exp(x - max) from LUT ----
    # Hardware: BRAM read, one cycle per element (or parallel with replicated BRAMs)
    # LUT is indexed by (value - ACT_MIN) to map [-128,127] → [0,255]
    exp_values = []
    for val in shifted:
        lut_index = val - ACT_MIN  # convert signed to unsigned index
        exp_val = EXP_LUT[lut_index]
        exp_values.append(exp_val)
    
    # ---- Stage 4: Sum all exp values ----
    # Hardware: adder tree, log2(seq_len) stages
    exp_sum = 0
    for val in exp_values:
        exp_sum += val
    
    # ---- Stage 5: Compute normalization factor (1/sum) ----
    # Hardware: reciprocal LUT read
    if exp_sum == 0:
        exp_sum = 1  # prevent division by zero
    
    # Scale sum to fit into reciprocal LUT address range
    recip_lut_size = len(RECIP_LUT)
    max_sum = (1 << 20)
    lut_addr = (exp_sum * recip_lut_size) // max_sum
    lut_addr = max(0, min(recip_lut_size - 1, lut_addr))
    recip_val = RECIP_LUT[lut_addr]
    
    # ---- Stage 6: Multiply each exp by reciprocal ----
    # Hardware: parallel multipliers
    # Result is the softmax probability in high precision
    softmax_out = []
    for val in exp_values:
        # exp_val is Q4.12, recip is Q0.16
        # product is Q4.28, we want Q0.8 (8-bit probability, 0-255)
        product = val * recip_val
        # Shift down from Q4.28 to Q0.8: shift right by 20
        prob = (product + (1 << 19)) >> 20
        prob = max(0, min(255, prob))
        softmax_out.append(prob)
    
    return softmax_out


# =============================================================================
# ATTENTION BLOCK — THE COMPLETE C2PSA CORE
# =============================================================================

class AttentionGoldenModel:
    """Complete single-head self-attention block in fixed-point arithmetic.
    
    This class represents the entire hardware module you are building.
    Every method corresponds to a hardware sub-module or pipeline stage.
    
    YOLO11 C2PSA dimensions (to be confirmed by running the hook script):
        - Typical seq_len: ~400 (20x20 feature map) or ~100 (10x10)
        - Typical d_model: 64 or 128
        - Typical d_head: 32 or 64
    
    Adjust these in the constructor to match your actual YOLO11 model.
    """
    
    def __init__(self, d_model: int = 64, d_head: int = 32, seq_len: int = 100):
        """Initialize attention block with dimensions and random weights.
        
        d_model: input/output embedding dimension
        d_head:  internal head dimension (determines Q/K/V width)
        seq_len: number of spatial positions (H*W of feature map)
        """
        self.d_model = d_model
        self.d_head = d_head
        self.seq_len = seq_len
        
        # Scale factor for attention scores: 1/sqrt(d_head)
        # Pre-computed as a fixed-point constant
        scale_float = 1.0 / math.sqrt(d_head)
        self.scale = float_to_fixed(scale_float)
        
        # Projection weight matrices [d_model x d_head]
        # In real deployment, these come from the trained model
        # For golden model testing, initialize with small random values
        self.Wq = self._init_weights(d_model, d_head)
        self.Wk = self._init_weights(d_model, d_head)
        self.Wv = self._init_weights(d_model, d_head)
        self.Wo = self._init_weights(d_head, d_model)
        
        print(f"Attention Golden Model initialized:")
        print(f"  d_model={d_model}, d_head={d_head}, seq_len={seq_len}")
        print(f"  scale factor = {scale_float:.6f} → fixed: {self.scale}")
        print(f"  Weight matrices: Wq/Wk/Wv [{d_model}x{d_head}], Wo [{d_head}x{d_model}]")
        print(f"  Activation format: Q{ACTIVATION_TOTAL_BITS-ACTIVATION_FRAC_BITS}.{ACTIVATION_FRAC_BITS}")
        print(f"  Accumulator format: Q{ACCUMULATOR_TOTAL_BITS-ACCUMULATOR_FRAC_BITS}.{ACCUMULATOR_FRAC_BITS}")
    
    def _init_weights(self, rows: int, cols: int) -> List[List[int]]:
        """Initialize weight matrix with small fixed-point values.
        
        Uses a deterministic pseudo-random pattern so tests are reproducible.
        In real deployment, these are loaded from the quantized model.
        """
        import random
        random.seed(42)  # deterministic for reproducibility
        
        weights = []
        for i in range(rows):
            row = []
            for j in range(cols):
                # Small random float in [-0.5, 0.5], typical for quantized weights
                val = (random.random() - 0.5)
                row.append(float_to_fixed(val))
            weights.append(row)
        
        return weights
    
    def load_weights_from_quantized(self, wq: List[List[int]], wk: List[List[int]], 
                                     wv: List[List[int]], wo: List[List[int]]):
        """Load actual quantized weights from the trained YOLO11 model.
        
        Call this after extracting weights from the quantized ONNX/xmodel.
        Weights should already be in Q4.4 fixed-point format.
        """
        self.Wq = wq
        self.Wk = wk
        self.Wv = wv
        self.Wo = wo
    
    def forward(self, X: List[List[int]], verbose: bool = False) -> List[List[int]]:
        """Run the complete attention block.
        
        X: input tensor [seq_len x d_model] in Q4.4 fixed-point
        Returns: output tensor [seq_len x d_model] in Q4.4 fixed-point
        
        This is the function that HLS and Verilog must match exactly.
        """
        assert len(X) == self.seq_len, f"Expected seq_len={self.seq_len}, got {len(X)}"
        assert len(X[0]) == self.d_model, f"Expected d_model={self.d_model}, got {len(X[0])}"
        
        # ---- Step 1: Linear projections ----
        # Q = X @ Wq   [seq_len x d_head]
        # K = X @ Wk   [seq_len x d_head]
        # V = X @ Wv   [seq_len x d_head]
        # Hardware: three parallel MAC arrays (or one shared, time-multiplexed)
        if verbose:
            print("\n[Step 1] Computing Q, K, V projections...")
        
        Q = matmul_fixed_requantized(X, self.Wq)
        K = matmul_fixed_requantized(X, self.Wk)
        V = matmul_fixed_requantized(X, self.Wv)
        
        if verbose:
            print(f"  Q[0][:5] = {Q[0][:5]} → {[fixed_to_float(v) for v in Q[0][:5]]}")
            print(f"  K[0][:5] = {K[0][:5]} → {[fixed_to_float(v) for v in K[0][:5]]}")
            print(f"  V[0][:5] = {V[0][:5]} → {[fixed_to_float(v) for v in V[0][:5]]}")
        
        # ---- Step 2: Attention scores ----
        # scores = Q @ K^T   [seq_len x seq_len]
        # Hardware: MAC array with K transposed in memory
        if verbose:
            print("\n[Step 2] Computing attention scores (Q @ K^T)...")
        
        K_T = transpose(K)
        scores_raw = matmul_fixed(Q, K_T)  # keep in accumulator precision
        
        # ---- Step 3: Scale scores by 1/sqrt(d_head) ----
        # Hardware: multiply by pre-computed constant + right-shift
        if verbose:
            print(f"\n[Step 3] Scaling scores by 1/sqrt({self.d_head}) = {fixed_to_float(self.scale):.4f}...")
        
        scores_scaled = [[0] * self.seq_len for _ in range(self.seq_len)]
        for i in range(self.seq_len):
            for j in range(self.seq_len):
                # scores_raw[i][j] is in accumulator precision (Q16.16)
                # self.scale is in Q4.4
                # Product is in Q20.20, requantize to Q4.4
                product = scores_raw[i][j] * self.scale
                total_frac = ACCUMULATOR_FRAC_BITS + ACTIVATION_FRAC_BITS
                shift = total_frac - ACTIVATION_FRAC_BITS
                scores_scaled[i][j] = (product + (1 << (shift - 1))) >> shift
                scores_scaled[i][j] = max(ACT_MIN, min(ACT_MAX, scores_scaled[i][j]))
        
        if verbose:
            print(f"  scores_scaled[0][:5] = {scores_scaled[0][:5]} → {[fixed_to_float(v) for v in scores_scaled[0][:5]]}")
        
        # ---- Step 4: Softmax ----
        # Apply softmax row-wise (each query attends to all keys)
        # Hardware: the softmax pipeline module (your Verilog showpiece)
        if verbose:
            print("\n[Step 4] Computing softmax (LUT-based)...")
        
        attention_weights = []
        for i in range(self.seq_len):
            row_softmax = softmax_fixed(scores_scaled[i])
            attention_weights.append(row_softmax)
        
        if verbose:
            row0 = attention_weights[0][:5]
            print(f"  softmax[0][:5] = {row0} (Q0.8, 255=1.0)")
            print(f"  sum of softmax[0] = {sum(attention_weights[0])} (should be ~255)")
        
        # ---- Step 5: Context vectors ----
        # output = attention_weights @ V   [seq_len x d_head]
        # Note: attention_weights are in Q0.8 format, V is in Q4.4
        # Hardware: MAC array with special precision handling
        if verbose:
            print("\n[Step 5] Computing context vectors (weights @ V)...")
        
        context = [[0] * self.d_head for _ in range(self.seq_len)]
        for i in range(self.seq_len):
            for j in range(self.d_head):
                acc = 0
                for k in range(self.seq_len):
                    # weights[i][k] is Q0.8 (0-255)
                    # V[k][j] is Q4.4
                    # product needs to account for weights being probabilities
                    product = attention_weights[i][k] * V[k][j]
                    acc += product
                # acc has 8+4=12 fractional bits (Q0.8 * Q4.4 = Q4.12)
                # Requantize to Q4.4: shift right by 8
                context[i][j] = (acc + (1 << 7)) >> 8
                context[i][j] = max(ACT_MIN, min(ACT_MAX, context[i][j]))
        
        if verbose:
            print(f"  context[0][:5] = {context[0][:5]} → {[fixed_to_float(v) for v in context[0][:5]]}")
        
        # ---- Step 6: Output projection ----
        # output = context @ Wo   [seq_len x d_model]
        # Hardware: final MAC array pass
        if verbose:
            print("\n[Step 6] Output projection (context @ Wo)...")
        
        projected = matmul_fixed_requantized(context, self.Wo)
        
        # ---- Step 7: Residual connection ----
        # output = projected + X
        # Hardware: element-wise adder with saturation
        if verbose:
            print("\n[Step 7] Residual connection (output + input)...")
        
        output = matrix_add(projected, X)
        
        if verbose:
            print(f"  output[0][:5] = {output[0][:5]} → {[fixed_to_float(v) for v in output[0][:5]]}")
        
        return output


# =============================================================================
# TEST VECTOR GENERATION — for HLS C-sim and Verilog $readmemh
# =============================================================================

def generate_test_input(seq_len: int, d_model: int, seed: int = 123) -> List[List[int]]:
    """Generate a deterministic test input tensor.
    
    Uses a simple linear congruential generator — no numpy dependency,
    fully reproducible across platforms.
    """
    import random
    random.seed(seed)
    
    X = []
    for i in range(seq_len):
        row = []
        for j in range(d_model):
            # Random activations in [-2.0, 2.0] range (typical for normalized features)
            val = (random.random() - 0.5) * 4.0
            row.append(float_to_fixed(val))
        X.append(row)
    
    return X


def export_test_vectors(model: AttentionGoldenModel, X: List[List[int]], 
                        output: List[List[int]], output_dir: str = "test_vectors"):
    """Export input, weights, and expected output for HLS and Verilog testbenches.
    
    Generates:
    - input.hex          : input tensor, one value per line, hex format
    - weights_q.hex      : Wq weight matrix, hex format
    - weights_k.hex      : Wk weight matrix, hex format
    - weights_v.hex      : Wv weight matrix, hex format
    - weights_o.hex      : Wo weight matrix, hex format
    - expected_output.hex: expected output tensor, hex format
    - exp_lut.hex        : exponential LUT for softmax, hex format
    - config.txt         : dimensions and format parameters
    
    Hex format is compatible with both:
    - Verilog: $readmemh("input.hex", memory);
    - HLS C++: fscanf(fp, "%x", &val);
    """
    os.makedirs(output_dir, exist_ok=True)
    
    def write_matrix_hex(matrix, filename, bits=8):
        """Write a matrix to hex file, one value per line."""
        filepath = os.path.join(output_dir, filename)
        hex_width = (bits + 3) // 4  # hex digits needed
        with open(filepath, 'w') as f:
            for row in matrix:
                for val in row:
                    # Convert signed to unsigned representation for hex
                    if val < 0:
                        val = val + (1 << bits)
                    f.write(f"{val:0{hex_width}X}\n")
        print(f"  Wrote {filepath} ({len(matrix)}x{len(matrix[0])} values)")
    
    def write_lut_hex(lut, filename, bits=24):
        """Write a LUT to hex file."""
        filepath = os.path.join(output_dir, filename)
        hex_width = (bits + 3) // 4
        with open(filepath, 'w') as f:
            for val in lut:
                f.write(f"{val:0{hex_width}X}\n")
        print(f"  Wrote {filepath} ({len(lut)} entries)")
    
    print(f"\nExporting test vectors to '{output_dir}/':")
    
    # Input and output
    write_matrix_hex(X, "input.hex", ACTIVATION_TOTAL_BITS)
    write_matrix_hex(output, "expected_output.hex", ACTIVATION_TOTAL_BITS)
    
    # Weight matrices
    write_matrix_hex(model.Wq, "weights_q.hex", ACTIVATION_TOTAL_BITS)
    write_matrix_hex(model.Wk, "weights_k.hex", ACTIVATION_TOTAL_BITS)
    write_matrix_hex(model.Wv, "weights_v.hex", ACTIVATION_TOTAL_BITS)
    write_matrix_hex(model.Wo, "weights_o.hex", ACTIVATION_TOTAL_BITS)
    
    # LUTs
    write_lut_hex(EXP_LUT, "exp_lut.hex", 24)
    
    # Config file for testbenches
    config_path = os.path.join(output_dir, "config.txt")
    with open(config_path, 'w') as f:
        f.write(f"# C2PSA Attention Block Test Configuration\n")
        f.write(f"# Generated by golden model\n\n")
        f.write(f"SEQ_LEN={model.seq_len}\n")
        f.write(f"D_MODEL={model.d_model}\n")
        f.write(f"D_HEAD={model.d_head}\n")
        f.write(f"ACT_TOTAL_BITS={ACTIVATION_TOTAL_BITS}\n")
        f.write(f"ACT_FRAC_BITS={ACTIVATION_FRAC_BITS}\n")
        f.write(f"ACC_TOTAL_BITS={ACCUMULATOR_TOTAL_BITS}\n")
        f.write(f"ACC_FRAC_BITS={ACCUMULATOR_FRAC_BITS}\n")
        f.write(f"SOFTMAX_LUT_SIZE={SOFTMAX_LUT_SIZE}\n")
        f.write(f"SOFTMAX_LUT_FRAC_BITS={SOFTMAX_LUT_FRAC_BITS}\n")
        f.write(f"SCALE_FIXED={model.scale}\n")
    print(f"  Wrote {config_path}")


# =============================================================================
# VERIFICATION UTILITIES
# =============================================================================

def compare_outputs(golden: List[List[int]], test: List[List[int]], 
                    tolerance: int = 1, label: str = "test") -> bool:
    """Compare two output matrices, allowing fixed-point rounding tolerance.
    
    tolerance: maximum allowed difference per element (1 = one LSB in Q4.4)
    
    Use this to verify HLS C-sim output and Verilog simulation output
    against the golden model.
    """
    M = len(golden)
    N = len(golden[0])
    
    assert len(test) == M and len(test[0]) == N, \
        f"Shape mismatch: golden {M}x{N}, {label} {len(test)}x{len(test[0])}"
    
    max_error = 0
    error_count = 0
    total = M * N
    
    for i in range(M):
        for j in range(N):
            error = abs(golden[i][j] - test[i][j])
            max_error = max(max_error, error)
            if error > tolerance:
                error_count += 1
                if error_count <= 10:  # only print first 10 mismatches
                    print(f"  MISMATCH at [{i}][{j}]: golden={golden[i][j]} "
                          f"({fixed_to_float(golden[i][j]):.4f}), "
                          f"{label}={test[i][j]} ({fixed_to_float(test[i][j]):.4f}), "
                          f"error={error}")
    
    match_rate = (total - error_count) / total * 100
    print(f"\n{label} comparison: {match_rate:.1f}% match within tolerance={tolerance}")
    print(f"  Max error: {max_error} LSBs ({fixed_to_float(max_error):.4f})")
    print(f"  Mismatches: {error_count}/{total}")
    
    return error_count == 0


def print_lut_stats():
    """Print statistics about the exponential LUT for design documentation."""
    print("\n" + "=" * 60)
    print("EXPONENTIAL LUT STATISTICS")
    print("=" * 60)
    print(f"  Size: {len(EXP_LUT)} entries")
    print(f"  Format: Q4.{SOFTMAX_LUT_FRAC_BITS} (unsigned)")
    print(f"  Min value: {min(EXP_LUT)} (at input {ACT_MIN}, x={fixed_to_float(ACT_MIN):.2f})")
    print(f"  Max value: {max(EXP_LUT)} (at input {ACT_MAX}, x={fixed_to_float(ACT_MAX):.2f})")
    
    # Check accuracy of a few key points
    test_points = [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0]
    print(f"\n  Accuracy check:")
    print(f"  {'Input':>8} {'Fixed':>8} {'LUT exp':>10} {'True exp':>12} {'Error':>8}")
    print(f"  {'-'*50}")
    for x in test_points:
        fixed_x = float_to_fixed(x)
        lut_idx = fixed_x - ACT_MIN
        if 0 <= lut_idx < len(EXP_LUT):
            lut_val = EXP_LUT[lut_idx]
            lut_float = lut_val / SOFTMAX_LUT_SCALE
            true_val = math.exp(x)
            error = abs(lut_float - true_val)
            print(f"  {x:>8.2f} {fixed_x:>8d} {lut_val:>10d} {true_val:>12.6f} {error:>8.6f}")


# =============================================================================
# MAIN — RUN GOLDEN MODEL AND OPTIONALLY EXPORT TEST VECTORS
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="C2PSA Attention Block Fixed-Point Golden Model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python c2psa_golden_model.py                          # run with defaults
  python c2psa_golden_model.py --seq_len 25 --verbose   # small test, detailed output
  python c2psa_golden_model.py --export                 # generate test vectors
  python c2psa_golden_model.py --lut-stats              # print LUT details
        """
    )
    parser.add_argument('--seq_len', type=int, default=25,
                        help='Sequence length (H*W of feature map). Default: 25 (5x5)')
    parser.add_argument('--d_model', type=int, default=64,
                        help='Model embedding dimension. Default: 64')
    parser.add_argument('--d_head', type=int, default=32,
                        help='Attention head dimension. Default: 32')
    parser.add_argument('--verbose', action='store_true',
                        help='Print intermediate values for debugging')
    parser.add_argument('--export', action='store_true',
                        help='Export test vectors for HLS and Verilog testbenches')
    parser.add_argument('--export_dir', type=str, default='test_vectors',
                        help='Directory for exported test vectors')
    parser.add_argument('--lut-stats', action='store_true',
                        help='Print exponential LUT statistics')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("C2PSA ATTENTION BLOCK — FIXED-POINT GOLDEN MODEL")
    print("=" * 60)
    
    if args.lut_stats:
        print_lut_stats()
    
    # Build the model
    model = AttentionGoldenModel(
        d_model=args.d_model,
        d_head=args.d_head,
        seq_len=args.seq_len
    )
    
    # Generate test input
    print(f"\nGenerating test input [{args.seq_len} x {args.d_model}]...")
    X = generate_test_input(args.seq_len, args.d_model)
    print(f"  X[0][:5] = {X[0][:5]} → {[fixed_to_float(v) for v in X[0][:5]]}")
    
    # Run forward pass
    print(f"\nRunning attention forward pass...")
    output = model.forward(X, verbose=args.verbose)
    
    # Summary
    print(f"\n{'='*60}")
    print(f"RESULT SUMMARY")
    print(f"{'='*60}")
    print(f"  Input shape:  [{args.seq_len} x {args.d_model}]")
    print(f"  Output shape: [{len(output)} x {len(output[0])}]")
    
    # Print sample values
    print(f"\n  Sample output values (first 5 of row 0):")
    for j in range(min(5, len(output[0]))):
        print(f"    output[0][{j}] = {output[0][j]:>5d}  ({fixed_to_float(output[0][j]):>8.4f})")
    
    # Verify output is reasonable (not all zeros, not all saturated)
    flat = [output[i][j] for i in range(len(output)) for j in range(len(output[0]))]
    nonzero = sum(1 for v in flat if v != 0)
    saturated = sum(1 for v in flat if v == ACT_MIN or v == ACT_MAX)
    print(f"\n  Non-zero outputs: {nonzero}/{len(flat)} ({100*nonzero/len(flat):.1f}%)")
    print(f"  Saturated outputs: {saturated}/{len(flat)} ({100*saturated/len(flat):.1f}%)")
    
    if saturated > len(flat) * 0.1:
        print(f"  ⚠ WARNING: >10% outputs are saturated. Consider increasing bit width")
        print(f"    or reducing weight magnitude.")
    
    # Export test vectors if requested
    if args.export:
        export_test_vectors(model, X, output, args.export_dir)
    
    print(f"\n{'='*60}")
    print(f"Golden model complete. Use --export to generate HLS/Verilog test vectors.")
    print(f"{'='*60}")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())