// Copyright © 2026 Apple Inc.
//
// Metal kernels of the Qwen4Exp PLE decode path. Each one repeats the arithmetic of the mlx
// operations it replaces: the same dtype at every step, the same order of every sum and no
// fused multiply-add where mlx rounds in between, so the outputs and cached states match them
// bit for bit.

import Foundation
import MLX
import MLXNN

private final class Qwen4ExpPLEKernels: Sendable {
    static let shared = Qwen4ExpPLEKernels()

    let lookupFirst: MLXFast.MLXFastKernel
    let lookupRest: MLXFast.MLXFastKernel
    let gateConv: MLXFast.MLXFastKernel

    private init() {
        let tables = (0 ..< 8).flatMap { ["w\($0)", "s\($0)", "b\($0)"] }
        lookupFirst = MLXFast.metalKernel(
            name: "qwen4_exp_ple_lookup_first",
            inputNames: ["ids", "prev_xor", "mults", "sizes"] + tables,
            outputNames: ["out", "new_xor"],
            source: makePLELookupSource(hasPrefix: false), header: pleHeader)
        lookupRest = MLXFast.metalKernel(
            name: "qwen4_exp_ple_lookup_rest",
            inputNames: ["prefix", "ids", "prev_xor", "mults", "sizes"] + tables,
            outputNames: ["out"],
            source: makePLELookupSource(hasPrefix: true), header: pleHeader)
        gateConv = MLXFast.metalKernel(
            name: "qwen4_exp_ple_gate_conv",
            inputNames: [
                "hidden", "raw_key", "value", "conv_state", "conv_w", "nk_w", "nq_w", "nc_w",
                "scales", "eps",
            ],
            outputNames: ["out", "new_conv_state"],
            source: pleGateConvSource, header: pleHeader)
    }
}

/// mlx's `Sigmoid` (kernels/unary_ops.h) and signed integer `Remainder` (kernels/binary_ops.h).
private let pleHeader = """
        template <typename T> inline T mlx_sigmoid(T x) {
            auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
            return (x < 0) ? y : 1 - y;
        }

        inline int64_t mlx_rem(int64_t x, int64_t y) {
            int64_t r = x % y;
            if (r != 0 && ((r < 0) != (y < 0))) {
                r += y;
            }
            return r;
        }
    """

private func runsPLEDecodeKernels(_ dtype: DType) -> Bool {
    Device.defaultDevice().deviceType == .gpu && (dtype == .bfloat16 || dtype == .float16)
}

// MARK: - N-gram lookup

private func makePLELookupSource(hasPrefix: Bool) -> String {
    let headOffset = hasPrefix ? 8 : 0
    let writeXor =
        hasPrefix
        ? ""
        : """
                for (int j = 0; j < N - 1; j++) {
                    new_xor[j] = (j < N - 2) ? (HAS_PREV ? prev_xor[j + 1] : 0) : (tok ^ int32_t(EOS));
                }
        """
    let copyPrefix =
        hasPrefix
        ? """
            for (uint i = tid; i < 8 * HD; i += tg) {
                out[i] = prefix[i];
            }
        """
        : ""
    return """
        constexpr int WORDS = HD / 8;
        constexpr int GROUPS = HD / GS;
        constexpr int HEAD_OFFSET = \(headOffset);
        uint tid = thread_position_in_threadgroup.x;
        uint tg = threads_per_threadgroup.x;
        threadgroup uint32_t rows_tg[8];

        if (tid == 0) {
            int32_t tok = static_cast<int32_t>(ids[0]);
            int32_t hist[N];
            for (int j = 0; j < N - 1; j++) {
                int32_t px = HAS_PREV ? prev_xor[j] : 0;
                hist[j] = px ^ int32_t(EOS);
            }
            hist[N - 1] = tok;
        \(writeXor)
            int64_t eos64 = static_cast<int64_t>(int32_t(EOS));
            int64_t t_prev = static_cast<int64_t>(hist[N - 1]);
            int64_t mixed = static_cast<int64_t>(
                static_cast<uint64_t>(t_prev) * static_cast<uint64_t>(mults[0]));
            for (int s = 1; s < N; s++) {
                int64_t older = static_cast<int64_t>(hist[N - 1 - s]);
                int64_t t_cur = (s >= 2 && t_prev == eos64) ? eos64 : older;
                t_prev = t_cur;
                int64_t term = static_cast<int64_t>(
                    static_cast<uint64_t>(t_cur) * static_cast<uint64_t>(mults[s]));
                mixed ^= term;
                for (int k = 0; k < HPG; k++) {
                    int h = (s - 1) * HPG + k;
                    if (h >= HEAD_OFFSET && h < HEAD_OFFSET + CHUNK) {
                        rows_tg[h - HEAD_OFFSET] = static_cast<uint32_t>(mlx_rem(mixed, sizes[h]));
                    }
                }
            }
        }
        \(copyPrefix)
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // mlx's 4-bit `affine_dequantize`: `scale * d + bias` in T.
        device T* base_out = out + HEAD_OFFSET * HD;
        for (uint idx = tid; idx < uint(CHUNK * WORDS); idx += tg) {
            uint h = idx / WORDS;
            uint col = idx % WORDS;
            size_t row = size_t(rows_tg[h]);
            size_t g = row * GROUPS + (col * 8) / GS;
            uint32_t packed;
            T scale;
            T bias;
            switch (h) {
            case 0: packed = w0[row * WORDS + col]; scale = s0[g]; bias = b0[g]; break;
            case 1: packed = w1[row * WORDS + col]; scale = s1[g]; bias = b1[g]; break;
            case 2: packed = w2[row * WORDS + col]; scale = s2[g]; bias = b2[g]; break;
            case 3: packed = w3[row * WORDS + col]; scale = s3[g]; bias = b3[g]; break;
            case 4: packed = w4[row * WORDS + col]; scale = s4[g]; bias = b4[g]; break;
            case 5: packed = w5[row * WORDS + col]; scale = s5[g]; bias = b5[g]; break;
            case 6: packed = w6[row * WORDS + col]; scale = s6[g]; bias = b6[g]; break;
            default: packed = w7[row * WORDS + col]; scale = s7[g]; bias = b7[g]; break;
            }
            device T* dst = base_out + idx * 8;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 8; i++) {
                uint8_t d = (packed >> (4 * i)) & 0x0f;
                dst[i] = scale * d + bias;
            }
        }
        """
}

/// Whether ``qwen4ExpPLELookup(ids:previousXor:multipliers:sizes:tables:ngramSize:headsPerNgram:eosTokenId:)``
/// runs for one token and these 4-bit affine tables.
func qwen4ExpSupportsPLELookup(
    ids: MLXArray, previousXor: MLXArray?, tables: [Embedding], headVocabSizes: [Int],
    ngramSize: Int, headsPerNgram: Int
) -> Bool {
    let ngramHeads = (ngramSize - 1) * headsPerNgram
    guard ids.shape == [1, 1], ids.dtype == .int32 || ids.dtype == .int64,
        (2 ... 8).contains(ngramSize), headsPerNgram > 0, (1 ... 16).contains(ngramHeads),
        tables.count == ngramHeads, headVocabSizes.count == ngramHeads,
        let first = tables.first as? QuantizedEmbedding
    else { return false }
    if let previousXor {
        guard previousXor.dtype == .int32, previousXor.shape == [1, ngramSize - 1] else {
            return false
        }
    }
    let dtype = first.scales.dtype
    let groupSize = first.groupSize
    let headDim = first.shape.1
    guard runsPLEDecodeKernels(dtype), [32, 64, 128].contains(groupSize),
        headDim % groupSize == 0, headDim % 8 == 0, headDim <= 1024
    else { return false }
    return zip(tables, headVocabSizes).allSatisfy { table, rows in
        guard let q = table as? QuantizedEmbedding else { return false }
        return type(of: q) == QuantizedEmbedding.self && q.mode == .affine && q.bits == 4
            && q.groupSize == groupSize && q.globalScale == nil && q.biases != nil
            && q.scales.dtype == dtype && q.biases?.dtype == dtype
            && q.shape == (rows, headDim)
    }
}

/// The n-gram hash, `token ^ eos` state update and quantized table lookups of one token, in
/// at most two dispatches of eight heads so the buffers stay within Metal's 31-buffer limit.
func qwen4ExpPLELookup(
    ids: MLXArray, previousXor: MLXArray?, multipliers: MLXArray, sizes: MLXArray,
    tables: [Embedding], ngramSize: Int, headsPerNgram: Int, eosTokenId: Int
) -> (embedding: MLXArray, newXor: MLXArray) {
    let quantized = tables.map { $0 as! QuantizedEmbedding }
    let dtype = quantized[0].scales.dtype
    let headDim = quantized[0].shape.1
    let groupSize = quantized[0].groupSize
    let totalHeads = quantized.count
    let firstChunk = Swift.min(totalHeads, 8)
    let prev = previousXor?.reshaped(-1) ?? MLXArray([Int32(0)])
    let hasPrev = previousXor != nil

    func tableBuffers(from offset: Int, count: Int) -> [MLXArray] {
        (0 ..< 8).flatMap { i -> [MLXArray] in
            let q = quantized[offset + Swift.min(i, count - 1)]
            return [q.weight, q.scales, q.biases!]
        }
    }

    let firstWords = firstChunk * (headDim / 8)
    let firstTG = Swift.min(1024, Swift.max(32, ((firstWords + 31) / 32) * 32))
    let firstOutShape = totalHeads <= 8 ? [1, 1, firstChunk * headDim] : [firstChunk * headDim]
    let kernels = Qwen4ExpPLEKernels.shared
    let firstOutputs = kernels.lookupFirst(
        [ids.reshaped(-1), prev, multipliers, sizes] + tableBuffers(from: 0, count: firstChunk),
        template: [
            ("T", dtype), ("N", ngramSize), ("HPG", headsPerNgram),
            ("CHUNK", firstChunk), ("HD", headDim), ("GS", groupSize), ("EOS", eosTokenId),
            ("HAS_PREV", hasPrev),
        ],
        grid: (firstTG, 1, 1),
        threadGroup: (firstTG, 1, 1),
        outputShapes: [firstOutShape, [1, ngramSize - 1]],
        outputDTypes: [dtype, .int32])

    guard totalHeads > 8 else {
        return (firstOutputs[0], firstOutputs[1])
    }

    let restChunk = totalHeads - 8
    let restWords = Swift.max(8 * (headDim / 8), restChunk * (headDim / 8))
    let restTG = Swift.min(1024, Swift.max(32, ((restWords + 31) / 32) * 32))
    let combined = kernels.lookupRest(
        [firstOutputs[0], ids.reshaped(-1), prev, multipliers, sizes]
            + tableBuffers(from: 8, count: restChunk),
        template: [
            ("T", dtype), ("N", ngramSize), ("HPG", headsPerNgram),
            ("CHUNK", restChunk), ("HD", headDim), ("GS", groupSize), ("EOS", eosTokenId),
            ("HAS_PREV", hasPrev),
        ],
        grid: (restTG, 1, 1),
        threadGroup: (restTG, 1, 1),
        outputShapes: [[1, 1, totalHeads * headDim]],
        outputDTypes: [dtype])[0]
    return (combined, firstOutputs[1])
}

// MARK: - PLE gate and dilated conv decode

/// One threadgroup per stream: grouped key and query RMSNorms, T-precision dot product,
/// signed-sqrt sigmoid gate, grouped conv RMSNorm, dilated depthwise conv with silu, and
/// `hidden + (gated + conv)`.
private let pleGateConvSource = """
        constexpr int C = G * D;
        constexpr int N_STATE = (KS - 1) * DIL;
        constexpr int ACTIVE = D / 4;
        constexpr int TG = ((ACTIVE + 31) / 32) * 32;
        constexpr int SIMDS = TG / 32;

        uint s = threadgroup_position_in_grid.x;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint sg = simdgroup_index_in_threadgroup;

        threadgroup float sums_k[32];
        threadgroup float sums_q[32];
        threadgroup float inv_kq[2];
        threadgroup T prod_tg[D <= 1024 ? D : 1];
        threadgroup T red_tg[32];
        threadgroup T sig_gate_tg[1];
        threadgroup float inv_c_tg[1];

        // normKey and normQuery: mlx's rms_single_row (4 values per thread), then * weight.
        int base = s * D + tid * 4;
        T h_val[4];
        float rk[4];
        float hq[4];
        float acc_k = 0.0f;
        float acc_q = 0.0f;
        if (tid < ACTIVE) {
            for (int i = 0; i < 4; i++) {
                T hi = hidden[base + i];
                h_val[i] = hi;
                rk[i] = static_cast<float>(raw_key[base + i]);
                hq[i] = static_cast<float>(hi);
                acc_k += rk[i] * rk[i];
                acc_q += hq[i] * hq[i];
            }
        }
        acc_k = simd_sum(acc_k);
        acc_q = simd_sum(acc_q);
        if (sg == 0) {
            sums_k[lane] = 0.0f;
            sums_q[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            sums_k[sg] = acc_k;
            sums_q[sg] = acc_q;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float sk = simd_sum(sums_k[lane]);
            float sq = simd_sum(sums_q[lane]);
            if (lane == 0) {
                inv_kq[0] = metal::precise::rsqrt(sk / uint(D) + eps[0]);
                inv_kq[1] = metal::precise::rsqrt(sq / uint(D) + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        T prod[4];
        float inv_k = inv_kq[0];
        float inv_q = inv_kq[1];
        if (tid < ACTIVE) {
            for (int i = 0; i < 4; i++) {
                #pragma clang fp contract(off)
                T ki = static_cast<T>(rk[i] * inv_k) * nk_w[base + i];
                T qi = static_cast<T>(hq[i] * inv_q) * nq_w[base + i];
                T pi = ki * qi;
                prod[i] = pi;
                if (D <= 1024) {
                    prod_tg[tid * 4 + i] = pi;
                }
            }
        }
        if (D <= 1024) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // (key * query).sum(-1) in T: row_reduce_small (D <= 64) or row_reduce_looped (D > 64).
        T dot = T(0);
        if (D <= 64) {
            if (tid == 0) {
                T total = T(0);
                for (int j = 0; j < D; j++) {
                    total = prod_tg[j] + total;
                }
                dot = total;
            }
        } else if (D <= 1024) {
            constexpr int RED_TG = D <= 512 ? 32 : 128;
            constexpr int RED_SIMDS = RED_TG / 32;
            constexpr int BLOCKS = D / (RED_TG * 4);
            constexpr int EXTRA = D - BLOCKS * (RED_TG * 4);
            T total = T(0);
            if (sg < RED_SIMDS) {
                T row_total = T(0);
                const threadgroup T* in_ptr = prod_tg + tid * 4;
                for (int b = 0; b < BLOCKS; b++) {
                    for (int i = 0; i < 4; i++) {
                        row_total = in_ptr[i] + row_total;
                    }
                    in_ptr += RED_TG * 4;
                }
                int index = int(tid) * 4;
                if (index + 4 <= EXTRA) {
                    for (int i = 0; i < 4; i++) {
                        row_total = in_ptr[i] + row_total;
                    }
                } else {
                    for (int i = 0; index + i < EXTRA; i++) {
                        row_total = in_ptr[i] + row_total;
                    }
                }
                total = simd_sum(T(0) + row_total);
                if (RED_SIMDS > 1 && lane == 0) {
                    red_tg[sg] = total;
                }
            }
            if (RED_SIMDS > 1) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0) {
                    T v = (tid < RED_SIMDS) ? red_tg[tid] : T(0);
                    dot = simd_sum(v);
                }
            } else if (sg == 0) {
                dot = total;
            }
        } else {
            T row_total = T(0);
            if (tid < ACTIVE) {
                for (int i = 0; i < 4; i++) {
                    row_total = prod[i] + row_total;
                }
            }
            T total = simd_sum(T(0) + row_total);
            if (lane == 0) {
                red_tg[sg] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) {
                T v = (tid < SIMDS) ? red_tg[tid] : T(0);
                dot = simd_sum(v);
            }
        }

        if (tid == 0) {
            #pragma clang fp contract(off)
            T g0 = dot / scales[0];
            T ag = metal::abs(g0);
            T clamped = metal::isnan(ag) ? ag : (ag > scales[1] ? ag : scales[1]);
            T sq = metal::precise::sqrt(clamped);
            T sgn = static_cast<T>((g0 > T(0)) - (g0 < T(0)));
            T gate = sq * sgn;
            sig_gate_tg[0] = mlx_sigmoid(gate);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // sigmoid(gate) * value, then normConv (rms_single_row).
        T sig_gate = sig_gate_tg[0];
        T gated_val[4];
        float gf[4];
        float acc_c = 0.0f;
        if (tid < ACTIVE) {
            for (int i = 0; i < 4; i++) {
                #pragma clang fp contract(off)
                T gi = sig_gate * value[tid * 4 + i];
                gated_val[i] = gi;
                gf[i] = static_cast<float>(gi);
                acc_c += gf[i] * gf[i];
            }
        }
        acc_c = simd_sum(acc_c);
        if (sg == 0) {
            sums_k[lane] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) {
            sums_k[sg] = acc_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float sc = simd_sum(sums_k[lane]);
            if (lane == 0) {
                inv_c_tg[0] = metal::precise::rsqrt(sc / uint(D) + eps[0]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Shift the dilated conv state, run the depthwise conv and silu, and add to hidden.
        if (tid < ACTIVE) {
            float inv_c = inv_c_tg[0];
            for (int i = 0; i < 4; i++) {
                int c = base + i;
                T conv_in;
                {
                    #pragma clang fp contract(off)
                    conv_in = static_cast<T>(gf[i] * inv_c) * nc_w[c];
                }
                for (int t = 0; t < N_STATE; t++) {
                    T next_s = (t < N_STATE - 1)
                        ? (HAS_STATE ? conv_state[(t + 1) * C + c] : T(0))
                        : conv_in;
                    new_conv_state[t * C + c] = next_s;
                }
                float acc = 0.0f;
                for (int k = 0; k < KS; k++) {
                    T xk = (k < KS - 1)
                        ? (HAS_STATE ? conv_state[(k * DIL) * C + c] : T(0))
                        : conv_in;
                    acc += static_cast<float>(xk) * static_cast<float>(conv_w[c * KS + k]);
                }
                T conv = static_cast<T>(acc);
                {
                    #pragma clang fp contract(off)
                    T conv_silu = conv * mlx_sigmoid(conv);
                    T ple_out = gated_val[i] + conv_silu;
                    out[c] = h_val[i] + ple_out;
                }
            }
        }
    """

/// Whether ``qwen4ExpPLEGateConvDecode(hidden:key:value:convState:convWeight:normKeyWeight:normQueryWeight:normConvWeight:streams:dimensions:dilation:normEps:)``
/// runs for one token.
func qwen4ExpSupportsPLEGateConvDecode(
    hidden: MLXArray, key: MLXArray, value: MLXArray, convState: MLXArray?,
    convWeight: MLXArray, normWeights: [MLXArray], streams: Int, dimensions: Int,
    dilation: Int
) -> Bool {
    let dtype = hidden.dtype
    let width = streams * dimensions
    let kernelSize = convWeight.dim(1)
    let stateLength = (kernelSize - 1) * dilation
    if let convState {
        guard convState.dtype == dtype, convState.shape == [1, stateLength, width] else {
            return false
        }
    }
    return runsPLEDecodeKernels(dtype)
        && hidden.size == width && key.dtype == dtype && key.size == width
        && value.dtype == dtype && value.size == dimensions
        && [1, 2, 4, 8].contains(streams) && dimensions >= 64
        && dimensions % 64 == 0 && dimensions <= 4096
        && (2 ... 8).contains(kernelSize) && (1 ... 8).contains(dilation)
        && convWeight.dtype == dtype && convWeight.shape == [width, kernelSize, 1]
        && normWeights.count == 3
        && normWeights.allSatisfy { $0.dtype == dtype && $0.size == width }
}

/// The PLE step of one token after its `[keyProj, valueProj]` projection, plus the outer
/// residual `hidden + (gated + silu(conv1d(normConv(gated))))`, in one kernel instead of twenty.
func qwen4ExpPLEGateConvDecode(
    hidden: MLXArray, key: MLXArray, value: MLXArray, convState: MLXArray?,
    convWeight: MLXArray, normKeyWeight: MLXArray, normQueryWeight: MLXArray,
    normConvWeight: MLXArray, streams: Int, dimensions: Int, dilation: Int, normEps: Float
) -> (out: MLXArray, convState: MLXArray) {
    let dtype = hidden.dtype
    let width = streams * dimensions
    let kernelSize = convWeight.dim(1)
    let stateLength = (kernelSize - 1) * dilation
    let tg = Swift.max(32, ((dimensions / 4 + 31) / 32) * 32)
    let dummyState = convState?.reshaped(-1) ?? MLXArray([Float(0)]).asType(dtype)
    let outputs = Qwen4ExpPLEKernels.shared.gateConv(
        [
            hidden.reshaped(-1), key.reshaped(-1), value.reshaped(-1), dummyState,
            convWeight.reshaped(-1), normKeyWeight, normQueryWeight, normConvWeight,
            MLXArray([Float(dimensions).squareRoot(), Float(1e-6)]).asType(dtype),
            MLXArray([normEps]),
        ],
        template: [
            ("T", dtype), ("G", streams), ("D", dimensions), ("KS", kernelSize),
            ("DIL", dilation), ("HAS_STATE", convState != nil),
        ],
        grid: (tg * streams, 1, 1),
        threadGroup: (tg, 1, 1),
        outputShapes: [hidden.shape, [1, stateLength, width]],
        outputDTypes: [dtype, dtype])
    return (outputs[0], outputs[1])
}
