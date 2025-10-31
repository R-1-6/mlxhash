// Metal SHA-256 kernels
#include <metal_stdlib>
using namespace metal;

constant uint K256[64] = {
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
};

inline uint ROTR(uint x, uint n) { return (x >> n) | (x << (32u - n)); }
inline uint CH(uint x, uint y, uint z) { return (x & y) ^ (~x & z); }
inline uint MAJ(uint x, uint y, uint z) { return (x & y) ^ (x & z) ^ (y & z); }
inline uint SIG0(uint x) { return ROTR(x, 2u) ^ ROTR(x, 13u) ^ ROTR(x, 22u); }
inline uint SIG1(uint x) { return ROTR(x, 6u) ^ ROTR(x, 11u) ^ ROTR(x, 25u); }
inline uint sig0(uint x) { return ROTR(x, 7u) ^ ROTR(x, 18u) ^ (x >> 3u); }
inline uint sig1(uint x) { return ROTR(x, 17u) ^ ROTR(x, 19u) ^ (x >> 10u); }

// words16: N x 16 big-endian 32-bit words (single 512-bit block per message)
kernel void sha256_words16_inner(
    device const uint* words16     [[ buffer(0) ]],
    device uint* out8              [[ buffer(1) ]],
    constant uint& N               [[ buffer(2) ]],
    constant uint& inner_loops     [[ buffer(3) ]],
    uint gid                       [[ thread_position_in_grid ]]
) {
    if (gid >= N) return;

    // Load message schedule W0..15, compute W16..63
    uint W[64];
    uint base = gid * 16u;
    #pragma unroll
    for (uint t = 0; t < 16u; ++t) {
        W[t] = words16[base + t];
    }
    #pragma unroll
    for (uint t = 16u; t < 64u; ++t) {
        uint s1 = sig1(W[t - 2u]);
        uint s0 = sig0(W[t - 15u]);
        W[t] = s1 + W[t - 7u] + s0 + W[t - 16u];
    }

    uint a0 = 0x6A09E667u, b0 = 0xBB67AE85u, c0 = 0x3C6EF372u, d0 = 0xA54FF53Au;
    uint e0 = 0x510E527Fu, f0 = 0x9B05688Cu, g0 = 0x1F83D9ABu, h0 = 0x5BE0CD19u;

    uint a,b,c,d,e,f,g,h;
    for (uint iter = 0; iter < inner_loops; ++iter) {
        a=a0; b=b0; c=c0; d=d0; e=e0; f=f0; g=g0; h=h0;
        #pragma unroll
        for (uint t = 0; t < 64u; ++t) {
            uint T1 = h + SIG1(e) + CH(e,f,g) + K256[t] + W[t];
            uint T2 = SIG0(a) + MAJ(a,b,c);
            h = g;
            g = f;
            f = e;
            e = d + T1;
            d = c;
            c = b;
            b = a;
            a = T1 + T2;
        }
        a0 += a; b0 += b; c0 += c; d0 += d; e0 += e; f0 += f; g0 += g; h0 += h;
    }

    // Store output state (8 words)
    uint o = gid * 8u;
    out8[o + 0u] = a0;
    out8[o + 1u] = b0;
    out8[o + 2u] = c0;
    out8[o + 3u] = d0;
    out8[o + 4u] = e0;
    out8[o + 5u] = f0;
    out8[o + 6u] = g0;
    out8[o + 7u] = h0;
}

// On-GPU candidate generation: base-N mask to fixed-length message, single-block
kernel void sha256_mask(
    device const uchar* alphabet          [[ buffer(0) ]],
    constant uint& base                   [[ buffer(1) ]],
    constant uint& msglen                 [[ buffer(2) ]],
    constant ulong& start_index           [[ buffer(3) ]],
    constant uint& N                      [[ buffer(4) ]],
    constant uint& inner_loops            [[ buffer(5) ]],
    device atomic_uint* match_count       [[ buffer(6) ]],  // optional; may be unused
    device uint* sink                     [[ buffer(7) ]],  // prevent DCE; write once
    uint gid                              [[ thread_position_in_grid ]]
){
    if (gid >= N) return;

    // Generate message bytes for index = start_index + gid
    ulong idx = start_index + (ulong)gid;
    uchar block[64];
    // zero
    for (uint i = 0; i < 64u; ++i) block[i] = (uchar)0;
    // fill from rightmost to leftmost so the most significant digit is at position 0
    ulong x = idx;
    for (uint j = 0; j < msglen; ++j) {
        uint d = (uint)(x % (ulong)base);
        x /= (ulong)base;
        block[msglen - 1u - j] = alphabet[d];
    }
    // SHA-256 padding
    block[msglen] = (uchar)0x80;
    ulong bitlen = (ulong)msglen * 8ul;
    for (uint i = 0; i < 8u; ++i) {
        block[63u - i] = (uchar)((bitlen >> (8u * i)) & 0xFFul);
    }

    // Pack to words w[0..15] (big-endian) and use rolling schedule
    uint w[16];
    for (uint i = 0; i < 16u; ++i) {
        uint wi = ((uint)block[i*4u+0u] << 24u) | ((uint)block[i*4u+1u] << 16u) |
                  ((uint)block[i*4u+2u] << 8u)  | ((uint)block[i*4u+3u]);
        w[i] = wi;
    }

    uint a0 = 0x6A09E667u, b0 = 0xBB67AE85u, c0 = 0x3C6EF372u, d0 = 0xA54FF53Au;
    uint e0 = 0x510E527Fu, f0 = 0x9B05688Cu, g0 = 0x1F83D9ABu, h0 = 0x5BE0CD19u;

    uint a,b,c,d,e,f,g,h;
    for (uint iter = 0; iter < inner_loops; ++iter) {
        a=a0; b=b0; c=c0; d=d0; e=e0; f=f0; g=g0; h=h0;
        #pragma unroll
        for (uint t = 0; t < 64u; ++t) {
            uint wt;
            if (t < 16u) {
                wt = w[t];
            } else {
                uint s1 = sig1(w[(t - 2u) & 15u]);
                uint s0 = sig0(w[(t - 15u) & 15u]);
                wt = s1 + w[(t - 7u) & 15u] + s0 + w[(t - 16u) & 15u];
                w[t & 15u] = wt;
            }
            uint T1 = h + SIG1(e) + CH(e,f,g) + K256[t] + wt;
            uint T2 = SIG0(a) + MAJ(a,b,c);
            h = g;
            g = f;
            f = e;
            e = d + T1;
            d = c;
            c = b;
            b = a;
            a = T1 + T2;
        }
        a0 += a; b0 += b; c0 += c; d0 += d; e0 += e; f0 += f; g0 += g; h0 += h;
    }

    if (gid == 0u) {
        sink[0] = (a0 ^ b0) ^ (c0 ^ d0) ^ (e0 ^ f0) ^ (g0 ^ h0);
        (void)match_count; // may be unused
    }
}

// On-GPU candidate generation with target compare. One compression per candidate.
kernel void sha256_mask_match(
    device const uchar* alphabet          [[ buffer(0) ]],
    constant uint& base                   [[ buffer(1) ]],
    constant uint& msglen                 [[ buffer(2) ]],
    constant ulong& start_index           [[ buffer(3) ]],
    constant uint& N                      [[ buffer(4) ]],
    device const uint* target8            [[ buffer(5) ]],
    device atomic_uint* match_count       [[ buffer(6) ]],
    device ulong* found_index             [[ buffer(7) ]],
    device uint* sink                     [[ buffer(8) ]],
    uint gid                              [[ thread_position_in_grid ]]
){
    if (gid >= N) return;

    ulong idx = start_index + (ulong)gid;
    uchar block[64];
    for (uint i = 0; i < 64u; ++i) block[i] = (uchar)0;
    ulong x = idx;
    for (uint j = 0; j < msglen; ++j) {
        uint d = (uint)(x % (ulong)base);
        x /= (ulong)base;
        block[msglen - 1u - j] = alphabet[d];
    }
    block[msglen] = (uchar)0x80;
    ulong bitlen = (ulong)msglen * 8ul;
    for (uint i = 0; i < 8u; ++i) block[63u - i] = (uchar)((bitlen >> (8u * i)) & 0xFFul);

    uint w[16];
    for (uint i = 0; i < 16u; ++i) {
        uint wi = ((uint)block[i*4u+0u] << 24u) | ((uint)block[i*4u+1u] << 16u) |
                  ((uint)block[i*4u+2u] << 8u)  | ((uint)block[i*4u+3u]);
        w[i] = wi;
    }

    uint a = 0x6A09E667u, b = 0xBB67AE85u, c = 0x3C6EF372u, d = 0xA54FF53Au;
    uint e = 0x510E527Fu, f = 0x9B05688Cu, g = 0x1F83D9ABu, h = 0x5BE0CD19u;
    uint A=a, B=b, C=c, D=d, E=e, F=f, G=g, H=h;
    #pragma unroll
    for (uint t = 0; t < 64u; ++t) {
        uint wt;
        if (t < 16u) {
            wt = w[t];
        } else {
            uint s1 = sig1(w[(t - 2u) & 15u]);
            uint s0 = sig0(w[(t - 15u) & 15u]);
            wt = s1 + w[(t - 7u) & 15u] + s0 + w[(t - 16u) & 15u];
            w[t & 15u] = wt;
        }
        uint T1 = H + SIG1(E) + CH(E,F,G) + K256[t] + wt;
        uint T2 = SIG0(A) + MAJ(A,B,C);
        H = G; G = F; F = E; E = D + T1; D = C; C = B; B = A; A = T1 + T2;
    }

    uint out0 = a + A; uint out1 = b + B; uint out2 = c + C; uint out3 = d + D;
    uint out4 = e + E; uint out5 = f + F; uint out6 = g + G; uint out7 = h + H;

    // Compare
    bool eq = (out0 == target8[0]) & (out1 == target8[1]) & (out2 == target8[2]) & (out3 == target8[3]) &
              (out4 == target8[4]) & (out5 == target8[5]) & (out6 == target8[6]) & (out7 == target8[7]);
    if (eq) {
        uint prev = atomic_fetch_add_explicit(match_count, 1u, memory_order_relaxed);
        if (prev == 0u) {
            *found_index = idx;
        }
    }
    if (gid == 0u) sink[0] = out0 ^ out1 ^ out2 ^ out3 ^ out4 ^ out5 ^ out6 ^ out7;
}

// On-GPU candidate generation with per-thread multiple candidates via digit increment (reduces div/mod work).
kernel void sha256_mask_stride(
    device const uchar* alphabet          [[ buffer(0) ]],
    constant uint& base                   [[ buffer(1) ]],
    constant uint& msglen                 [[ buffer(2) ]],
    constant ulong& start_index           [[ buffer(3) ]],
    constant uint& N                      [[ buffer(4) ]],
    constant uint& iters                  [[ buffer(5) ]],
    device atomic_uint* match_count       [[ buffer(6) ]],
    device uint* sink                     [[ buffer(7) ]],
    uint gid                              [[ thread_position_in_grid ]]
){
    if (gid >= N) return;
    ulong idx0 = start_index + (ulong)gid;
    // Decompose once into base digits (least significant at end)
    uint digits[64]; // supports msglen up to 64
    ulong tmp = idx0;
    for (int j = int(msglen) - 1; j >= 0; --j) {
        digits[j] = (uint)(tmp % (ulong)base);
        tmp /= (ulong)base;
    }
    uint local = 0;
    for (uint it = 0; it < iters; ++it) {
        // Build block
        uchar block[64];
        for (uint i = 0; i < 64u; ++i) block[i] = (uchar)0;
        for (uint j = 0; j < msglen; ++j) block[j] = alphabet[digits[j]];
        block[msglen] = (uchar)0x80;
        ulong bitlen = (ulong)msglen * 8ul;
        for (uint i = 0; i < 8u; ++i) block[63u - i] = (uchar)((bitlen >> (8u * i)) & 0xFFul);

        uint W[64];
        for (uint i = 0; i < 16u; ++i) {
            uint w = ((uint)block[i*4u+0u] << 24u) | ((uint)block[i*4u+1u] << 16u) |
                     ((uint)block[i*4u+2u] << 8u)  | ((uint)block[i*4u+3u]);
            W[i] = w;
        }
        #pragma unroll
        for (uint t = 16u; t < 64u; ++t) {
            uint s1 = sig1(W[t - 2u]);
            uint s0 = sig0(W[t - 15u]);
            W[t] = s1 + W[t - 7u] + s0 + W[t - 16u];
        }
        uint a = 0x6A09E667u, b = 0xBB67AE85u, c = 0x3C6EF372u, d = 0xA54FF53Au;
        uint e = 0x510E527Fu, f = 0x9B05688Cu, g = 0x1F83D9ABu, h = 0x5BE0CD19u;
        uint A=a, B=b, C=c, D=d, E=e, F=f, G=g, H=h;
        #pragma unroll
        for (uint t = 0; t < 64u; ++t) {
            uint T1 = H + SIG1(E) + CH(E,F,G) + K256[t] + W[t];
            uint T2 = SIG0(A) + MAJ(A,B,C);
            H = G; G = F; F = E; E = D + T1; D = C; C = B; B = A; A = T1 + T2;
        }
        local ^= (a + A) ^ (b + B) ^ (c + C) ^ (d + D) ^ (e + E) ^ (f + F) ^ (g + G) ^ (h + H);

        // Increment digits base-N with carry
        int pos = int(msglen) - 1;
        for (; pos >= 0; --pos) {
            uint v = digits[pos] + 1u;
            if (v >= base) { digits[pos] = 0u; continue; }
            digits[pos] = v; break;
        }
        if (pos < 0) break; // overflow; no more unique candidates
    }
    if (gid == 0u) sink[0] = local;
}

// Specialized fast-path for msglen == 8: precomputed padding and length, minimal packing.
kernel void sha256_mask8(
    device const uchar* alphabet          [[ buffer(0) ]],
    constant uint& base                   [[ buffer(1) ]],
    constant ulong& start_index           [[ buffer(2) ]],
    constant uint& N                      [[ buffer(3) ]],
    constant uint& inner_loops            [[ buffer(4) ]],
    device uint* sink                     [[ buffer(5) ]],
    uint gid                              [[ thread_position_in_grid ]]
){
    if (gid >= N) return;
    ulong x = start_index + (ulong)gid;
    // Build 8 bytes via base-N digits (most significant at position 0)
    uchar b[8];
    for (int j = 7; j >= 0; --j) { uint d = (uint)(x % (ulong)base); x /= (ulong)base; b[j] = alphabet[d]; }

    // Construct W[0..15]
    uint w[16];
    w[0] = ((uint)b[0] << 24u) | ((uint)b[1] << 16u) | ((uint)b[2] << 8u) | (uint)b[3];
    w[1] = ((uint)b[4] << 24u) | ((uint)b[5] << 16u) | ((uint)b[6] << 8u) | (uint)b[7];
    w[2] = 0x80000000u;
    for (uint i = 3u; i < 15u; ++i) w[i] = 0u;
    w[15] = 64u;

    uint a0 = 0x6A09E667u, b0 = 0xBB67AE85u, c0 = 0x3C6EF372u, d0 = 0xA54FF53Au;
    uint e0 = 0x510E527Fu, f0 = 0x9B05688Cu, g0 = 0x1F83D9ABu, h0 = 0x5BE0CD19u;

    uint a,b_,c,d,e,f,g,h;
    uint local = 0u;
    for (uint iter = 0; iter < inner_loops; ++iter) {
        a=a0; b_=b0; c=c0; d=d0; e=e0; f=f0; g=g0; h=h0;
        #pragma unroll
        for (uint t = 0; t < 64u; ++t) {
            uint wt;
            if (t < 16u) {
                wt = w[t];
            } else {
                uint s1 = sig1(w[(t - 2u) & 15u]);
                uint s0 = sig0(w[(t - 15u) & 15u]);
                wt = s1 + w[(t - 7u) & 15u] + s0 + w[(t - 16u) & 15u];
                w[t & 15u] = wt;
            }
            uint T1 = h + SIG1(e) + CH(e,f,g) + K256[t] + wt;
            uint T2 = SIG0(a) + MAJ(a,b_,c);
            h = g; g = f; f = e; e = d + T1; d = c; c = b_; b_ = a; a = T1 + T2;
        }
        // Accumulate a tiny sink to prevent DCE
        local ^= (a0 + a) ^ (b0 + b_) ^ (c0 + c) ^ (d0 + d) ^ (e0 + e) ^ (f0 + f) ^ (g0 + g) ^ (h0 + h);
    }
    if (gid == 0u) sink[0] = local;
}
