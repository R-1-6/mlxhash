// Placeholder for a Metal compute kernel implementing SHA-256 compression.
// Not compiled/invoked by the prototype. See README in this directory.

#include <metal_stdlib>
using namespace metal;

kernel void sha256_words16(
    device const uint* words16 [[ buffer(0) ]],   // N x 16 input words
    device uint* out8 [[ buffer(1) ]],            // N x 8 output words
    constant uint& N [[ buffer(2) ]],
    uint tid [[ thread_position_in_grid ]]
) {
    if (tid >= N) return;
    // TODO: Implement 64-round SHA-256 compression over one 512-bit block.
    // Each thread handles one message. Read words16[tid*16 + i], compute, write out8[tid*8 + j].
}

