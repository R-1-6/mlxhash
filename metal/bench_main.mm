#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>

#include <vector>
#include <string>
#include <random>
#include <chrono>
#include <cstdio>

static void pack_single_block_words(const uint8_t* msg, uint32_t msglen, uint32_t* out16) {
    // Build 64-byte block with padding
    uint8_t block[64] = {0};
    memcpy(block, msg, msglen);
    block[msglen] = 0x80;
    uint64_t bitlen = (uint64_t)msglen * 8ull;
    for (int i = 0; i < 8; ++i) block[63 - i] = (uint8_t)((bitlen >> (8 * i)) & 0xFF);
    // Convert to big-endian 32-bit words
    for (int i = 0; i < 16; ++i) {
        uint32_t w = ((uint32_t)block[i*4+0] << 24) | ((uint32_t)block[i*4+1] << 16) |
                     ((uint32_t)block[i*4+2] << 8) | ((uint32_t)block[i*4+3]);
        out16[i] = w;
    }
}

int main(int argc, const char** argv) {
    @autoreleasepool {
        // Defaults
        uint32_t num = 2000000;
        uint32_t batch = 1<<20; // 1,048,576
        uint32_t msglen = 8;
        uint32_t inner = 1;
        uint32_t iters = 0; // candidates per thread (mask stride); 0 means disabled
        bool on_gpu_gen = true;
        std::string mask_alpha = "abcdefghijklmnopqrstuvwxyz0123456789";
        std::string target_hex;

        for (int i = 1; i < argc; ++i) {
            std::string a(argv[i]);
            auto getv = [&](uint32_t& dst){ if (i+1<argc){ dst = (uint32_t)strtoul(argv[++i], nullptr, 10);} };
            if (a == std::string("--num")) getv(num);
            else if (a == std::string("--batch")) getv(batch);
            else if (a == std::string("--msglen")) getv(msglen);
            else if (a == std::string("--inner")) getv(inner);
            else if (a == std::string("--cpu-pack")) { on_gpu_gen = false; }
            else if (a == std::string("--mask-alpha") && i+1<argc) { mask_alpha.assign(argv[++i]); }
            else if (a == std::string("--iters") && i+1<argc) { iters = (uint32_t)strtoul(argv[++i], nullptr, 10); }
            else if (a == std::string("--target-hex") && i+1<argc) { target_hex.assign(argv[++i]); }
        }

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { fprintf(stderr, "No Metal device found\n"); return 2; }
        NSError* error = nil;
        // Compile from source at runtime to avoid toolchain dependency
        NSString* exePath = [[NSString alloc] initWithUTF8String:argv[0]];
        NSString* exeDir = [exePath stringByDeletingLastPathComponent];
        NSString* srcPath = [exeDir stringByAppendingPathComponent:@"sha256.metal"];
        if (![[NSFileManager defaultManager] fileExistsAtPath:srcPath]) {
            // Try metal/sha256.metal relative to project root when running from build/
            srcPath = [[[exeDir stringByDeletingLastPathComponent] stringByAppendingPathComponent:@"sha256.metal"] copy];
        }
        if (![[NSFileManager defaultManager] fileExistsAtPath:srcPath]) {
            fprintf(stderr, "Could not locate sha256.metal next to %s\n", argv[0]);
            return 2;
        }
        NSString* source = [NSString stringWithContentsOfFile:srcPath encoding:NSUTF8StringEncoding error:&error];
        if (!source || error) { fprintf(stderr, "Failed to read metal source: %s\n", error.localizedDescription.UTF8String); return 2; }
        MTLCompileOptions* opts = [MTLCompileOptions new];
        id<MTLLibrary> lib = [device newLibraryWithSource:source options:opts error:&error];
        if (!lib || error) { fprintf(stderr, "Failed to compile metal source: %s\n", error.localizedDescription.UTF8String); return 2; }
        bool use_match = on_gpu_gen && !target_hex.empty();
        bool use_stride = on_gpu_gen && !use_match && iters > 0;
        bool use_mask8 = on_gpu_gen && !use_match && !use_stride && msglen == 8;
        NSString* fnName = nil;
        if (use_match) fnName = @"sha256_mask_match";
        else if (use_stride) fnName = @"sha256_mask_stride";
        else if (use_mask8) fnName = @"sha256_mask8";
        else if (on_gpu_gen) fnName = @"sha256_mask";
        else fnName = @"sha256_words16_inner";
        id<MTLFunction> fn = [lib newFunctionWithName:fnName];
        if (!fn) { fprintf(stderr, "Kernel not found in metallib\n"); return 2; }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&error];
        if (!pso || error) { fprintf(stderr, "Failed to create pipeline: %s\n", error.localizedDescription.UTF8String); return 2; }
        id<MTLCommandQueue> queue = [device newCommandQueue];

        // Prepare host input buffer
        // Buffers and inputs depending on mode
        std::vector<uint32_t> hostWords; 
        std::vector<uint32_t> hostOut;
        id<MTLBuffer> inBuf = nil, outBuf = nil;
        id<MTLBuffer> alphBuf = nil, matchBuf = nil, sinkBuf = nil, targetBuf = nil, foundIdxBuf = nil;
        uint32_t base = (uint32_t)mask_alpha.size();
        if (!on_gpu_gen) {
            hostWords.resize((size_t)batch * 16);
            hostOut.resize((size_t)batch * 8);
            inBuf = [device newBufferWithLength:(NSUInteger)hostWords.size()*sizeof(uint32_t) options:MTLResourceStorageModeShared];
            outBuf = [device newBufferWithLength:(NSUInteger)hostOut.size()*sizeof(uint32_t) options:MTLResourceStorageModeShared];
        } else {
            alphBuf = [device newBufferWithLength:(NSUInteger)base options:MTLResourceStorageModeShared];
            memcpy([alphBuf contents], mask_alpha.data(), base);
            [alphBuf didModifyRange:NSMakeRange(0, base)];
            uint32_t zero = 0;
            matchBuf = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            memcpy([matchBuf contents], &zero, sizeof(uint32_t));
            sinkBuf = [device newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
            memcpy([sinkBuf contents], &zero, sizeof(uint32_t));
            if (!target_hex.empty()) {
                // Parse 64-char hex to 8 uint32 big-endian words
                if (target_hex.size() != 64) {
                    fprintf(stderr, "target hex must be 64 hex chars for SHA-256\n");
                    return 2;
                }
                auto hex2nib = [](char c)->int{ if('0'<=c&&c<='9') return c-'0'; if('a'<=c&&c<='f') return c-'a'+10; if('A'<=c&&c<='F') return c-'A'+10; return -1; };
                uint32_t tgt[8];
                for (int i = 0; i < 8; ++i) {
                    uint32_t w = 0;
                    for (int j = 0; j < 8; ++j) {
                        int nib = hex2nib(target_hex[i*8 + j]);
                        if (nib < 0) { fprintf(stderr, "invalid hex in target\n"); return 2; }
                        w = (w << 4) | (uint32_t)nib;
                    }
                    tgt[i] = w;
                }
                targetBuf = [device newBufferWithBytes:&tgt[0] length:8*sizeof(uint32_t) options:MTLResourceStorageModeShared];
                foundIdxBuf = [device newBufferWithLength:sizeof(unsigned long long) options:MTLResourceStorageModeShared];
                unsigned long long neg1 = ~0ull; memcpy([foundIdxBuf contents], &neg1, sizeof(neg1));
            }
        }

        uint64_t total = 0;
        auto t0 = std::chrono::high_resolution_clock::now();
        while (total < num) {
            uint32_t nnow = (uint32_t)std::min<uint64_t>(batch, num - total);
            // Fill only needed
            if (nnow != batch) {
                // still fill full batch; kernel ignores extra? We'll just dispatch nnow threads
            }
            if (!on_gpu_gen) {
                // CPU RNG + packing
                std::mt19937 rng(0);
                const char* alphabet = mask_alpha.c_str();
                const size_t alphaN = mask_alpha.size();
                std::vector<uint8_t> msg(msglen);
                for (uint32_t i = 0; i < nnow; ++i) {
                    for (uint32_t j = 0; j < msglen; ++j) {
                        msg[j] = (uint8_t)alphabet[rng() % alphaN];
                    }
                    pack_single_block_words(msg.data(), msglen, &hostWords[(size_t)i*16]);
                }
                // Upload to shared buffer
                memcpy([inBuf contents], hostWords.data(), (size_t)nnow*16*sizeof(uint32_t));
                [inBuf didModifyRange:NSMakeRange(0, (size_t)nnow*16*sizeof(uint32_t))];
            }

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            if (!on_gpu_gen) {
                [enc setBuffer:inBuf offset:0 atIndex:0];
                [enc setBuffer:outBuf offset:0 atIndex:1];
                // Scalars passed via small constant buffers
                id<MTLBuffer> nBuf = [device newBufferWithBytes:&nnow length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> innerBuf = [device newBufferWithBytes:&inner length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                [enc setBuffer:nBuf offset:0 atIndex:2];
                [enc setBuffer:innerBuf offset:0 atIndex:3];
            } else if (use_stride) {
                // alphabet, base, msglen, start_index, N, iters, match_count, sink
                [enc setBuffer:alphBuf offset:0 atIndex:0];
                id<MTLBuffer> baseBuf = [device newBufferWithBytes:&base length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> msglenBuf = [device newBufferWithBytes:&msglen length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                unsigned long long start_idx = (unsigned long long)total;
                id<MTLBuffer> startBuf = [device newBufferWithBytes:&start_idx length:sizeof(unsigned long long) options:MTLResourceStorageModeShared];
                id<MTLBuffer> nBuf = [device newBufferWithBytes:&nnow length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> itersBuf = [device newBufferWithBytes:&iters length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                [enc setBuffer:baseBuf offset:0 atIndex:1];
                [enc setBuffer:msglenBuf offset:0 atIndex:2];
                [enc setBuffer:startBuf offset:0 atIndex:3];
                [enc setBuffer:nBuf offset:0 atIndex:4];
                [enc setBuffer:itersBuf offset:0 atIndex:5];
                [enc setBuffer:matchBuf offset:0 atIndex:6];
                [enc setBuffer:sinkBuf offset:0 atIndex:7];
            } else if (use_mask8) {
                // alphabet, base, start_index, N, inner, sink
                [enc setBuffer:alphBuf offset:0 atIndex:0];
                id<MTLBuffer> baseBuf = [device newBufferWithBytes:&base length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                unsigned long long start_idx = (unsigned long long)total;
                id<MTLBuffer> startBuf = [device newBufferWithBytes:&start_idx length:sizeof(unsigned long long) options:MTLResourceStorageModeShared];
                id<MTLBuffer> nBuf = [device newBufferWithBytes:&nnow length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> innerBuf = [device newBufferWithBytes:&inner length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                [enc setBuffer:baseBuf offset:0 atIndex:1];
                [enc setBuffer:startBuf offset:0 atIndex:2];
                [enc setBuffer:nBuf offset:0 atIndex:3];
                [enc setBuffer:innerBuf offset:0 atIndex:4];
                [enc setBuffer:sinkBuf offset:0 atIndex:5];
            } else if (!use_match) {
                // alphabet, base, msglen, start_index, N, inner, match_count, sink
                [enc setBuffer:alphBuf offset:0 atIndex:0];
                id<MTLBuffer> baseBuf = [device newBufferWithBytes:&base length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> msglenBuf = [device newBufferWithBytes:&msglen length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                unsigned long long start_idx = (unsigned long long)total;
                id<MTLBuffer> startBuf = [device newBufferWithBytes:&start_idx length:sizeof(unsigned long long) options:MTLResourceStorageModeShared];
                id<MTLBuffer> nBuf = [device newBufferWithBytes:&nnow length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> innerBuf = [device newBufferWithBytes:&inner length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                [enc setBuffer:baseBuf offset:0 atIndex:1];
                [enc setBuffer:msglenBuf offset:0 atIndex:2];
                [enc setBuffer:startBuf offset:0 atIndex:3];
                [enc setBuffer:nBuf offset:0 atIndex:4];
                [enc setBuffer:innerBuf offset:0 atIndex:5];
                [enc setBuffer:matchBuf offset:0 atIndex:6];
                [enc setBuffer:sinkBuf offset:0 atIndex:7];
            } else {
                // match kernel: alphabet, base, msglen, start_index, N, target8, match_count, found_idx, sink
                [enc setBuffer:alphBuf offset:0 atIndex:0];
                id<MTLBuffer> baseBuf = [device newBufferWithBytes:&base length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                id<MTLBuffer> msglenBuf = [device newBufferWithBytes:&msglen length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                unsigned long long start_idx = (unsigned long long)total;
                id<MTLBuffer> startBuf = [device newBufferWithBytes:&start_idx length:sizeof(unsigned long long) options:MTLResourceStorageModeShared];
                id<MTLBuffer> nBuf = [device newBufferWithBytes:&nnow length:sizeof(uint32_t) options:MTLResourceStorageModeShared];
                [enc setBuffer:baseBuf offset:0 atIndex:1];
                [enc setBuffer:msglenBuf offset:0 atIndex:2];
                [enc setBuffer:startBuf offset:0 atIndex:3];
                [enc setBuffer:nBuf offset:0 atIndex:4];
                [enc setBuffer:targetBuf offset:0 atIndex:5];
                [enc setBuffer:matchBuf offset:0 atIndex:6];
                [enc setBuffer:foundIdxBuf offset:0 atIndex:7];
                [enc setBuffer:sinkBuf offset:0 atIndex:8];
            }

            // Threadgroup sizing
            NSUInteger w = pso.threadExecutionWidth; // SIMD group width
            NSUInteger tgSize = w * 8; // heuristic
            MTLSize threadsPerTG = MTLSizeMake(tgSize, 1, 1);
            MTLSize grid = MTLSizeMake(nnow, 1, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:threadsPerTG];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];

            total += nnow;
        }
        auto t1 = std::chrono::high_resolution_clock::now();
        double secs = std::chrono::duration<double>(t1 - t0).count();
        uint32_t eff_inner = use_match ? 1u : inner;
        // In stride mode, eff_inner doesn't apply; candidates per thread = iters
        double hps = (double)num * (double)eff_inner / secs;

        printf("device=%s\n", device.name.UTF8String);
        printf("algo=sha256 (metal%s%s%s) num=%u batch=%u msglen=%u inner=%u iters=%u time=%.3fs speed=%.0f H/s\n",
               on_gpu_gen ? "+mask" : "",
               use_match ? "+match" : "",
               use_stride ? "+stride" : "",
               num, batch, msglen, inner, iters, secs, hps);
        if (use_match) {
            uint32_t mc = *(uint32_t*)[matchBuf contents];
            unsigned long long fidx = *(unsigned long long*)[foundIdxBuf contents];
            printf("matches=%u first_index=%llu\n", mc, fidx);
        }
        return 0;
    }
}
