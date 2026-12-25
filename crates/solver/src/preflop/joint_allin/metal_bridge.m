#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <stdint.h>
#import <string.h>

static id<MTLDevice> g_dev = nil;
static id<MTLComputePipelineState> g_pipe = nil;
static id<MTLCommandQueue> g_queue = nil;
static id<MTLBuffer> g_in_buf = nil;
static id<MTLBuffer> g_out_buf = nil;
static NSUInteger g_max_count = 0;
static NSUInteger g_max_words = 0;

int gtopen_joint_allin_metal_init(
    const char* source_utf8,
    NSUInteger max_count,
    NSUInteger max_words
) {
    @autoreleasepool {
        if (!source_utf8 || max_count == 0 || max_words == 0) {
            return 1;
        }
        g_dev = MTLCreateSystemDefaultDevice();
        if (!g_dev) {
            return 2;
        }
        NSString* src = [NSString stringWithUTF8String:source_utf8];
        if (!src) {
            g_dev = nil;
            return 3;
        }
        NSError* err = nil;
        id<MTLLibrary> lib = [g_dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) {
            g_dev = nil;
            return 4;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"gtopen_paired_allin"];
        if (!fn) {
            g_dev = nil;
            return 5;
        }
        g_pipe = [g_dev newComputePipelineStateWithFunction:fn error:&err];
        if (!g_pipe) {
            g_dev = nil;
            return 6;
        }
        g_queue = [g_dev newCommandQueue];
        g_in_buf = [g_dev newBufferWithLength:max_words * sizeof(uint32_t)
                                      options:MTLResourceStorageModeShared];
        g_out_buf = [g_dev newBufferWithLength:max_count * 4 * sizeof(uint32_t)
                                       options:MTLResourceStorageModeShared];
        if (!g_queue || !g_in_buf || !g_out_buf) {
            g_queue = nil;
            g_in_buf = nil;
            g_out_buf = nil;
            g_pipe = nil;
            g_dev = nil;
            return 7;
        }
        g_max_count = max_count;
        g_max_words = max_words;
        return 0;
    }
}

int gtopen_joint_allin_metal_run(
    const uint32_t* input_words,
    NSUInteger nwords,
    uint32_t* out_quads,
    NSUInteger count
) {
    @autoreleasepool {
        if (!g_pipe || !g_queue || !input_words || !out_quads) {
            return 1;
        }
        if (count == 0 || count > g_max_count || nwords == 0 || nwords > g_max_words) {
            return 2;
        }
        memcpy(g_in_buf.contents, input_words, nwords * sizeof(uint32_t));
        id<MTLCommandBuffer> cmd = [g_queue commandBuffer];
        if (!cmd) {
            return 3;
        }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) {
            return 4;
        }
        [enc setComputePipelineState:g_pipe];
        [enc setBuffer:g_in_buf offset:0 atIndex:0];
        [enc setBuffer:g_out_buf offset:0 atIndex:1];
        NSUInteger tg = g_pipe.maxTotalThreadsPerThreadgroup;
        if (tg > 128) {
            tg = 128;
        }
        if (tg == 0) {
            tg = 1;
        }
        NSUInteger groups = (count + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            return 5;
        }
        memcpy(out_quads, g_out_buf.contents, count * 4 * sizeof(uint32_t));
        return 0;
    }
}
