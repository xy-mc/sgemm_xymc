#include <cstdlib>
#include <cstdio>
#include <cassert>

#include <thrust/host_vector.h>
#include <thrust/device_vector.h>

#include "cute/tensor.hpp"

#include "cutlass/util/print_error.hpp"
#include "cutlass/util/GPU_Clock.hpp"
#include "cutlass/util/helper_cuda.hpp"

#include "../include/sgemm_common.h"

#ifndef DEBUG_MASK
#define DEBUG_MASK 0
#endif

template <class ElementA,
          class ElementB,
          class SmemLayoutA,
          class SmemLayoutB>
struct SharedStorage
{
  cute::ArrayEngine<ElementA, cute::cosize_v<SmemLayoutA>> A;
  cute::ArrayEngine<ElementB, cute::cosize_v<SmemLayoutB>> B;
};

template <class ProblemShape, class CtaTiler,
          class TA, class AStride, class ASmemLayout, class TiledCopyA, class S2RAtomA,
          class TB, class BStride, class BSmemLayout, class TiledCopyB, class S2RAtomB,
          class TC, class CStride, class CSmemLayout, class TiledMma,
          class Alpha, class Beta>
__global__ static
__launch_bounds__(decltype(size(TiledMma{}))::value)
void
gemm_device(ProblemShape shape_MNK, CtaTiler cta_tiler,
            float const* A, AStride dA, ASmemLayout sA_layout, TiledCopyA copy_a, S2RAtomA s2r_atom_a,
            float const* B, BStride dB, BSmemLayout sB_layout, TiledCopyB copy_b, S2RAtomB s2r_atom_b,
            float      * C, CStride dC, CSmemLayout          , TiledMma mma,
            float alpha, float beta)
{
    using namespace cute;

    // Preconditions
    CUTE_STATIC_ASSERT_V(rank(shape_MNK) == Int<3>{});                   // (M, N, K)
    CUTE_STATIC_ASSERT_V(rank(cta_tiler) == Int<3>{});                   // (BLK_M, BLK_N, BLK_K)

    CUTE_STATIC_ASSERT_V(size(copy_a) == size(mma));                     // NumThreads
    CUTE_STATIC_ASSERT_V(size(copy_b) == size(mma));                     // NumThreads

    static_assert(is_static<ASmemLayout>::value);
    static_assert(is_static<BSmemLayout>::value);
    static_assert(is_static<CSmemLayout>::value);

    CUTE_STATIC_ASSERT_V(size<0>(ASmemLayout{}) == size<0>(cta_tiler));  // BLK_M
    CUTE_STATIC_ASSERT_V(size<0>(CSmemLayout{}) == size<0>(cta_tiler));  // BLK_M
    CUTE_STATIC_ASSERT_V(size<0>(BSmemLayout{}) == size<2>(cta_tiler));  // BLK_K
    CUTE_STATIC_ASSERT_V(size<1>(CSmemLayout{}) == size<1>(cta_tiler));  // BLK_N
    CUTE_STATIC_ASSERT_V(size<1>(ASmemLayout{}) == size<2>(cta_tiler));  // BLK_K
    CUTE_STATIC_ASSERT_V(size<1>(BSmemLayout{}) == size<1>(cta_tiler));  // BLK_N

    CUTE_STATIC_ASSERT_V(congruent(select<0,2>(shape_MNK), dA));         // dA strides for shape MK
    CUTE_STATIC_ASSERT_V(congruent(select<1,2>(shape_MNK), dB));         // dB strides for shape NK
    CUTE_STATIC_ASSERT_V(congruent(select<0,1>(shape_MNK), dC));         // dC strides for shape MN

    //
    // Full and Tiled Tensors
    //

    // Represent the full tensors
    Tensor mA = make_tensor(make_gmem_ptr(A), select<0,2>(shape_MNK), dA); // (M,K)
    Tensor mB = make_tensor(make_gmem_ptr(B), make_shape(get<2>(shape_MNK), get<1>(shape_MNK)), dB); // (K,N)
    
    Tensor mC = make_tensor(make_gmem_ptr(C), select<0,1>(shape_MNK), dC); // (M,N)

    // Get the appropriate blocks for this thread block
    auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);              

    Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, X,_1>{});  // (BLK_M,BLK_K,k)
    Tensor gB = local_tile(mB, make_shape(get<0>(cta_tiler), get<2>(cta_tiler), get<1>(cta_tiler)), make_coord(blockIdx.x, _, blockIdx.y), Step< X,_1,_1>{});  // (BLK_K,BLK_N,k)
    Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1,_1, X>{});  // (BLK_M,BLK_N)

    // Shared memory buffers
    extern __shared__ char shared_memory[];
    using SharedStorage = SharedStorage<TA, TB, ASmemLayout, BSmemLayout>;
    SharedStorage& smem = *reinterpret_cast<SharedStorage*>(shared_memory);
    Tensor sA = make_tensor(make_smem_ptr(smem.A.begin()), sA_layout);   // (BLK_M,BLK_K,PIPE)
    Tensor sB = make_tensor(make_smem_ptr(smem.B.begin()), sB_layout);   // (BLK_K,BLK_N,PIPE)

    //
    // Partition the copying of A and B tiles across the threads
    //

    ThrCopy thr_copy_a = copy_a.get_slice(threadIdx.x);
    Tensor tAgA = thr_copy_a.partition_S(gA);                            // (CPY,CPY_M,CPY_K,k)
    Tensor tAsA = thr_copy_a.partition_D(sA);                            // (CPY,CPY_M,CPY_K,PIPE)

    ThrCopy thr_copy_b = copy_b.get_slice(threadIdx.x);
    Tensor tBgB = thr_copy_b.partition_S(gB);                            // (CPY,CPY_N,CPY_K,k)
    Tensor tBsB = thr_copy_b.partition_D(sB);                            // (CPY,CPY_N,CPY_K,PIPE)

    #if DEBUG_MASK 
    if (thread(255)) {
        print("gA: "); print(gA); print("\n");
        print("gB: "); print(gB); print("\n");
        print("sA: "); print(sA); print("\n");
        print("sB: "); print(sB); print("\n");
        print("copy_a: "); print(copy_a); print("\n");
        print("thr_copy_a: "); print(thr_copy_a); print("\n");
        print("tAgA: "); print(tAgA); print("\n");
        print("tAsA: "); print(tAsA); print("\n");
        print("copy_b: "); print(copy_b); print("\n");
        print("thr_copy_b: "); print(thr_copy_b); print("\n");
        print("tBgB: "); print(tBgB); print("\n");
        print("tBsB: "); print(tBsB); print("\n");
    }
    #endif

    CUTE_STATIC_ASSERT_V(size<1>(tAgA) == size<1>(tAsA));                // CPY_M
    CUTE_STATIC_ASSERT_V(size<2>(tAgA) == size<2>(tAsA));                // CPY_K
    CUTE_STATIC_ASSERT_V(size<1>(tBgB) == size<1>(tBsB));                // CPY_N
    CUTE_STATIC_ASSERT_V(size<2>(tBgB) == size<2>(tBsB));                // CPY_K

    //
    // PREFETCH
    //

    auto K_PIPE_MAX = size<3>(tAsA); 

    // Total count of tiles
    int k_tile_count = size<3>(tAgA);
    // Current tile index in gmem to read from
    int k_tile_next = 0;
    
    // auto smem_base = make_smem_ptr<TA>(smem.A.begin()).get();

    // int warp_id = threadIdx.x / 32;
    // if (block0() && warp_id == 0) {
    //     // 当前要拷的切片
    //     auto GA = tAgA(_,_,_,0);        // (CPY, CPY_M, CPY_K)
    //     auto SA = tAsA(_,_,_,0);    // (CPY, CPY_M, CPY_K)

    //     // 只演示 CPY 这条维（每线程4个值），MM,KK 都是 0
    //     for (int c = 0; c < size<0>(GA); ++c) {
    //         // 线性下标（以元素为单位）
    //         auto g_idx = GA.layout()(make_coord(c,0,0));
    //         auto s_idx = SA.layout()(make_coord(c,0,0));

    //         // 元素粒度做指针运算，更简洁
    //         auto g_ptr = static_cast<void const*>(GA.data().get() + g_idx);   // const float*
    //         auto s_ptr = static_cast<void*>(const_cast<TA*>(SA.data().get()) + s_idx); // float*
    //         // bank = (addr/4) % 32（32b 元素）
    //         auto s_elem = SA.data().get() + s_idx;

    //         // 按 32b 字为单位计算 bank
    //         uintptr_t words = (reinterpret_cast<uintptr_t>(s_elem) - reinterpret_cast<uintptr_t>(smem_base)) >> 2;
    //         int bank = words & 31;

    //         printf("tid=%d CPY=%d gmem=%p s_idx=%d smem=%p bank=%d\n",
    //             threadIdx.x, c, g_ptr, s_idx, s_ptr, bank);
    //     }
    // }

    // Start async loads for all pipes but the last
    CUTE_UNROLL
    for (int k_pipe = 0; k_pipe < K_PIPE_MAX-1; ++k_pipe) {
        copy(copy_a, tAgA(_,_,_,k_tile_next), tAsA(_,_,_,k_pipe));
        copy(copy_b, tBgB(_,_,_,k_tile_next), tBsB(_,_,_,k_pipe));
        cp_async_fence();
        --k_tile_count;
        if (k_tile_count > 0) { ++k_tile_next; }
    }

    // Define A/B partitioning and C accumulators
    
    auto sB_T = make_tensor(
        sB.data(),
        make_layout(
          make_shape(size<1>(sB), size<0>(sB), size<2>(sB)),
          make_stride(stride<1>(sB), stride<0>(sB), stride<2>(sB))
        )
    );

    ThrMMA thr_mma = mma.get_slice(threadIdx.x);
    Tensor tCgC = thr_mma.partition_C(gC);                               // (MMA,MMA_M,MMA_N)

    // Allocate registers for pipelining
    Tensor tCrA = thr_mma.partition_fragment_A(sA(_,_,0));               // (MMA,MMA_M,MMA_K)
    Tensor tCrB = thr_mma.partition_fragment_B(sB_T(_,_,0));             // (MMA,MMA_N,MMA_K)

    // Allocate the accumulators -- same size as the projected data
    Tensor tCrC = thr_mma.make_fragment_C(tCgC);                         // (MMA,MMA_M,MMA_N)

    #if DEBUG_MASK 
    if (thread0()) {
        print("mma: "); print(mma); print("\n");
        print("thr_mma: "); print(thr_mma); print("\n");
        print("tCgC: "); print(tCgC); print("\n");
        print("tCrA: "); print(tCrA); print("\n");
        print("tCrB: "); print(tCrB); print("\n");
        print("tCrC: "); print(tCrC); print("\n");
    }
    #endif

    CUTE_STATIC_ASSERT_V((shape(tCrC) == take<0,3>(shape(tCgC))));     // (MMA,MMA_M,MMA_N)
    CUTE_STATIC_ASSERT_V((size<1>(tCgC) == size<1>(tCrA)));              // MMA_M
    CUTE_STATIC_ASSERT_V((size<2>(tCgC) == size<1>(tCrB)));              // MMA_N

    // Clear the accumulators
    clear(tCrC);

    //
    // Copy Atom retiling
    //

    TiledCopy s2r_copy_a = make_tiled_copy_A(s2r_atom_a, mma);
    ThrCopy   s2r_thr_copy_a = s2r_copy_a.get_slice(threadIdx.x);
    Tensor tXsA = s2r_thr_copy_a.partition_S(sA);                        // (CPY,MMA_M,MMA_K,PIPE)
    Tensor tXrA = s2r_thr_copy_a.retile_D(tCrA);                         // (CPY,MMA_M,MMA_K)

    TiledCopy s2r_copy_b = make_tiled_copy_B(s2r_atom_b, mma);
    ThrCopy   s2r_thr_copy_b = s2r_copy_b.get_slice(threadIdx.x);
    Tensor tXsB = s2r_thr_copy_b.partition_S(sB_T);                        // (CPY,MMA_N,MMA_K,PIPE)
    Tensor tXrB = s2r_thr_copy_b.retile_D(tCrB);                         // (CPY,MMA_N,MMA_K)

    #if DEBUG_MASK 
    if (thread0()) {
        print("s2r_copy_a: "); print(s2r_copy_a); print("\n");
        print("s2r_thr_copy_a: "); print(s2r_thr_copy_a); print("\n");
        print("tXsA: "); print(tXsA); print("\n");
        print("tXrA: "); print(tXrA); print("\n");
        print("s2r_copy_b: "); print(s2r_copy_b); print("\n");
        print("s2r_thr_copy_b: "); print(s2r_thr_copy_b); print("\n");
        print("tXsB: "); print(tXsB); print("\n");
        print("tXrB: "); print(tXrB); print("\n");
    }
    #endif
    // Current pipe index in smem to read from
    int smem_pipe_read  = 0;
    // Current pipe index in smem to write to
    int smem_pipe_write = K_PIPE_MAX-1;

    // Pipe slice
    Tensor tXsA_p = tXsA(_,_,_,smem_pipe_read);
    Tensor tXsB_p = tXsB(_,_,_,smem_pipe_read);

    #if DEBUG_MASK 
    if (thread0()) {
        print("tXsA_p: "); print(tXsA_p); print("\n");
        print("tXsB_p: "); print(tXsB_p); print("\n");
    }
    #endif

    // Size of the register pipeline
    auto K_BLOCK_MAX = size<2>(tCrA);

    // PREFETCH register pipeline
    if (K_BLOCK_MAX > 1) {
        // Wait until our first prefetched tile is loaded in
        cp_async_wait<K_PIPE_MAX-2>();
        __syncthreads();

        // Prefetch the first rmem from the first k-tile
        copy(s2r_atom_a, tXsA_p(_,_,Int<0>{}), tXrA(_,_,Int<0>{}));
        copy(s2r_atom_b, tXsB_p(_,_,Int<0>{}), tXrB(_,_,Int<0>{}));
    }

    //
    // PIPELINED MAIN LOOP
    // TUTORIAL: Example of a gemm loop that pipelines shared memory using SM80's cp.async instructions
    //           and explicit pipelines in shared memory.
    //   Data is read from global(k_tile_next) to shared(smem_pipe_write).
    //   Data is read from shared(smem_pipe_read) to registers(k_block_next).
    //   Data is computed on registers(b_block).
    //
    //   This allows all copies and compute to overlap:
    //     Copy from gmem->smem can overlap with copies from smem->rmem and compute on rmem.
    //     Copy from smem->rmem can overlap with compute on rmem.
    //

    CUTE_NO_UNROLL
    while (k_tile_count > -(K_PIPE_MAX-1))
    {
        CUTE_UNROLL
        for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block)
        {
            if (k_block == K_BLOCK_MAX - 1)
            {
                // Slice the smem_pipe_read smem
                tXsA_p = tXsA(_,_,_,smem_pipe_read);
                tXsB_p = tXsB(_,_,_,smem_pipe_read);

                // Commit the smem for smem_pipe_read
                cp_async_wait<K_PIPE_MAX-2>();
                __syncthreads();
            }

            // Load A, B shmem->regs for k_block+1
            auto k_block_next = (k_block + Int<1>{}) % K_BLOCK_MAX;      // static
            copy(s2r_atom_a, tXsA_p(_,_,k_block_next), tXrA(_,_,k_block_next));
            copy(s2r_atom_b, tXsB_p(_,_,k_block_next), tXrB(_,_,k_block_next));
            // Copy gmem to smem before computing gemm on each k-pipe
            if (k_block == 0)
            {
                copy(copy_a, tAgA(_,_,_,k_tile_next), tAsA(_,_,_,smem_pipe_write));
                copy(copy_b, tBgB(_,_,_,k_tile_next), tBsB(_,_,_,smem_pipe_write));
                cp_async_fence();

                // Advance the gmem tile
                --k_tile_count;
                if (k_tile_count > 0) { ++k_tile_next; }

                // Advance the smem pipe
                smem_pipe_write = smem_pipe_read;
                smem_pipe_read = (smem_pipe_read == K_PIPE_MAX-1) ? 0 : smem_pipe_read+1;
            }
            // Thread-level register gemm for k_block
            gemm(mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
        }

    }

    //
    // Epilogue
    //

    axpby(alpha, tCrC, beta, tCgC);
}

void sgemm_v16_cutlass_cute(float* C, const float* A, const float* B, const MatrixDims& dims) {

    using namespace cute;

    using TA = cutlass::tfloat32_t;
    using TB = cutlass::tfloat32_t;
    using TC = float;
    using TI = cutlass::tfloat32_t;

    TI alpha = static_cast<TI>(1.0f);
    TI beta = static_cast<TI>(0.0f);

    auto M = int(dims.M);
    auto N = int(dims.N);
    auto K = int(dims.K);

    auto prob_shape = make_shape(M, N, K);

    auto dA = make_stride(K, Int<1>{});                      // (dM, dK)
    auto dB = make_stride(N, Int<1>{});                      // (dK, dN)
    auto dC = make_stride(N, Int<1>{});                      // (dM, dN)

    auto bM = Int<128>{};
    auto bN = Int<128>{};
    auto bK = Int< 8>{};

    auto cta_tiler = make_shape(bM, bN, bK);

    auto bP = Int<4>{};

    auto swizzle_atom_A = composition(Swizzle<3,2,3>{}, Layout<Shape <_16, _8>, Stride<_8, _1>>{});
    // auto swizzle_atom_B = composition(Swizzle<3,0,3>{}, Layout<Shape <_8, _16>, Stride<_16, _1>>{});
    // print_layout(swizzle_atom_A);
    
    auto sA = tile_to_shape(swizzle_atom_A, make_shape(bM, bK, bP));
    // auto sB = tile_to_shape(swizzle_atom_B, make_shape(bK, bN, bP));

    // auto sA = make_layout(make_shape(bM, bK, bP),make_stride(bK, Int<1>{}, Int<bM * bK>{}));
    auto sB = make_layout(make_shape(bK, bN, bP),make_stride(bN, Int<1>{}, Int<bK * bN>{}));

    auto sC = make_layout(make_shape(bM, bN));


    TiledCopy copyA = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TA>{},
                                        Layout<Shape<_128,_2>,Stride<_2,_1>>{},  
                                        Layout<Shape< _1,_4>,Stride<_0,_1>>{});
    // TiledCopy copyA = make_tiled_copy(Copy_Atom<UniversalCopy<TA>, TA>{},
    //                                     Layout<Shape<_128,_2>,Stride<_2,_1>>{},  
    //                                     Layout<Shape< _1,_4>,Stride<_0,_1>>{});

    
    TiledCopy copyB = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TB>{},
                                        Layout<Shape<_8,_32>,Stride<_32,_1>>{},  
                                        Layout<Shape< _1,_4>,Stride<_0,_1>>{});
    // TiledCopy copyB = make_tiled_copy(Copy_Atom<UniversalCopy<TB>, TB>{},
    //                                     Layout<Shape<_8,_32>,Stride<_32,_1>>{},  
    //                                     Layout<Shape< _1,_4>,Stride<_0,_1>>{});
    
    
    // print_latex(copyA);
    // print_latex(copyB);

    TiledMMA mmaC = make_tiled_mma(SM80_16x8x8_F32TF32TF32F32_TN{},
                                    Layout<Shape<_2,_4>>{},    
                                    Tile<_128,_128,_8>{});      
    
    // print_latex(make_tiled_mma(cute::SM80_16x8x8_F32TF32TF32F32_TN{}));
    // print_latex(mmaC);
    // Copy_Atom<DefaultCopy, half_t> s2r_atom_A;
    // Copy_Atom<UniversalCopy<half_t>, half_t> s2r_atom_A;
    // Copy_Atom<SM75_U32x1_LDSM_N, half_t> s2r_atom_A;
    // Copy_Atom<SM75_U32x2_LDSM_N, half_t> s2r_atom_A;
    Copy_Atom<SM75_U32x4_LDSM_N, TA> s2r_atom_A;
    // Copy_Atom<UniversalCopy<TA>, TA> s2r_atom_A;
    // //Copy_Atom<DefaultCopy, half_t> s2r_atom_B;
    // //Copy_Atom<UniversalCopy<half_t>, half_t> s2r_atom_B;
    // //Copy_Atom<SM75_U32x1_LDSM_N, half_t> s2r_atom_B;  
    // Copy_Atom<SM75_U32x1_LDSM_N, TB> s2r_atom_B;
    Copy_Atom<UniversalCopy<TB>, TB> s2r_atom_B;
    
    cudaStream_t stream = 0;

    int smem_size = int(sizeof(SharedStorage<TA, TB, decltype(sA), decltype(sB)>));

    dim3 dimBlock(size(mmaC));
    dim3 dimGrid(size(ceil_div(M, bM)),
                size(ceil_div(N, bN)));

    auto kernel_fptr = gemm_device<
        decltype(prob_shape), decltype(cta_tiler),
        TA, decltype(dA), decltype(sA), decltype(copyA), decltype(s2r_atom_A),
        TB, decltype(dB), decltype(sB), decltype(copyB), decltype(s2r_atom_B),
        TC, decltype(dC), decltype(sC), decltype(mmaC),
        TI, TI>;

    // Set L1 to be SMEM only
    cudaFuncSetAttribute(
        kernel_fptr,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);

    cudaFuncSetAttribute(
        kernel_fptr,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);

    kernel_fptr<<<dimGrid, dimBlock, smem_size, stream>>>
        (prob_shape, cta_tiler,
        A, dA, sA, copyA, s2r_atom_A,
        B, dB, sB, copyB, s2r_atom_B,
        C, dC, sC, mmaC,
        alpha, beta);

}