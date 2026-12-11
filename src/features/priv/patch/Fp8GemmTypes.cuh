// Expects F8 = cutlass::float_e4m3_t and H = cutlass::half_t in the enclosing anonymous namespace.

template<typename T>
struct GeluScaleV2
{
    struct Arguments
    {
        float outputInverse = 1.0f;
        float limit         = 448.0f;
        int   fast          = 0;
    };

    CUTLASS_HOST_DEVICE T operator()(T const &x, Arguments const &args) const
    {
        T activated;
        if (args.fast)
        {
            const float fx = float(x);
            const float u  = 0.7978845608f * (fx + 0.044715f * fx * fx * fx);
            float       t;
#if defined(__CUDA_ARCH__)
            asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(u));
#else
            t = tanhf(u);
#endif
            activated = T(0.5f * fx * (1.0f + t));
        }
        else
        {
            activated = cutlass::epilogue::thread::GELU<T>()(x);
        }
        auto v = activated * T(args.outputInverse);
        return v > T(args.limit) ? T(args.limit) : v < T(-args.limit) ? T(-args.limit) : v;
    }
};

template<typename T, int N>
struct GeluScaleV2<cutlass::Array<T, N>>
{
    using Arguments = typename GeluScaleV2<T>::Arguments;

    CUTLASS_HOST_DEVICE cutlass::Array<T, N> operator()(cutlass::Array<T, N> const &x, Arguments const &args) const
    {
        cutlass::Array<T, N> r;
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < N; ++i) r[i] = GeluScaleV2<T>()(x[i], args);
        return r;
    }
};

struct Round8Horizontal : cutlass::gemm::threadblock::GemmHorizontalThreadblockSwizzle
{
    CUTLASS_DEVICE static cutlass::gemm::GemmCoord get_tile_offset(int)
    {
        return {int(blockIdx.y), int(blockIdx.x), int(blockIdx.z)};
    }
};

template<int Sw>
using Round8Raster = typename std::conditional<
    Sw == 0, Round8Horizontal, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<(Sw ? Sw : 1)>>::type;

template<typename Acc, int BM, int BN, int BK, int WM, int WN, int Stages = 3, int Vec = 8, int Swizzle = 1,
         template<typename> class Act = GeluScaleV2>
using GemmGeluFp8 = cutlass::gemm::device::Gemm<
    F8, cutlass::layout::RowMajor, F8, cutlass::layout::ColumnMajor, F8, cutlass::layout::RowMajor, Acc,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm89, cutlass::gemm::GemmShape<BM, BN, BK>,
    cutlass::gemm::GemmShape<WM, WN, BK>, cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::epilogue::thread::LinearCombinationGeneric<Act, F8, Vec, Acc, float>, Round8Raster<Swizzle>, Stages, 16,
    16, false, cutlass::arch::OpMultiplyAddFastAccum>;

template<typename Acc, int BM, int BN, int BK, int WM, int WN, int Stages = 3, int Swizzle = 1>
using GemmHalf = cutlass::gemm::device::Gemm<
    F8, cutlass::layout::RowMajor, F8, cutlass::layout::ColumnMajor, H, cutlass::layout::RowMajor, Acc,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm89, cutlass::gemm::GemmShape<BM, BN, BK>,
    cutlass::gemm::GemmShape<WM, WN, BK>, cutlass::gemm::GemmShape<16, 8, 32>,
    cutlass::epilogue::thread::LinearCombination<H, 8, Acc, float>, Round8Raster<Swizzle>, Stages, 16, 16, false,
    cutlass::arch::OpMultiplyAddFastAccum>;
