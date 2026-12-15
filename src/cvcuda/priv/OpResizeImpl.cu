#include "OpResizeImpl.hpp"

#include "saturate.cuh"
#include "type.cuh"

#include <inferrt/core/Exception.hpp>
#include <inferrt/cvcuda/OpResize.h>
#include <inferrt/util/CudaCheckError.hpp>
#include <opencv2/opencv.hpp>

namespace irt::cvcuda::priv {

// OpenCV的定点算术常量
static const int INTER_RESIZE_COEF_BITS    = 11;
static const int INTER_RESIZE_COEF_SCALE   = 1 << INTER_RESIZE_COEF_BITS;                       // 2048
static const int SHIFT                     = INTER_RESIZE_COEF_BITS * 2;                        // 22
static const int DELTA                     = 1 << (SHIFT - 1);                                  // 2097152
static const int INTER_RESIZE_COEF_SCALE_2 = INTER_RESIZE_COEF_SCALE * INTER_RESIZE_COEF_SCALE; // 4194304

/**
 * @brief Resize 区域坐标和插值系数计算 (bilinear/bicubic/lanczos)
 * 
 * @tparam CT2 插值小数部分计算类型 (如 float2, double2)
 * @param[in] dst_coord 目标像素中心坐标
 * @param[in] scale 缩放比例
 * @param[out] s 插值起始坐标
 * @param[out] f 插值小数部分
 */
template<typename CT2>
__device__ __forceinline__ void cal_interpolation(const int2 dst_coord, const double2 scale, int2 &s, CT2 &f)
{
    CT2 src_coord;
    src_coord.x = (dst_coord.x + 0.5) * scale.x - 0.5;
    src_coord.y = (dst_coord.y + 0.5) * scale.y - 0.5;

    if constexpr (std::is_same_v<CT2, double2>)
    {
        s.x = __double2int_rd(src_coord.x);
        s.y = __double2int_rd(src_coord.y);
    }
    else if constexpr (std::is_same_v<CT2, float2>)
    {
        s.x = __float2int_rd(src_coord.x);
        s.y = __float2int_rd(src_coord.y);
    }
    else
    {
        s.x = __double2int_rd(src_coord.x);
        s.y = __double2int_rd(src_coord.y);
    }

    f.x = src_coord.x - s.x;
    f.y = src_coord.y - s.y;
}

/**
 * @brief Resize Linear 区域坐标和插值系数计算
 * 
 * @tparam CT2 插值小数部分计算类型 (如 float2, double2)
 * @param[in] ssize 源图像尺寸
 * @param[in] dst_coord 目标像素中心坐标
 * @param[in] scale 缩放比例
 * @param[out] s 插值起始坐标
 * @param[out] f 插值小数部分
 * @param[out] s1 插值结束坐标
 */
template<typename CT2>
__device__ __forceinline__ void cal_bilinear_interpolation(const int2 ssize, const int2 dst_coord, const double2 scale,
                                                           int2 &s, CT2 &f, int2 &s1)
{
    cal_interpolation<CT2>(dst_coord, scale, s, f);

    if (s.x < 0)
    {
        s.x = 0;
        f.x = 0.0;
    }
    else if (s.x >= ssize.x - 1)
    {
        s.x = ssize.x - 1;
        f.x = 0.0;
    }

    if (s.y < 0)
    {
        s.y = 0;
        f.y = 0.0;
    }
    else if (s.y >= ssize.y - 1)
    {
        s.y = ssize.y - 1;
        f.y = 0.0;
    }

    s1.x = min(s.x + 1, ssize.x - 1);
    s1.y = min(s.y + 1, ssize.y - 1);
}

/**
 * @brief 双线性插值图像缩放
 * 
 * @tparam T 图像数据类型 (如 float, uint8_t)
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1,3,4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale X轴缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 * @note +0.5: 像素通常认为是一个 小方格，而不是一个点
 *      (dx, dy) 是像素的左上角坐标，(dx + 0.5, dy + 0.5) 是像素的中心坐标
 *      -0.5: 保证源图和目标图的像素中心对齐，避免锯齿
 */
template<typename T, typename CT, int CH>
__global__ void resize_bilinear_kernel(const T *src, T *dst, const double2 scale, const int2 ssize, const int sstride,
                                       const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N) // 越界
        return;
    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    int2 s;  // sx, sy
    int2 s1; // sx+1, sy+1

    using CT2 = make_vector2_t<CT>;
    CT2 f;

    cal_bilinear_interpolation<CT2>(ssize, dst_coord, scale, s, f, s1);

    using CT4 = make_vector4_t<CT>;
    CT4 w;

    // 双线性插值的四个权重: 左上、右上、左下、右下
    w.x = (1 - f.x) * (1 - f.y);
    w.y = f.x * (1 - f.y);
    w.z = (1 - f.x) * f.y;
    w.w = f.x * f.y;

    T *v1 = const_cast<T *>(src) + s.y * sstride + s.x * CH;
    T *v2 = const_cast<T *>(src) + s.y * sstride + s1.x * CH;
    T *v3 = const_cast<T *>(src) + s1.y * sstride + s.x * CH;
    T *v4 = const_cast<T *>(src) + s1.y * sstride + s1.x * CH;

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        CT v              = w.x * v1[i] + w.y * v2[i] + w.z * v3[i] + w.w * v4[i];
        dst[dst_base + i] = saturate_cast<T>(v);
    }
}

/**
 * @brief 双线性插值图像缩放, 定点计算版本, 对齐 OpenCV
 * 
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1,3,4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale X轴缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename CT, int CH>
__global__ void u8_resize_bilinear_kernel(const uint8_t *src, uint8_t *dst, const double2 scale, const int2 ssize,
                                          const int sstride, const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    int2 s;  // sx, sy
    int2 s1; // sx+1, sy+1

    using CT2 = make_vector2_t<CT>;
    CT2 f;

    cal_bilinear_interpolation<CT2>(ssize, dst_coord, scale, s, f, s1);

    // 定点插值系数: 将浮点小数部分量化为 11 位定点整数 (INTER_RESIZE_COEF_SCALE = 2048)
    short2 alpha;
    alpha.x = saturate_cast<short>((1.0f - f.x) * (float)INTER_RESIZE_COEF_SCALE); // 左权重
    alpha.y = INTER_RESIZE_COEF_SCALE - alpha.x;                                   // 右权重

    short2 beta;
    beta.x = saturate_cast<short>((1.0f - f.y) * (float)INTER_RESIZE_COEF_SCALE); // 上权重
    beta.y = INTER_RESIZE_COEF_SCALE - beta.x;                                    // 下权重

    // 获取源数据指针
    uint8_t *row0 = const_cast<uint8_t *>(src) + s.y * sstride;
    uint8_t *row1 = const_cast<uint8_t *>(src) + s1.y * sstride;

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        // 水平插值（模拟HResizeLinear的行为）
        // WT t0 = S0[sx]*a0 + S0[sx + cn]*a1;
        int2 hval;
        hval.x = row0[s.x * CH + i] * alpha.x + row0[s1.x * CH + i] * alpha.y;
        hval.y = row1[s.x * CH + i] * alpha.x + row1[s1.x * CH + i] * alpha.y;

        // 垂直插值 - 模拟VResizeLinear<uchar>的公式
        // dst[x] = uchar(( ((b0 * (S0[x] >> 4)) >> 16) + ((b1 * (S1[x] >> 4)) >> 16) + 2)>>2);
        int2 term;
        term.x     = (beta.x * (hval.x >> 4)) >> 16; // 第一项
        term.y     = (beta.y * (hval.y >> 4)) >> 16; // 第二项
        int result = (term.x + term.y + 2) >> 2;     // 加法、加2、右移2位

        // 使用与OpenCV完全相同的转换方式：直接uchar()转换
        dst[dst_base + i] = (uint8_t)result;
    }
}

/**
 * @brief 最近邻插值图像缩放
 * 
 * @tparam T 图像数据类型 (如 float, uint8_t)
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1,3,4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale X轴缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename T, typename CT, int CH>
__global__ void resize_nearest_kernel(const T *src, T *dst, const double2 scale, const int2 ssize, const int sstride,
                                      const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    using CT2 = make_vector2_t<CT>;
    CT2 src_coord;

    src_coord.x = dst_coord.x * scale.x;
    src_coord.y = dst_coord.y * scale.y;

    int2 s;
    if constexpr (std::is_same_v<CT2, double2>)
    {
        s.x = __double2int_rd(src_coord.x);
        s.y = __double2int_rd(src_coord.y);
    }
    else if constexpr (std::is_same_v<CT2, float2>)
    {
        s.x = __float2int_rd(src_coord.x);
        s.y = __float2int_rd(src_coord.y);
    }
    else
    {
        s.x = __double2int_rd(src_coord.x);
        s.y = __double2int_rd(src_coord.y);
    }

    s.x = max(0, min(s.x, ssize.x - 1));
    s.y = max(0, min(s.y, ssize.y - 1));

    const int src_base = s.y * sstride + s.x * CH;
    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;
#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        dst[dst_base + i] = src[src_base + i];
    }
}

/**
 * @brief 三次插值系数计算 (Keys cubic, A=-0.75, 与 OpenCV 一致)
 * 
 * @tparam CT 浮点计算类型 (float 或 double)
 * @param[in] x 小数部分 (0 <= x < 1)
 * @param[out] coeffs 4 个插值权重系数
 */
template<typename CT>
__device__ __forceinline__ void interpolateCubic(CT x, CT coeffs[4])
{
    const CT A = static_cast<CT>(-0.75); // Keys cubic 参数, OpenCV 默认值

    coeffs[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A; // x-1 位置的权重
    coeffs[1] = ((A + 2) * x - (A + 3)) * x * x + 1;                         // x   位置的权重
    coeffs[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;       // x+1 位置的权重
    coeffs[3] = static_cast<CT>(1) - coeffs[0] - coeffs[1] - coeffs[2];      // x+2 位置的权重 (由归一化条件推导)
}

/**
 * @brief 双三次插值图像缩放 (浮点版本)
 * 
 * @tparam T 图像数据类型 (如 float, uint8_t)
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1,3,4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename T, typename CT, int CH>
__global__ void resize_bicubic_kernel(const T *src, T *dst, const double2 scale, const int2 ssize, const int sstride,
                                      const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    int2 s; // 源图像中对应的整数坐标
    using CT2 = make_vector2_t<CT>;
    CT2 f; // 小数部分, 用于插值权重计算
    cal_interpolation<CT2>(dst_coord, scale, s, f);

    CT alpha[4], beta[4]; // x/y 方向的 4 个三次插值系数
    interpolateCubic<CT>(f.x, alpha);
    interpolateCubic<CT>(f.y, beta);

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        CT sum = 0;

#pragma unroll
        for (int j = 0; j < 4; ++j) // 遍历 y 方向 4 个采样点
        {
            int syj     = max(0, min(s.y + j - 1, ssize.y - 1)); // 边界裁剪
            CT  row_sum = 0;

#pragma unroll
            for (int i = 0; i < 4; ++i) // 遍历 x 方向 4 个采样点
            {
                int sxi = max(0, min(s.x + i - 1, ssize.x - 1)); // 边界裁剪
                row_sum += alpha[i] * src[syj * sstride + sxi * CH + ch];
            }

            sum += beta[j] * row_sum; // y 方向加权
        }

        dst[dst_base + ch] = saturate_cast<T>(sum); // 饱和截断到目标类型范围
    }
}

/**
 * @brief 双三次插值图像缩放, 定点计算版本 (uint8_t 专用)
 * 
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1,3,4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename CT, int CH>
__global__ void u8_resize_bicubic_kernel(const uint8_t *src, uint8_t *dst, const double2 scale, const int2 ssize,
                                         const int sstride, const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    int2 s; // 源图像中对应的整数坐标
    using CT2 = make_vector2_t<CT>;
    CT2 f; // 小数部分
    cal_interpolation<CT2>(dst_coord, scale, s, f);

    CT alpha[4], beta[4]; // x/y 方向的 4 个三次插值系数 (浮点)
    interpolateCubic<CT>(f.x, alpha);
    interpolateCubic<CT>(f.y, beta);

    // 将浮点插值系数量化为定点整数, 对齐 OpenCV 的定点计算方式
    short ialpha[4], ibeta[4];
#pragma unroll
    for (int k = 0; k < 4; ++k)
    {
        ialpha[k] = saturate_cast<short>(alpha[k] * INTER_RESIZE_COEF_SCALE);
        ibeta[k]  = saturate_cast<short>(beta[k] * INTER_RESIZE_COEF_SCALE);
    }

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        int sum = 0;

#pragma unroll
        for (int j = 0; j < 4; ++j) // 遍历 y 方向 4 个采样点
        {
            int syj     = max(0, min(s.y + j - 1, ssize.y - 1)); // 边界裁剪
            int row_sum = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) // 遍历 x 方向 4 个采样点
            {
                int sxi = max(0, min(s.x + i - 1, ssize.x - 1)); // 边界裁剪
                row_sum += ialpha[i] * src[syj * sstride + sxi * CH + ch];
            }
            sum += ibeta[j] * row_sum; // y 方向加权
        }

        // 定点结果还原: 加 DELTA 偏移后右移 SHIFT 位, 等效于四舍五入
        dst[dst_base + ch] = saturate_cast<uint8_t>((sum + DELTA) >> SHIFT);
    }
}

/**
 * @brief Lanczos4 插值的预计算三角函数系数表 (常量内存)
 * 
 * 存储 sin(y0) 和 cos(y0) 在 8 个采样点处的线性组合系数,
 * 避免在每个线程中重复计算三角函数, 对齐 OpenCV 的实现
 * cs[i] = {sin((i-3)*PI/4) 的系数, cos((i-3)*PI/4) 的系数}
 */
__constant__ double cs[8][2] = {
    {                                  1,                                   0}, // i=0: sin(0)
    {-0.70710678118654752440084436210485, -0.70710678118654752440084436210485}, // i=1: sin(-PI/4)
    {                                  0,                                   1}, // i=2: sin(-PI/2)
    { 0.70710678118654752440084436210485, -0.70710678118654752440084436210485}, // i=3: sin(-3PI/4)
    {                                 -1,                                   0}, // i=4: sin(-PI)
    { 0.70710678118654752440084436210485,  0.70710678118654752440084436210485}, // i=5: sin(-5PI/4)
    {                                  0,                                  -1}, // i=6: sin(-3PI/2)
    {-0.70710678118654752440084436210485,  0.70710678118654752440084436210485}  // i=7: sin(-7PI/4)
};

/**
 * @brief Lanczos4 插值系数计算 (a=4, 8 个采样点, 与 OpenCV 一致)
 * 
 * Lanczos4 核函数: L(x) = sinc(x) * sinc(x/4), |x| < 4; 0, |x| >= 4
 * 利用预计算的三角函数系数表加速, 并对 sinc(0) 的奇点做特殊处理
 * 
 * @tparam CT 浮点计算类型 (float 或 double)
 * @param[in] x 小数部分 (0 <= x < 1)
 * @param[out] coeffs 8 个插值权重系数 (归一化后)
 */
template<typename CT>
__device__ __forceinline__ void interpolateLanczos4(CT x, CT *coeffs)
{
    CT     sum = 0;
    double y0  = -(x + 3) * CV_PI * 0.25; // 初始角度, 对应采样中心偏移
    float  s0, c0;
    __sincosf(y0, &s0, &c0); // 同时计算 sin 和 cos, 比分开调用更快

    for (int i = 0; i < 8; i++)
    {
        CT y0_ = (x + 3 - i); // 当前采样点相对于中心的偏移
        if (fabs(y0_) >= 1e-6f)
        {
            // 非零点: 利用预计算系数表计算 sinc 值
            double y  = -y0_ * CV_PI * 0.25;
            coeffs[i] = (CT)((cs[i][0] * s0 + cs[i][1] * c0) / (y * y));
        }
        else
        {
            // special handling for 'x' values:
            // - ~0.0: 0 0 0 1 0 0 0 0
            // - ~1.0: 0 0 0 0 1 0 0 0
            // sinc(0) 奇点特殊处理: 该采样点权重设为极大值, 归一化后即为 1
            coeffs[i] = 1e30f;
        }
        sum += coeffs[i];
    }

    // 归一化, 使权重之和为 1
    sum = 1.0 / sum;
    for (int i = 0; i < 8; i++) coeffs[i] *= sum;
}

/**
 * @brief Lanczos4 插值图像缩放 (浮点版本)
 * 
 * @tparam T 图像数据类型 (如 float)
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1,3,4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename T, typename CT, int CH>
__global__ void resize_lanczos_kernel(const T *src, T *dst, const double2 scale, const int2 ssize, const int sstride,
                                      const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    int2 s; // 源图像中对应的整数坐标
    using CT2 = make_vector2_t<CT>;
    CT2 f; // 小数部分, 用于插值权重计算
    cal_interpolation<CT2>(dst_coord, scale, s, f);

    // 计算 Lanczos4 插值权重 (8 个采样点)
    CT alpha[8], beta[8];
    interpolateLanczos4<CT>(f.x, alpha);
    interpolateLanczos4<CT>(f.y, beta);

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        CT sum = 0;

#pragma unroll
        for (int j = 0; j < 8; ++j) // 遍历 y 方向 8 个采样点
        {
            int syj     = max(0, min(s.y + j - 3, ssize.y - 1)); // Lanczos4 中心在第 4 个位置 (索引 3)
            CT  row_sum = 0;

#pragma unroll
            for (int i = 0; i < 8; ++i) // 遍历 x 方向 8 个采样点
            {
                int sxi = max(0, min(s.x + i - 3, ssize.x - 1)); // Lanczos4 中心在第 4 个位置 (索引 3)
                row_sum += alpha[i] * src[syj * sstride + sxi * CH + ch];
            }

            sum += beta[j] * row_sum; // y 方向加权
        }

        dst[dst_base + ch] = saturate_cast<T>(sum);
    }
}

/**
 * @brief Lanczos4 插值图像缩放, 定点计算版本 (uint8_t 专用)
 * 
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1,3,4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename CT, int CH>
__global__ void u8_resize_lanczos_kernel(const uint8_t *src, uint8_t *dst, const double2 scale, const int2 ssize,
                                         const int sstride, const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    int2 s; // 源图像中对应的整数坐标
    using CT2 = make_vector2_t<CT>;
    CT2 f; // 小数部分
    cal_interpolation<CT2>(dst_coord, scale, s, f);

    CT alpha[8], beta[8]; // x/y 方向的 8 个 Lanczos4 插值系数 (浮点)
    interpolateLanczos4<CT>(f.x, alpha);
    interpolateLanczos4<CT>(f.y, beta);

    // 将浮点插值系数量化为定点整数, 对齐 OpenCV 的定点计算方式
    short ialpha[8], ibeta[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
    {
        ialpha[k] = saturate_cast<short>(alpha[k] * INTER_RESIZE_COEF_SCALE);
        ibeta[k]  = saturate_cast<short>(beta[k] * INTER_RESIZE_COEF_SCALE);
    }

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        int sum = 0;

#pragma unroll
        for (int j = 0; j < 8; ++j) // 遍历 y 方向 8 个采样点
        {
            int syj     = max(0, min(s.y + j - 3, ssize.y - 1)); // Lanczos4 中心在第 4 个位置 (索引 3)
            int row_sum = 0;

#pragma unroll
            for (int i = 0; i < 8; ++i) // 遍历 x 方向 8 个采样点
            {
                int sxi = max(0, min(s.x + i - 3, ssize.x - 1)); // Lanczos4 中心在第 4 个位置 (索引 3)
                row_sum += ialpha[i] * src[syj * sstride + sxi * CH + ch];
            }

            sum += ibeta[j] * row_sum; // y 方向加权
        }

        // 定点结果还原: 加 DELTA 偏移后右移 SHIFT 位, 等效于四舍五入
        dst[dst_base + ch] = saturate_cast<uint8_t>((sum + DELTA) >> SHIFT);
    }
}

/**
 * @brief 计算 AREA 插值的源图像采样区域
 * 
 * 将目标像素 (dst_coord) 映射回源图像坐标，确定参与加权的源像素范围
 * 
 * @tparam CT 计算精度类型 (float 或 double)
 * @param[in] ssize 源图像尺寸
 * @param[in] dst_coord 目标像素坐标
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[out] fs1 目标像素左上角在源图中的浮点坐标
 * @param[out] fs2 目标像素右下角在源图中的浮点坐标
 * @param[out] cell 实际采样区域的宽高 (处理边界时可能小于 scale)
 * @param[out] s1 采样区域起始整数坐标 (向上取整)
 * @param[out] s2 采样区域结束整数坐标 (向下取整)
 */
template<typename CT>
__device__ __forceinline__ void cal_area_interpolation(const int2 ssize, const int2 dst_coord, const double2 scale,
                                                       make_vector2_t<CT> &fs1, make_vector2_t<CT> &fs2,
                                                       make_vector2_t<CT> &cell, int2 &s1, int2 &s2)
{
    // 目标像素映射到源图的左上角坐标
    fs1.x = dst_coord.x * scale.x;
    fs1.y = dst_coord.y * scale.y;
    // 目标像素映射到源图的右下角坐标
    fs2.x = fs1.x + scale.x;
    fs2.y = fs1.y + scale.y;
    // 实际采样区域大小：取 scale 和到图像边界的距离的较小值
    cell.x = min(static_cast<CT>(scale.x), static_cast<CT>(ssize.x) - fs1.x);
    cell.y = min(static_cast<CT>(scale.y), static_cast<CT>(ssize.y) - fs1.y);

    // s1 向上取整 (ru = round up)，s2 向下取整 (rd = round down)
    // 确保 s1..s2 范围内的像素完全落在采样区域内
    if constexpr (std::is_same_v<CT, double>)
    {
        s1.x = __double2int_ru(fs1.x);
        s1.y = __double2int_ru(fs1.y);
        s2.x = __double2int_rd(fs2.x);
        s2.y = __double2int_rd(fs2.y);
    }
    else
    {
        s1.x = __float2int_ru(fs1.x);
        s1.y = __float2int_ru(fs1.y);
        s2.x = __float2int_rd(fs2.x);
        s2.y = __float2int_rd(fs2.y);
    }

    // 钳位到源图有效范围
    s2.x = min(s2.x, ssize.x - 1);
    s2.y = min(s2.y, ssize.y - 1);
    // 确保 s1 <= s2 (当缩放比 < 1 时 s1 可能大于 s2)
    s1.x = min(s1.x, s2.x);
    s1.y = min(s1.y, s2.y);
}

/**
 * @brief AREA 插值：单行水平方向加权求和
 * 
 * 对源图第 sy 行，在 [fsx1, fsx2) 范围内按面积比加权累加
 * 三部分：左边缘部分像素、中间完整像素、右边缘部分像素
 * 
 * @tparam T 像素数据类型
 * @tparam CT 计算精度类型 (float 或 double)
 * @tparam CH 通道数 (1, 3, 4)
 * @param[in] src 源图像数据指针
 * @param[in] sy 当前处理的源图行号
 * @param[in] src_w 源图像宽度
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] ch 当前处理的通道索引
 * @param[in] fsx1 采样区域左边界浮点坐标
 * @param[in] fsx2 采样区域右边界浮点坐标
 * @param[in] cell_width 采样区域宽度
 * @param[in] sx1 采样区域起始整数坐标
 * @param[in] sx2 采样区域结束整数坐标
 * @return 水平方向加权求和结果
 */
template<typename T, typename CT, int CH>
__device__ __forceinline__ CT HResizeArea(const T *src, const int sy, const int src_w, const int sstride, const int ch,
                                          const CT fsx1, const CT fsx2, const CT cell_width, const int sx1,
                                          const int sx2)
{
    CT row_sum = 0;

    // 左边缘：s1 向上取整后，fsx1 到 s1 之间的部分像素
    if (sx1 - fsx1 > static_cast<CT>(1e-3))
    {
        const int sx = sx1 - 1;
        if (sx >= 0)
        {
            const CT alpha = (sx1 - fsx1) / cell_width;
            row_sum += src[sy * sstride + sx * CH + ch] * alpha;
        }
    }

    // 中间：完全落在采样区域内的像素，权重均为 1/cell_width
    for (int sx = sx1; sx < sx2; ++sx)
    {
        row_sum += src[sy * sstride + sx * CH + ch] * (static_cast<CT>(1.0) / cell_width);
    }

    // 右边缘：s2 向下取整后，s2 到 fsx2 之间的部分像素
    if (fsx2 - sx2 > static_cast<CT>(1e-3) && sx2 < src_w)
    {
        const CT alpha = min(fsx2 - sx2, static_cast<CT>(1.0)) / cell_width;
        row_sum += src[sy * sstride + sx2 * CH + ch] * alpha;
    }

    return row_sum;
}

/**
 * @brief AREA 插值图像缩放, 通用浮点版本
 * 
 * 对源像素按面积比加权求和，适用于非 uint8 类型
 * 垂直方向同样分三部分：上边缘、中间完整行、下边缘
 * 
 * @tparam T 像素数据类型
 * @tparam CT 计算精度类型 (float 或 double)
 * @tparam CH 通道数 (1, 3, 4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename T, typename CT, int CH>
__global__ void resize_area_kernel(const T *src, T *dst, const double2 scale, const int2 ssize, const int sstride,
                                   const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    using CT2 = make_vector2_t<CT>;
    CT2  fs1, fs2, cell;
    int2 s1, s2;
    cal_area_interpolation<CT>(ssize, dst_coord, scale, fs1, fs2, cell, s1, s2);

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        CT sum = 0;

        // 上边缘：fs1.y 到 s1.y 之间的部分行
        if (s1.y - fs1.y > static_cast<CT>(1e-3))
        {
            const int sy = s1.y - 1;
            if (sy >= 0)
            {
                const CT beta = (s1.y - fs1.y) / cell.y;
                sum += HResizeArea<T, CT, CH>(src, sy, ssize.x, sstride, ch, fs1.x, fs2.x, cell.x, s1.x, s2.x) * beta;
            }
        }

        // 中间：完全落在采样区域内的行，垂直权重均为 1/cell.y
        for (int sy = s1.y; sy < s2.y; ++sy)
        {
            const CT beta = static_cast<CT>(1.0) / cell.y;
            sum += HResizeArea<T, CT, CH>(src, sy, ssize.x, sstride, ch, fs1.x, fs2.x, cell.x, s1.x, s2.x) * beta;
        }

        // 下边缘：s2.y 到 fs2.y 之间的部分行
        if (fs2.y - s2.y > static_cast<CT>(1e-3) && s2.y < ssize.y)
        {
            const CT beta = (fs2.y - s2.y) / cell.y;
            sum += HResizeArea<T, CT, CH>(src, s2.y, ssize.x, sstride, ch, fs1.x, fs2.x, cell.x, s1.x, s2.x) * beta;
        }

        dst[dst_base + ch] = saturate_cast<T>(sum);
    }
}

/**
 * @brief AREA 插值图像缩放, uint8_t 精确计算版本
 * 
 * 强制使用 double 精度计算，避免浮点累积误差
 * 与 resize_area_kernel 逻辑相同，但下边缘 beta 额外 min(cell.y) 防止超出采样区域
 * 
 * @tparam CH 通道数 (1, 3, 4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<int CH>
__global__ void u8_resize_area_exact_kernel(const uint8_t *src, uint8_t *dst, const double2 scale, const int2 ssize,
                                            const int sstride, const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    double2 fs1, fs2, cell;
    int2    s1, s2;
    cal_area_interpolation<double>(ssize, dst_coord, scale, fs1, fs2, cell, s1, s2);

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int ch = 0; ch < CH; ++ch)
    {
        double sum = 0.0;

        // 上边缘
        if (s1.y - fs1.y > 1e-3)
        {
            const int sy = s1.y - 1;
            if (sy >= 0)
            {
                const double beta = (s1.y - fs1.y) / cell.y;
                sum += HResizeArea<uint8_t, double, CH>(src, sy, ssize.x, sstride, ch, fs1.x, fs2.x, cell.x, s1.x, s2.x)
                     * beta;
            }
        }

        // 中间完整行
        for (int sy = s1.y; sy < s2.y; ++sy)
        {
            const double beta = 1.0 / cell.y;
            sum += HResizeArea<uint8_t, double, CH>(src, sy, ssize.x, sstride, ch, fs1.x, fs2.x, cell.x, s1.x, s2.x)
                 * beta;
        }

        // 下边缘：额外 min(cell.y) 防止 beta 超过 1.0
        if (fs2.y - s2.y > 1e-3)
        {
            const double beta = min(min(fs2.y - s2.y, 1.0), cell.y) / cell.y;
            sum += HResizeArea<uint8_t, double, CH>(src, s2.y, ssize.x, sstride, ch, fs1.x, fs2.x, cell.x, s1.x, s2.x)
                 * beta;
        }

        dst[dst_base + ch] = saturate_cast<uint8_t>(sum);
    }
}

/**
 * @brief 计算 AREA 插值退化双线性模式的插值参数
 * 
 * 当缩放比 < 1 (即放大) 时，AREA 退化为双线性插值
 * 
 * @param[in] ssize 源图像尺寸
 * @param[in] dst_coord 目标像素坐标
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[out] s 左上角源像素整数坐标
 * @param[out] f 双线性插值的小数权重 (0~1)
 * @param[out] s1 右下角源像素整数坐标 (s+1)
 */
__device__ __forceinline__ void cal_area_bilinear_interpolation(const int2 ssize, const int2 dst_coord,
                                                                const double2 scale, int2 &s, float2 &f, int2 &s1)
{
    // 目标像素映射到源图坐标 (scale = src/dst，放大时 scale < 1)
    const double2 src_coord = {dst_coord.x * scale.x, dst_coord.y * scale.y};

    // 取左上角整数坐标
    s.x = __double2int_rd(src_coord.x);
    s.y = __double2int_rd(src_coord.y);

    // 计算插值小数部分：目标像素右边缘 - 源像素右边缘 在源图中的距离
    const float fxf = static_cast<float>((dst_coord.x + 1.0) - (s.x + 1.0) / scale.x);
    const float fyf = static_cast<float>((dst_coord.y + 1.0) - (s.y + 1.0) / scale.y);

    // 取小数部分作为双线性权重
    f.x = fxf <= 0.f ? 0.f : fxf - __float2int_rd(fxf);
    f.y = fyf <= 0.f ? 0.f : fyf - __float2int_rd(fyf);

    // 边界处理：超出源图范围时钳位并置零权重
    if (s.x < 0)
    {
        s.x = 0;
        f.x = 0;
    }
    else if (s.x >= ssize.x - 1)
    {
        s.x = ssize.x - 1;
        f.x = 0;
    }

    if (s.y < 0)
    {
        s.y = 0;
        f.y = 0;
    }
    else if (s.y >= ssize.y - 1)
    {
        s.y = ssize.y - 1;
        f.y = 0;
    }

    // 右下角像素坐标，钳位到源图边界
    s1.x = min(s.x + 1, ssize.x - 1);
    s1.y = min(s.y + 1, ssize.y - 1);
}

/**
 * @brief AREA 退化双线性插值图像缩放, 通用浮点版本
 * 
 * 缩放比 < 1 (即放大) 时使用，取 2x2 邻域像素按双线性权重加权
 * 
 * @tparam T 像素数据类型
 * @tparam CT 计算精度类型 (float 或 double)
 * @tparam CH 通道数 (1, 3, 4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename T, typename CT, int CH>
__global__ void resize_area_bilinear_kernel(const T *src, T *dst, const double2 scale, const int2 ssize,
                                            const int sstride, const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    int2 s, s1;
    using CT4 = make_vector4_t<CT>;
    float2 f;
    cal_area_bilinear_interpolation(ssize, dst_coord, scale, s, f, s1);

    // 双线性插值 4 个权重：左上、右上、左下、右下
    CT4 w;
    w.x = (1 - f.x) * (1 - f.y);
    w.y = f.x * (1 - f.y);
    w.z = (1 - f.x) * f.y;
    w.w = f.x * f.y;

    // 2x2 邻域像素指针
    const T *v1 = src + s.y * sstride + s.x * CH;   // 左上
    const T *v2 = src + s.y * sstride + s1.x * CH;  // 右上
    const T *v3 = src + s1.y * sstride + s.x * CH;  // 左下
    const T *v4 = src + s1.y * sstride + s1.x * CH; // 右下

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        const CT v        = w.x * v1[i] + w.y * v2[i] + w.z * v3[i] + w.w * v4[i];
        dst[dst_base + i] = saturate_cast<T>(v);
    }
}

/**
 * @brief AREA 退化双线性插值图像缩放, 定点计算版本 (uint8_t 专用)
 * 
 * 使用定点数运算 (INTER_RESIZE_COEF_SCALE) 替代浮点，提升 uint8 性能
 * 先水平方向加权得到两行中间值，再垂直方向加权得到最终结果
 * 
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1, 3, 4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename CT, int CH>
__global__ void u8_resize_area_bilinear_kernel(const uint8_t *src, uint8_t *dst, const double2 scale, const int2 ssize,
                                               const int sstride, const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    int2   s, s1;
    float2 f;
    cal_area_bilinear_interpolation(ssize, dst_coord, scale, s, f, s1);

    // 水平方向插值系数 (定点数)
    short2 alpha;
    alpha.x = saturate_cast<short>((1.0f - f.x) * static_cast<float>(INTER_RESIZE_COEF_SCALE));
    alpha.y = INTER_RESIZE_COEF_SCALE - alpha.x;

    // 垂直方向插值系数 (定点数)
    short2 beta;
    beta.x = saturate_cast<short>((1.0f - f.y) * static_cast<float>(INTER_RESIZE_COEF_SCALE));
    beta.y = INTER_RESIZE_COEF_SCALE - beta.x;

    // 上下两行源像素起始指针
    const uint8_t *row0 = src + s.y * sstride;
    const uint8_t *row1 = src + s1.y * sstride;

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        // 水平方向：分别对上下两行加权
        int2 hval;
        hval.x = row0[s.x * CH + i] * alpha.x + row0[s1.x * CH + i] * alpha.y;
        hval.y = row1[s.x * CH + i] * alpha.x + row1[s1.x * CH + i] * alpha.y;

        // 垂直方向：对水平中间结果加权，>>4 对齐，>>16 取高位，+2 四舍五入，>>2 除以 4
        int2 term;
        term.x = (beta.x * (hval.x >> 4)) >> 16;
        term.y = (beta.y * (hval.y >> 4)) >> 16;

        dst[dst_base + i] = static_cast<uint8_t>((term.x + term.y + 2) >> 2);
    }
}

/**
 * @brief 最近邻位精确插值图像缩放 (bit-exact nearest neighbor)
 * 
 * 使用 16 位定点数计算源像素坐标，保证与 OpenCV INTER_NEAREST_EXACT 结果一致
 * 当缩放比为 2x 或 10x 时，额外偏移 +1 以匹配 OpenCV 行为
 * 
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1,3,4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename CT, int CH>
__global__ void resize_nearest_bitexact_kernel(const uint8_t *src, uint8_t *dst, const double2 scale, const int2 ssize,
                                               const int sstride, const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    // 16 位定点缩放因子（用 64 位整数避免宽图移位和乘法溢出）
    const int64_t ifactor_x  = ((static_cast<int64_t>(ssize.x) << 16) + dsize.full_width / 2) / dsize.full_width;
    const int64_t ifactor_y  = ((static_cast<int64_t>(ssize.y) << 16) + dsize.full_height / 2) / dsize.full_height;
    const int64_t ifactor0_x = ifactor_x / 2 - 1;
    const int64_t ifactor0_y = ifactor_y / 2 - 1;

    int2 s;
    s.x = static_cast<int>((ifactor_x * dst_coord.x + ifactor0_x) >> 16);
    s.y = static_cast<int>((ifactor_y * dst_coord.y + ifactor0_y) >> 16);

    // OpenCV 特殊处理：2x 和 10x 缩放时额外偏移 +1
    if (scale.x == 2 || scale.x == 10)
    {
        s.x += 1;
    }

    if (scale.y == 2 || scale.y == 10)
    {
        s.y += 1;
    }

    s.x = max(0, min(s.x, ssize.x - 1));
    s.y = max(0, min(s.y, ssize.y - 1));

    const int64_t src_base = static_cast<int64_t>(s.y) * sstride + static_cast<int64_t>(s.x) * CH;
    const int64_t dst_base = static_cast<int64_t>(dst_coord.y - dsize.top) * dstride
                           + static_cast<int64_t>(dst_coord.x - dsize.left) * CH;

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        dst[dst_base + i] = src[src_base + i];
    }
}

/**
 * @brief 8 位定点数工具, 用于双线性位精确插值的定点系数计算
 */
struct ufixedpoint16
{
    static const int fixedShift = 8;

    static __device__ __forceinline__ uint16_t toFixedPoint(double _val)
    {
        return _val > 0 ? (uint16_t)round(_val * double((1 << fixedShift))) : 0;
    }
};

/**
 * @brief 双线性位精确插值图像缩放 (bit-exact bilinear)
 * 
 * 使用 8 位定点数 (ufixedpoint16) 计算插值系数，保证与 OpenCV INTER_LINEAR_EXACT 结果一致
 * 
 * @tparam CT 插值小数部分计算类型 (如 float, double)
 * @tparam CH 通道数 (1,3,4)
 * @param[in] src 源图像数据指针
 * @param[out] dst 目标图像数据指针
 * @param[in] scale 缩放比例 (x: src_w / dst_w, y: src_h / dst_h)
 * @param[in] ssize 源图像尺寸
 * @param[in] sstride 源图像行宽度 (以元素为单位)
 * @param[in] dsize 目标图像尺寸
 * @param[in] dstride 目标图像行宽度 (以元素为单位)
 * @param[in] dst_N 目标图像总像素数 (dst_h * dst_w)
 */
template<typename CT, int CH>
__global__ void resize_bilinear_bitexact_kernel(const uint8_t *src, uint8_t *dst, const double2 scale, const int2 ssize,
                                                const int sstride, const ResizeWindow dsize, const int dstride, const int dst_N)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= dst_N)
        return;

    int2 dst_coord;
    dst_coord.x = dsize.left + idx % dsize.width;
    dst_coord.y = dsize.top + idx / dsize.width;

    int2 s, s1;
    using CT2 = make_vector2_t<CT>;
    CT2 f;
    cal_bilinear_interpolation<CT2>(ssize, dst_coord, scale, s, f, s1);

    // 定点插值系数: 将浮点小数部分量化为 8 位定点整数
    uint16_t coeff_x1 = ufixedpoint16::toFixedPoint(f.x);
    uint16_t coeff_x0 = 256 - coeff_x1;
    uint16_t coeff_y1 = ufixedpoint16::toFixedPoint(f.y);
    uint16_t coeff_y0 = 256 - coeff_y1;

    const uint8_t *v1 = src + s.y * sstride + s.x * CH;
    const uint8_t *v2 = src + s.y * sstride + s1.x * CH;
    const uint8_t *v3 = src + s1.y * sstride + s.x * CH;
    const uint8_t *v4 = src + s1.y * sstride + s1.x * CH;

    const int dst_base = (dst_coord.y - dsize.top) * dstride + (dst_coord.x - dsize.left) * CH;

    const uint32_t round_y = (1u << (ufixedpoint16::fixedShift * 2 - 1));

#pragma unroll
    for (int i = 0; i < CH; ++i)
    {
        uint32_t s0   = coeff_x0 * v1[i] + coeff_x1 * v2[i];
        uint32_t s1v  = coeff_x0 * v3[i] + coeff_x1 * v4[i];
        uint32_t temp = coeff_y0 * s0 + coeff_y1 * s1v;
        uint16_t v    = (uint16_t)((temp + round_y) >> (ufixedpoint16::fixedShift * 2));

        dst[dst_base + i] = saturate_cast<uint8_t>(int(v));
    }
}

/**
 * @brief 启动双线性插值 resize kernel 的统一入口
 * 
 * 根据 T 类型自动选择: uint8_t 使用定点版本, 其他类型使用浮点版本
 * 
 * @tparam T 图像数据类型
 * @tparam CT 插值计算浮点类型
 * @tparam C 通道数 (编译期常量)
 */
template<typename T, typename CT, int C>
inline void launch_bilinear_kernel(const T *d_src, T *d_dst, const double2 &scale, const int2 &ssize, const int sstride,
                                   const ResizeWindow &dsize, const int dstride, const int dst_N, const int grid_size,
                                   const int block_size, cudaStream_t stream)
{
    if constexpr (std::is_same_v<T, uint8_t>)
    {
        u8_resize_bilinear_kernel<CT, C>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
    }
    else
    {
        resize_bilinear_kernel<T, CT, C>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
    }
}

/**
 * @brief 启动双三次插值 resize kernel 的统一入口
 * 
 * 根据 T 类型自动选择: uint8_t 使用定点版本, 其他类型使用浮点版本
 * 
 * @tparam T 图像数据类型
 * @tparam CT 插值计算浮点类型
 * @tparam C 通道数 (编译期常量)
 */
template<typename T, typename CT, int C>
inline void launch_bicubic_kernel(const T *d_src, T *d_dst, const double2 &scale, const int2 &ssize, const int sstride,
                                  const ResizeWindow &dsize, const int dstride, const int dst_N, const int grid_size,
                                  const int block_size, cudaStream_t stream)
{
    if constexpr (std::is_same_v<T, uint8_t>)
    {
        u8_resize_bicubic_kernel<CT, C>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
    }
    else
    {
        resize_bicubic_kernel<T, CT, C>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
    }
}

/**
 * @brief 启动 Lanczos4 插值 resize kernel 的统一入口
 * 
 * 根据 T 类型自动选择: uint8_t 使用定点版本, 其他类型使用浮点版本
 * 
 * @tparam T 图像数据类型
 * @tparam CT 插值计算浮点类型
 * @tparam C 通道数 (编译期常量)
 */
template<typename T, typename CT, int C>
inline void launch_lanczos_kernel(const T *d_src, T *d_dst, const double2 &scale, const int2 &ssize, const int sstride,
                                  const ResizeWindow &dsize, const int dstride, const int dst_N, const int grid_size,
                                  const int block_size, cudaStream_t stream)
{
    if constexpr (std::is_same_v<T, uint8_t>)
    {
        u8_resize_lanczos_kernel<CT, C>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
    }
    else
    {
        resize_lanczos_kernel<T, CT, C>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
    }
}

template<typename T, typename CT, int C>
inline void launch_area_kernel(const T *d_src, T *d_dst, const double2 &scale, const int2 &ssize, const int sstride,
                               const ResizeWindow &dsize, const int dstride, const int dst_N, const int grid_size,
                               const int block_size, cudaStream_t stream)
{
    const bool is_downscale = scale.x >= 1.0 && scale.y >= 1.0;

    if (!is_downscale)
    {
        resize_area_bilinear_kernel<T, float, C>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        return;
    }
    else
    {
        if constexpr (std::is_same_v<T, uint8_t>)
        {
            u8_resize_area_exact_kernel<C>
                <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        }
        else
        {
            resize_area_kernel<T, CT, C>
                <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        }
    }
}

/**
 * @brief 双线性插值 resize 入口, 根据通道数分发到对应的 kernel 模板实例
 * 
 * @tparam T 图像数据类型
 * @tparam CT 插值计算浮点类型
 */
template<typename T, typename CT>
void resize_bilinear(const T *d_src, T *d_dst, const double2 &scale, const int2 &ssize, const int sstride,
                     const ResizeWindow &dsize, const int dstride, const int CH, const int dst_N, const int grid_size,
                     const int block_size, cudaStream_t stream)
{
    switch (CH)
    {
    case 1:
        launch_bilinear_kernel<T, CT, 1>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size,
                                         block_size, stream);
        break;
    case 3:
        launch_bilinear_kernel<T, CT, 3>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size,
                                         block_size, stream);
        break;
    case 4:
        launch_bilinear_kernel<T, CT, 4>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size,
                                         block_size, stream);
        break;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1/3/4");
    }
}

/**
 * @brief 双三次插值 resize 入口, 根据通道数分发到对应的 kernel 模板实例
 * 
 * @tparam T 图像数据类型
 * @tparam CT 插值计算浮点类型
 */
template<typename T, typename CT>
void resize_bicubic(const T *d_src, T *d_dst, const double2 &scale, const int2 &ssize, const int sstride,
                    const ResizeWindow &dsize, const int dstride, const int CH, const int dst_N, const int grid_size,
                    const int block_size, cudaStream_t stream)
{
    switch (CH)
    {
    case 1:
        launch_bicubic_kernel<T, CT, 1>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size,
                                        block_size, stream);
        break;
    case 3:
        launch_bicubic_kernel<T, CT, 3>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size,
                                        block_size, stream);
        break;
    case 4:
        launch_bicubic_kernel<T, CT, 4>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size,
                                        block_size, stream);
        break;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1/3/4");
    }
}

/**
 * @brief 最近邻插值 resize 入口, 根据通道数分发到对应的 kernel 模板实例
 * 
 * @tparam T 图像数据类型
 * @tparam CT 插值计算浮点类型
 */
template<typename T, typename CT>
void resize_nearest(const T *d_src, T *d_dst, const double2 &scale, const int2 &ssize, const int sstride,
                    const ResizeWindow &dsize, const int dstride, const int CH, const int dst_N, const int grid_size,
                    const int block_size, cudaStream_t stream)
{
    switch (CH)
    {
    case 1:
        resize_nearest_kernel<T, CT, 1>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        break;
    case 3:
        resize_nearest_kernel<T, CT, 3>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        break;
    case 4:
        resize_nearest_kernel<T, CT, 4>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        break;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1/3/4");
    }
}

/**
 * @brief 最近邻位精确插值 resize 入口, 根据通道数分发到对应的 kernel 模板实例
 * 
 * @tparam T 图像数据类型
 * @tparam CT 插值计算浮点类型
 */
template<typename CT>
void resize_nearest_bitexact(const uint8_t *d_src, uint8_t *d_dst, const double2 &scale, const int2 &ssize,
                             const int sstride, const ResizeWindow &dsize, const int dstride, const int CH, const int dst_N,
                             const int grid_size, const int block_size, cudaStream_t stream)
{
    switch (CH)
    {
    case 1:
        resize_nearest_bitexact_kernel<CT, 1>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        break;
    case 3:
        resize_nearest_bitexact_kernel<CT, 3>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        break;
    case 4:
        resize_nearest_bitexact_kernel<CT, 4>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        break;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1/3/4");
    }
}

/**
 * @brief 双线性位精确插值 resize 入口, 根据通道数分发到对应的 kernel 模板实例
 * 
 * @tparam T 图像数据类型
 * @tparam CT 插值计算浮点类型
 */
template<typename CT>
void resize_bilinear_bitexact(const uint8_t *d_src, uint8_t *d_dst, const double2 &scale, const int2 &ssize,
                              const int sstride, const ResizeWindow &dsize, const int dstride, const int CH, const int dst_N,
                              const int grid_size, const int block_size, cudaStream_t stream)
{
    switch (CH)
    {
    case 1:
        resize_bilinear_bitexact_kernel<CT, 1>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        break;
    case 3:
        resize_bilinear_bitexact_kernel<CT, 3>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        break;
    case 4:
        resize_bilinear_bitexact_kernel<CT, 4>
            <<<grid_size, block_size, 0, stream>>>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N);
        break;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1/3/4");
    }
}

template<typename T, typename CT>
void resize_area(const T *d_src, T *d_dst, const double2 &scale, const int2 &ssize, const int sstride,
                 const ResizeWindow &dsize, const int dstride, const int CH, const int dst_N, const int grid_size,
                 const int block_size, cudaStream_t stream)
{
    switch (CH)
    {
    case 1:
        launch_area_kernel<T, CT, 1>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size, block_size,
                                     stream);
        break;
    case 3:
        launch_area_kernel<T, CT, 3>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size, block_size,
                                     stream);
        break;
    case 4:
        launch_area_kernel<T, CT, 4>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size, block_size,
                                     stream);
        break;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1/3/4");
    }
}

/**
 * @brief Lanczos4 插值 resize 入口, 根据通道数分发到对应的 kernel 模板实例
 * 
 * @tparam T 图像数据类型
 * @tparam CT 插值计算浮点类型
 */
template<typename T, typename CT>
void resize_lanczos(const T *d_src, T *d_dst, const double2 &scale, const int2 &ssize, const int sstride,
                    const ResizeWindow &dsize, const int dstride, const int CH, const int dst_N, const int grid_size,
                    const int block_size, cudaStream_t stream)
{
    switch (CH)
    {
    case 1:
        launch_lanczos_kernel<T, CT, 1>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size,
                                        block_size, stream);
        break;
    case 3:
        launch_lanczos_kernel<T, CT, 3>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size,
                                        block_size, stream);
        break;
    case 4:
        launch_lanczos_kernel<T, CT, 4>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, dst_N, grid_size,
                                        block_size, stream);
        break;
    default:
        throw Exception(Status::ERROR_INVALID_ARGUMENT, "Channels must be 1/3/4");
    }
}

/**
 * @brief Resize 操作的主入口, 根据插值方法调用对应的 resize 实现
 * 
 * @tparam T 图像数据类型 (uint8_t 或 float)
 * @param[in] d_src 源图像设备内存指针
 * @param[out] d_dst 目标图像设备内存指针
 * @param[in] ssize 源图像尺寸 (width, height)
 * @param[in] sstride 源图像行宽度 (以元素为单位, 含 padding)
 * @param[in] dsize 目标图像尺寸 (width, height)
 * @param[in] dstride 目标图像行宽度 (以元素为单位, 含 padding)
 * @param[in] CH 通道数 (1/3/4)
 * @param[in] interpolation 插值方法
 * @param[in] stream CUDA 流
 */
template<typename T>
void ResizeImpl<T>::RunResize(const T *d_src, T *d_dst, const int2 ssize, const int sstride, const ResizeWindow dsize,
                              const int dstride, const int CH, const int interpolation, cudaStream_t stream)
{
    // 计算缩放比例和网格参数
    // 注意此处不直接用 ssize / dsize, 因为可能由于精度问题导致和 OpenCV 存在精度差异, 特别是对于 LINE_NEAREST
    double2 scale;
    scale.x = 1.0 / (static_cast<double>(dsize.full_width) / ssize.x);
    scale.y = 1.0 / (static_cast<double>(dsize.full_height) / ssize.y);

    const int dst_N      = dsize.width * dsize.height;                     // 目标图像总像素数
    const int block_size = 256;                                   // 每个 CUDA 线程块的线程数
    const int grid_size  = 1 + (dst_N - 1) / block_size; // 向上取整计算所需线程块数

    // 根据插值方法选择对应的 resize 实现
    switch (interpolation)
    {
    case cv::INTER_LINEAR:
    {
        resize_bilinear<T, float>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, CH, dst_N, grid_size, block_size,
                                  stream);
        break;
    }
    case cv::INTER_CUBIC:
    {
        resize_bicubic<T, float>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, CH, dst_N, grid_size, block_size,
                                 stream);
        break;
    }
    case cv::INTER_NEAREST:
    {
        resize_nearest<T, double>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, CH, dst_N, grid_size, block_size,
                                  stream);
        break;
    }
    case cv::INTER_NEAREST_EXACT:
    {
        if constexpr (std::is_same_v<T, uint8_t>)
        {
            resize_nearest_bitexact<float>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, CH, dst_N, grid_size,
                                           block_size, stream);
        }
        else
        {
            throw Exception(Status::ERROR_NOT_IMPLEMENTED, "INTER_NEAREST_EXACT is only supported for uint8_t");
        }
        break;
    }
    case cv::INTER_LINEAR_EXACT:
    {
        if constexpr (std::is_same_v<T, uint8_t>)
        {
            resize_bilinear_bitexact<float>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, CH, dst_N, grid_size,
                                            block_size, stream);
        }
        else
        {
            throw Exception(Status::ERROR_NOT_IMPLEMENTED, "INTER_LINEAR_EXACT is only supported for uint8_t");
        }
        break;
    }
    case cv::INTER_AREA:
    {
        resize_area<T, float>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, CH, dst_N, grid_size, block_size,
                              stream);
        break;
    }
    case cv::INTER_LANCZOS4:
    {
        resize_lanczos<T, float>(d_src, d_dst, scale, ssize, sstride, dsize, dstride, CH, dst_N, grid_size, block_size,
                                 stream);
        break;
    }
    default:
    {
        throw Exception(Status::ERROR_NOT_IMPLEMENTED, "Interpolation method not implemented");
    }
    }

    IRT_CHECK_THROW(cudaPeekAtLastError(), "Resize kernel launch failed: interpolation=%d ch=%d src=%dx%d dst=%dx%d",
                    interpolation, CH, ssize.x, ssize.y, dsize.full_width, dsize.full_height);
}

// 显式模板实例化: uint8_t 和 float 两种图像数据类型
template void ResizeImpl<uint8_t>::RunResize(const uint8_t *, uint8_t *, const int2, const int, const ResizeWindow, const int,
                                             const int, const int, cudaStream_t);
template void ResizeImpl<float>::RunResize(const float *, float *, const int2, const int, const ResizeWindow, const int,
                                           const int, const int, cudaStream_t);

} // namespace irt::cvcuda::priv
