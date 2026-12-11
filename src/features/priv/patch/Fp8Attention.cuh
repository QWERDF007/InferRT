__device__ __forceinline__ void tileMma(float (&acc)[4], const unsigned char *a, int lda, const unsigned char *b,
                                        int ldb)
{
    int lane = threadIdx.x % 32, g = lane / 4, t = lane % 4;
    a += g * lda + t * 4;
    b += g * ldb + t * 4;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#    define INFERRT_REG(ptr) (*reinterpret_cast<const unsigned *>(ptr))
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                 : "r"(INFERRT_REG(a)), "r"(INFERRT_REG(a + 8 * lda)), "r"(INFERRT_REG(a + 16)),
                   "r"(INFERRT_REG(a + 8 * lda + 16)), "r"(INFERRT_REG(b)), "r"(INFERRT_REG(b + 16)));
#    undef INFERRT_REG
#else
    (void)acc;
    (void)a;
    (void)b;
#endif
}

__global__ void attn(int c, int seq, const __half *raw, const float *bias, const __half *co, const __half *si, F8 *out,
                     float inv, const int2 *segments = nullptr)
{
    __shared__ __align__(16) unsigned char q[32][64], k[32][64], vt[64][32], p[32][32];
    __shared__ float                       scores[32][32], peak[3][8], step[3];
    int h = (blockIdx.x % (c / 64)) * 64, b = blockIdx.x / (c / 64), t = threadIdx.x, lane = t % 32, warp = t / 32;
    int row0 = b * seq;
    if (segments)
    {
        const int2 v          = segments[b];
        row0                  = v.x;
        seq                   = v.y;
        const int grid        = (seq - 5) / 9;
        const int rope_offset = 9 * (grid - 1) * grid / 2 * 64;
        co += rope_offset;
        si += rope_offset;
    }
    float vals[8][3], maxima[3] = {};
#pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        int   i = j * 256 + t, r = i / 64, d = i % 64, idx = (row0 + r) * 3 * c + h, mate = d ^ 32;
        float cs = 1.0f, sn = 0.0f;
        if (r >= 5 && r < seq)
        {
            cs = __half2float(co[(r - 5) * 64 + d]);
            sn = __half2float(si[(r - 5) * 64 + d]) * (d < 32 ? -1.0f : 1.0f);
        }
        for (int z = 0; z < 3; ++z)
        {
            float x = 0.0f;
            if (r < seq)
            {
                x = __half2float(raw[idx + z * c + d]) + bias[z * c + h + d];
                if (z < 2)
                    x = x * cs + (__half2float(raw[idx + z * c + mate]) + bias[z * c + h + mate]) * sn;
            }
            vals[j][z] = x;
            maxima[z]  = fmaxf(maxima[z], fabsf(x));
        }
    }
    for (int z = 0; z < 3; ++z)
    {
        float mx = maxima[z];
        for (int n = 16; n; n /= 2) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, n));
        if (!lane)
            peak[z][warp] = mx;
    }
    __syncthreads();
    if (t < 3)
    {
        float mx = 1e-8f;
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, peak[t][j]);
        step[t] = mx / 448.0f;
    }
    __syncthreads();
    for (int j = 0; j < 8; ++j)
    {
        int i    = j * 256 + t, r = i / 64, d = i % 64;
        q[r][d]  = __nv_fp8_e4m3(vals[j][0] / step[0]).__x;
        k[r][d]  = __nv_fp8_e4m3(vals[j][1] / step[1]).__x;
        vt[d][r] = __nv_fp8_e4m3(vals[j][2] / step[2]).__x;
    }
    __syncthreads();
    int   qr = warp / 4 * 16, kr = warp % 4 * 8;
    float dots[4] = {};
    for (int j = 0; j < 64; j += 32) tileMma(dots, q[qr] + j, 64, k[kr] + j, 64);
    for (int j = 0; j < 4; ++j)
        scores[qr + lane / 4 + j / 2 * 8][kr + lane % 4 * 2 + j % 2] = dots[j] * step[0] * step[1] * 0.125f;
    __syncthreads();
    for (int r = warp; r < 32; r += 8)
    {
        float val = lane < seq ? scores[r][lane] : -1e30f, mx = val;
        for (int n = 16; n; n /= 2) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, n));
        float prob = expf(val - mx), den = prob;
        for (int n = 16; n; n /= 2) den += __shfl_xor_sync(~0u, den, n);
        p[r][lane] = __nv_fp8_e4m3(prob * 448.0f / den).__x;
    }
    __syncthreads();
    for (int qrow = 0; qrow < 32; qrow += 16)
    {
        float acc[4] = {};
        tileMma(acc, p[qrow], 32, vt[warp * 8], 32);
        for (int j = 0; j < 4; ++j)
        {
            int row = qrow + lane / 4 + j / 2 * 8, d = warp * 8 + lane % 4 * 2 + j % 2;
            if (row < seq)
                out[(row0 + row) * c + h + d] = activation(acc[j] * (step[2] / 448.0f) * inv);
        }
    }
}

template<int T>
__global__ void attnRect(int c, int seq, const __half *raw, const float *bias, const __half *co, const __half *si,
                         F8 *out, float inv, const int2 *segments = nullptr)
{
    __shared__ __align__(16) unsigned char q[T][64], k[T][64], vt[64][T], p[16][T];
    __shared__ float                       scores[16][T], peaks[3][8], scale[3];
    const int t = threadIdx.x, lane = t % 32, warp = t / 32, h = (blockIdx.x % (c / 64)) * 64, b = blockIdx.x / (c / 64);
    int       row0 = b * seq;
    if (segments)
    {
        const int2 v          = segments[b];
        row0                  = v.x;
        seq                   = v.y;
        const int grid        = (seq - 5) / 9;
        const int rope_offset = 9 * (grid - 1) * grid / 2 * 64;
        co += rope_offset;
        si += rope_offset;
    }
    float vals[T / 4][3], mx[3] = {};
    for (int j = 0; j < T / 4; ++j)
    {
        int   z = j * 256 + t, r = z / 64, d = z % 64, base = (row0 + r) * 3 * c + h;
        float cs = 1.0f, sn = 0.0f;
        if (r >= 5 && r < seq)
        {
            cs = __half2float(co[(r - 5) * 64 + d]);
            sn = __half2float(si[(r - 5) * 64 + d]) * (d < 32 ? -1.0f : 1.0f);
        }
        for (int a = 0; a < 3; ++a)
        {
            float v = 0.0f;
            if (r < seq)
            {
                v = __half2float(raw[base + a * c + d]) + bias[a * c + h + d];
                if (a < 2)
                    v = v * cs + (__half2float(raw[base + a * c + (d ^ 32)]) + bias[a * c + h + (d ^ 32)]) * sn;
            }
            vals[j][a] = v;
            mx[a]      = fmaxf(mx[a], fabsf(v));
        }
    }
    for (int a = 0; a < 3; ++a)
    {
        for (int j = 16; j; j /= 2) mx[a] = fmaxf(mx[a], __shfl_xor_sync(~0u, mx[a], j));
        if (!lane)
            peaks[a][warp] = mx[a];
    }
    __syncthreads();
    if (t < 3)
    {
        float m = 1e-8f;
        for (int j = 0; j < 8; ++j) m = fmaxf(m, peaks[t][j]);
        scale[t] = m / 448.0f;
    }
    __syncthreads();
    for (int j = 0; j < T / 4; ++j)
    {
        int z    = j * 256 + t, r = z / 64, d = z % 64;
        q[r][d]  = __nv_fp8_e4m3(vals[j][0] / scale[0]).__x;
        k[r][d]  = __nv_fp8_e4m3(vals[j][1] / scale[1]).__x;
        vt[d][r] = __nv_fp8_e4m3(vals[j][2] / scale[2]).__x;
    }
    __syncthreads();
    for (int qr = 0; qr < seq; qr += 16)
    {
        for (int kr = warp * 8; kr < T; kr += 64)
        {
            float a[4] = {};
            for (int u = 0; u < 64; u += 32) tileMma(a, q[qr] + u, 64, k[kr] + u, 64);
            for (int j = 0; j < 4; ++j)
                scores[lane / 4 + j / 2 * 8][kr + lane % 4 * 2 + j % 2] = a[j] * scale[0] * scale[1] * 0.125f;
        }
        __syncthreads();
        for (int r = warp; r < 16; r += 8)
        {
            float maxv = -1e30f, sum = 0.0f, prob[T / 32];
            for (int z = lane; z < seq; z += 32) maxv = fmaxf(maxv, scores[r][z]);
            for (int j = 16; j; j /= 2) maxv = fmaxf(maxv, __shfl_xor_sync(~0u, maxv, j));
            for (int j = 0; j < T / 32; ++j)
            {
                int z   = j * 32 + lane;
                prob[j] = z < seq ? expf(scores[r][z] - maxv) : 0.0f;
                sum += prob[j];
            }
            for (int j = 16; j; j /= 2) sum += __shfl_xor_sync(~0u, sum, j);
            for (int j = 0; j < T / 32; ++j) p[r][j * 32 + lane] = __nv_fp8_e4m3(prob[j] * 448.0f / sum).__x;
        }
        __syncthreads();
        float a[4] = {};
        for (int u = 0; u < T; u += 32) tileMma(a, p[0] + u, T, vt[warp * 8] + u, T);
        for (int j = 0; j < 4; ++j)
        {
            int r = qr + lane / 4 + j / 2 * 8, d = warp * 8 + lane % 4 * 2 + j % 2;
            if (r < seq)
                out[(row0 + r) * c + h + d] = activation(a[j] * (scale[2] / 448.0f) * inv);
        }
        __syncthreads();
    }
}
