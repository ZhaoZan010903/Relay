    // 每个输出仍按输入编号依次累加。分块只改变并行处理的输出列。
    template <unsigned Offset, unsigned Width, unsigned Stride>
    __attribute__((target("avx2,no-fma"))) static void block(
        const float* w, const float* x, float* y, unsigned n) {
        static_assert(Width % 8 == 0 && Width <= 104 && Width + Offset <= Stride);
        __m256 sum[Width / 8];
#pragma GCC unroll 16
        for (unsigned k = 0; k < Width / 8; ++k)
            sum[k] = _mm256_loadu_ps(w + Offset + 8 * k);
        w += Stride;
        for (unsigned i = 0; i < n; ++i, w += Stride) {
            if (x[i] == 0.0f)
                continue;
            const auto value = _mm256_set1_ps(x[i]);
#pragma GCC unroll 16
            for (unsigned k = 0; k < Width / 8; ++k)
                sum[k] = _mm256_add_ps(sum[k], _mm256_mul_ps(value, _mm256_loadu_ps(w + Offset + 8 * k)));
        }
#pragma GCC unroll 16
        for (unsigned k = 0; k < Width / 8; ++k)
            _mm256_storeu_ps(y + Offset + 8 * k, _mm256_max_ps(_mm256_setzero_ps(), sum[k]));
    }

    template <unsigned Width>
    static const float* split(const float* w, const float* x, float* y, unsigned n) {
        constexpr unsigned first = ((Width / 2 + 7) / 8) * 8;
        block<0, first, Width>(w, x, y, n);
        block<first, Width - first, Width>(w, x, y, n);
        return w + (n + 1) * Width;
    }

    // 保留未对齐尾部和非有限输入检查。禁止浮点收缩。
    __attribute__((target("avx2,no-fma"))) static bool normalize(
        const float* w, const float* x, float* out, unsigned n) {
        unsigned i = 0;
        const auto maximum = _mm256_set1_ps(std::numeric_limits<float>::max());
        const auto sign = _mm256_set1_ps(-0.0f);
        __m256 bad = _mm256_setzero_ps();
        for (; i + 8 <= n; i += 8) {
            const auto current = _mm256_loadu_ps(x + i);
            const auto abs = _mm256_andnot_ps(sign, current);
            bad = _mm256_or_ps(bad, _mm256_cmp_ps(abs, maximum, _CMP_NLE_UQ));
            const auto centered = _mm256_sub_ps(current, _mm256_loadu_ps(w + i));
            const auto scaled = _mm256_mul_ps(centered, _mm256_loadu_ps(w + n + i));
            const auto lower = _mm256_max_ps(_mm256_set1_ps(-8.0f), scaled);
            _mm256_storeu_ps(out + i, _mm256_min_ps(_mm256_set1_ps(8.0f), lower));
        }
        for (; i < n; ++i) {
            if (!std::isfinite(x[i]))
                return false;
            out[i] = std::clamp((x[i] - w[i]) * w[n + i], -8.0f, 8.0f);
        }
        return !_mm256_movemask_ps(bad);
    }
