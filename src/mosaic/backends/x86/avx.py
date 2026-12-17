import codegen as c


def _mm256_load_ps(*args):
    return c.invoke(
        c.Identifier("_mm256_load_ps"),
        *args,
    )


def _mm256_fmadd_ps(*args):
    return c.invoke(
        c.Identifier("_mm256_fmadd_ps"),
        *args,
    )


def float_vector_ops(*, allow_avx512):
    """Local FP32 vector operations shared by blocked matrix and image kernels."""

    def definitions(bits):
        return f"""
    using Vector = __m{bits};
    const auto load = [](const float* p) {{ return _mm{bits}_loadu_ps(p); }};
    const auto store = [](float* p, Vector x) {{ _mm{bits}_storeu_ps(p, x); }};
    const auto splat = [](float x) {{ return _mm{bits}_set1_ps(x); }};
    const auto fma = [](Vector x, Vector y, Vector z) {{ return _mm{bits}_fmadd_ps(x, y, z); }};"""

    ops = definitions(256)
    if allow_avx512:
        ops = f"""
#ifdef __AVX512F__{definitions(512)}
#else{ops}
#endif"""
    return ops + "\n    constexpr int Lanes = sizeof(Vector) / sizeof(float);"
