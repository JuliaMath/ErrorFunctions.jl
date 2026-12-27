# f(z) for z ≠ 0, with guard bits as the relative error of exp(±z²) is about |z|² eps
function _bigfloat_eval(f::F, z::Union{BigFloat,Complex{BigFloat}}) where {F}
    p = precision(BigFloat)
    guard = 32 + 2 * clamp(exponent(max(abs(real(z)), abs(imag(z)))), 0, 64)
    return _bigfloat_round(setprecision(() -> f(z), BigFloat, p + guard), p)
end
_bigfloat_round(x::BigFloat, p) = BigFloat(x; precision = p)
_bigfloat_round(z::Complex, p) =
    Complex(_bigfloat_round(real(z), p), _bigfloat_round(imag(z), p))

# ∫₀ˣ exp(t²) dt = Σₙ x^(2n+1)/(n!(2n+1)) = (√π/2)·erfi(x)
function _bigfloat_expsq_integral(x)
    x2 = x * x
    iszero(x2) && return x
    # The terms grow until n = r = |x²|. They are negligible once l = log2(rⁿ/n!) is below
    # log2(eps·exp(r)), which is much cheaper to track than to compare BigFloats.
    r = Float64(abs(x2))
    log2r = exponent(abs(x2)) + log2(Float64(significand(abs(x2))))     # r may underflow
    lmin = r * log2(ℯ) - precision(BigFloat)
    n, l = 0, 0.0
    s = t = x
    while n < r || l > lmin
        n += 1
        t *= x2 / n
        s += t / (2n + 1)
        l += log2r - log2(n)
    end
    return s
end

# Σₖ (2k-1)!!·vᵏ for k ≥ 1, the asymptotic series of 2x·dawson(x) - 1 for v = 1/(2x²) and
# √π·x·erfcx(x) - 1 for v = -1/(2x²) (DLMF 7.12.1). Its smallest term is about exp(-|x|²), so
# it needs |x|² > p + 16 to reach precision p.
function _double_factorial_series(v)
    ϵ = eps(BigFloat)
    k = 1
    s = w = v
    while abs(w) > ϵ
        k += 2
        w *= k * v
        s += w
    end
    return s
end

for (f, mpfrf) in ((:_erf, :mpfr_erf), (:_erfc, :mpfr_erfc))
    @eval function $f(x::BigFloat)
        z = BigFloat()
        ccall(($(QuoteNode(mpfrf)), Base.MPFR.libmpfr), Int32,
              (Ref{BigFloat}, Ref{BigFloat}, Int32), z, x, rounding_raw(BigFloat))
        return z
    end
end

# Switching to the asymptotic series at x² = p + 16 also keeps exp(x²) far from MPFR's
# exponent limits, including the ±2^30 range used when `long` is 32 bits.
function _erfcx(x::BigFloat)
    isnan(x) && return BigFloat(NaN)
    isinf(x) && return x > 0 ? BigFloat(0) : BigFloat(Inf)
    iszero(x) && return BigFloat(1)
    if x > 0 && x^2 > precision(BigFloat) + 16
        # Needs no guard bits, and BigFloat operations are slower inside `setprecision`
        return (1 + _double_factorial_series(-1 / (2x^2))) / (sqrt(big(π)) * x)
    end
    return _bigfloat_eval(x -> exp(x^2) * erfc(x), x)
end

function _dawson(x::BigFloat)
    (isnan(x) || iszero(x)) && return x
    isinf(x) && return copysign(BigFloat(0), x)
    return _bigfloat_eval(x) do x
        x^2 <= precision(BigFloat) + 16 ? exp(-x^2) * _bigfloat_expsq_integral(x) :
            (1 + _double_factorial_series(1 / (2x^2))) / (2x)
    end
end

function _erfi(x::BigFloat)
    (isnan(x) || iszero(x) || isinf(x)) && return x
    return _bigfloat_eval(x -> 2 / sqrt(big(π)) * exp(x^2) * dawson(x), x)
end

# Without guard bits. `_erf_kernel` is for Re z ≥ 0, and `_dawson_kernel` for Im z ≥ 0.
_erfc_kernel(z) = _expmsq_mul(z, _w_trapezoidal(im * z))
_erf_kernel(z) = abs2(z) < 1 ? -im * (2 / sqrt(big(π)) * _bigfloat_expsq_integral(im * z)) :
                               1 - _erfc_kernel(z)
_dawson_kernel(z) = abs2(z) < 1 ? _expmsq_mul(z, _bigfloat_expsq_integral(z)) :
                    im * (sqrt(big(π)) / 2 * (_expmsq_mul(z, one(z)) - _w_trapezoidal(z)))

function _faddeeva(z::Complex{BigFloat})
    isfinite(z) || return Complex{BigFloat}(_faddeeva(ComplexF64(z)))
    iszero(real(z)) && return Complex(erfcx(imag(z)), real(z))
    return _bigfloat_eval(_w_trapezoidal, z)
end

function _erfc(z::Complex{BigFloat})
    isfinite(z) || return Complex{BigFloat}(_erfc(ComplexF64(z)))
    x, y = reim(z)
    iszero(x) && return Complex(big(1.0), -erfi(y))
    iszero(y) && return Complex(erfc(x), -y)
    return _bigfloat_eval(_erfc_kernel, z)
end

function _erf(z::Complex{BigFloat})
    isfinite(z) || return Complex{BigFloat}(_erf(ComplexF64(z)))
    x, y = reim(z)
    iszero(y) && return Complex(erf(x), y)
    iszero(x) && return Complex(x, erfi(y))
    return x < 0 ? -_bigfloat_eval(_erf_kernel, -z) : _bigfloat_eval(_erf_kernel, z)
end

function _dawson(z::Complex{BigFloat})
    isfinite(z) || return Complex{BigFloat}(_dawson(ComplexF64(z)))
    x, y = reim(z)
    iszero(y) && return Complex(dawson(x), abs(x) < 0.924138873004591767 ? y : -y)
    iszero(x) && return _bigfloat_eval(z -> Complex(x, sqrt(big(π)) / 2 * exp(y^2) * erf(y)), z)
    return y < 0 ? -_bigfloat_eval(_dawson_kernel, -z) : _bigfloat_eval(_dawson_kernel, z)
end
