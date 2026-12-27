# f(z) for z ≠ 0, with guard bits as the relative error of exp(±z²) is about |z|² eps
function _bigfloat_eval(f::F, z::Union{BigFloat,Complex{BigFloat}}) where {F}
    p = precision(BigFloat)
    return _bigfloat_round(setprecision(() -> f(z), BigFloat, p + _guard_bits(z)), p)
end
_guard_bits(z) = 32 + 2 * clamp(exponent(max(abs(real(z)), abs(imag(z)))), 0, 64)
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

# Σₖ (2k-1)!!·vᵏ for k ≥ 1, the asymptotic series of -i·√π·z·w(z) - 1 for v = 1/(2z²)
# (DLMF 7.12.1). Its smallest term is about exp(-|z|²), so it needs |z|² > p + 16 to reach
# precision p.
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

# The continued fraction b₀ - a₁/(b₁ - a₂/(b₂ - …)), bₖ = 2y + 4k + 1, aₖ = 2k(2k-1), which is
# the even part of the one for Γ(1/2, y) (DLMF 8.9.2). It equals 2x/(√π·erfcx(x)) for y = x².
# For y = -x² it diverges, but if stopped early it approximates -x/dawson(x), with a relative
# error down to about exp(-x²).
function _erfc_cfrac(y)
    n = _erfc_cfrac_length(Float64(y), precision(BigFloat))
    y2 = 2y
    t = y2 + (4n + 1)
    for k in n:-1:1
        t = (y2 + (4k - 3)) - (2k * (2k - 1)) / t
    end
    return t
end

# n for a relative error of 2^-p. The error after n steps is about exp(-E), with
# E = m·(x/(x + s) + log((x + s)/√m)), m = 4n, s = √(y + m) or √(-y - m) (from the WKB
# approximation of the Hermite functions).
function _erfc_cfrac_length(y::Float64, p)
    x = sqrt(min(abs(y), 1e300))                        # y may overflow
    n = 1
    while true
        m = 4.0n
        s = sqrt(max(x^2 + copysign(m, y), 0.0))
        m * (x / (x + s) + log((x + s) / sqrt(m))) > (p + 4) * log(2) && return n
        n += 1 + n >> 4
    end
end

# Where `_erfc_cfrac(x^2)` is faster than MPFR's erfc, whose time grows with x at first
_use_erfc_cfrac(x) = x > 0 && 12x^2 > precision(BigFloat)
_erfcx_cfrac(x) = 2x / (sqrt(big(π)) * _erfc_cfrac(x^2))

for (f, mpfrf) in ((:_erf, :mpfr_erf), (:_mpfr_erfc, :mpfr_erfc))
    @eval function $f(x::BigFloat)
        z = BigFloat()
        ccall(($(QuoteNode(mpfrf)), Base.MPFR.libmpfr), Int32,
              (Ref{BigFloat}, Ref{BigFloat}, Int32), z, x, rounding_raw(BigFloat))
        return z
    end
end

# Correctly rounded, like MPFR
function _erfc(x::BigFloat)
    if isfinite(x) && _use_erfc_cfrac(x)
        p = precision(BigFloat)
        y = setprecision(() -> exp(-x^2) * _erfcx_cfrac(x), BigFloat, p + _guard_bits(x))
        # The relative error is a few times 2^-(p+32). In rare cases that leaves the rounding
        # undecided, and MPFR is used instead. This is also the case if y underflows.
        _can_round(y, p + 26, p) && return _bigfloat_round(y, p)
    end
    return _mpfr_erfc(x)
end

# Whether y, with a relative error below 2^-err, determines the result rounded to p bits
_can_round(y::BigFloat, err, p) =
    ccall((:mpfr_can_round, Base.MPFR.libmpfr), Cint,
          (Ref{BigFloat}, Clong, Cint, Cint, Clong),
          y, err, Base.MPFR.MPFRRoundNearest, rounding_raw(BigFloat), p) != 0

function _erfcx(x::BigFloat)
    isnan(x) && return BigFloat(NaN)
    isinf(x) && return x > 0 ? BigFloat(0) : BigFloat(Inf)
    iszero(x) && return BigFloat(1)
    return _bigfloat_eval(x -> _use_erfc_cfrac(x) ? _erfcx_cfrac(x) : exp(x^2) * erfc(x), x)
end

function _dawson(x::BigFloat)
    (isnan(x) || iszero(x)) && return x
    isinf(x) && return copysign(BigFloat(0), x)
    return _bigfloat_eval(x) do x
        # `_erfc_cfrac` needs exp(-x²) < 2^-p, with some margin
        x^2 <= 0.8 * precision(BigFloat) + 16 ? exp(-x^2) * _bigfloat_expsq_integral(x) :
            -x / _erfc_cfrac(-x^2)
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
