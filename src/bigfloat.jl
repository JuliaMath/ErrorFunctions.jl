# f(z) for z ≠ 0. Guard bits cover the relative error of exp(±z²), about |z|² eps.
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
    # Exit when the terms are shrinking (n ≥ r = |x²|) and below eps(exp(r)). Their size is
    # tracked as logterm = log2(rⁿ/n!) in Float64 for speed.
    r = Float64(abs(x2))
    logr = exponent(abs(x2)) + log2(Float64(significand(abs(x2))))     # r may underflow
    logtol = r * log2(ℯ) - precision(BigFloat)
    n, logterm = 0, 0.0
    s = t = x
    while n < r || logterm > logtol
        n += 1
        t *= x2 / n
        s += t / (2n + 1)
        logterm += logr - log2(n)
    end
    return s
end

# Σₖ (2k-1)!!·vᵏ for k ≥ 1 (DLMF 7.12.1), an asymptotic series only usable for small v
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

# Continued fraction for erfcx and dawson, the even part of DLMF 8.9.2 for a = 1/2:
#   y > 0: 2√y/(√π·erfcx(√y))
#   y < 0: -√-y/dawson(√-y), with a relative error of about exp(y) at best
function _erfc_cfrac(y)
    # Choose the number of steps n for a relative error of 2^-p. The error is about exp(-E),
    # where the formula for E is from the WKB approximation of the Hermite functions.
    p = precision(BigFloat)
    yf = Float64(y)
    x = sqrt(min(abs(yf), 1e300))                       # yf may overflow
    n = 1
    while true
        s = sqrt(max(x^2 + copysign(4n, yf), 0.0))
        E = 4n * (x / (x + s) + log((x + s) / (2 * sqrt(n))))
        E > (p + 4) * log(2) && break
        n += 1 + n >> 4
    end
    # b₀ - a₁/(b₁ - a₂/(b₂ - …)) with aₖ = 2k(2k-1), bₖ = 2y + 4k + 1, from the inside out
    y2 = 2y
    t = y2 + (4n + 1)
    for k in n:-1:1
        t = y2 + (4k - 3) - 2k * (2k - 1) / t
    end
    return t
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

function _erfc(x::BigFloat)
    isfinite(x) && _use_erfc_cfrac(x) || return _mpfr_erfc(x)
    return _bigfloat_eval(x -> exp(-x^2) * _erfcx_cfrac(x), x)
end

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
