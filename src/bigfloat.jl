for (f, mpfrf) in ((:_erf, :mpfr_erf), (:_erfc, :mpfr_erfc))
    @eval function $f(x::BigFloat)
        z = BigFloat()
        ccall(($(QuoteNode(mpfrf)), Base.MPFR.libmpfr), Int32,
              (Ref{BigFloat}, Ref{BigFloat}, Int32), z, x, ROUNDING_MODE[])
        return z
    end
end

# MPFR has no erfcx; small x uses exp(x^2)*erfc(x) and large x the asymptotic series
# DLMF 7.12.1.
function _erfcx(x::BigFloat)
    isnan(x) && return BigFloat(NaN)
    isinf(x) && return x > 0 ? BigFloat(0) : BigFloat(Inf)
    p = precision(BigFloat)
    # The asymptotic series reaches precision `p` once x^2 exceeds about (p + 2)*log(2).
    # Switching to it at x^2 = p + 16 keeps exp(x^2) far from MPFR's exponent limits,
    # including the ±2^30 range used when `long` is 32 bits.
    if x <= sqrt(p + 16)
        # The relative rounding error in x^2 is multiplied by x^2 in exp(x^2);
        # guard bits cover that loss. For x < -2^64, exp(x^2) overflows anyway.
        guard = 8 + 2 * (iszero(x) ? 0 : clamp(exponent(x), 0, 64))
        y = setprecision(BigFloat, p + guard) do
            exp(x^2) * erfc(x)
        end
        return BigFloat(y; precision = p)
    else
        # The terms decrease while 2k+1 < 2x^2, and the smallest one is about
        # sqrt(2)*exp(-x^2) < 2^-(p+1) since x^2 > p + 16.
        ϵ = eps(BigFloat)/4
        v = 1/(2*x*x)
        k = 1
        s = w = -k*v
        while abs(w) > ϵ
            k += 2
            w *= -k*v
            s += w
        end
        return (1+s)/(x*sqrtπ)
    end
end

# Complex arguments use the trapezoidal rules of faddeeva.jl, with the step and the number of
# nodes chosen from the precision.

_sincospi(x::BigFloat) = sincospi(x)

function _expmsq_mul(x::BigFloat, y::BigFloat, v::Complex{BigFloat})
    e = exp((y - x) * (y + x))
    iszero(e) && return zero(v)
    # The product is exact, so the phase is accurate however large it is
    s, c = sincos(setprecision(() -> -2 * x * y, BigFloat, precision(x) + precision(y)))
    a, b = reim(Complex(c, s) * v)
    return Complex(iszero(a) ? a : e * a, iszero(b) ? b : e * b)    # e may be Inf
end

# With H = π/h, the relative error is about exp(-H²) from the step h and exp(-(N·h)²) from
# truncating the sum after N nodes. Both are below 2^-precision.
function _w_parts(x::BigFloat, y::BigFloat)
    P = precision(BigFloat)
    zQ, mQ = Complex(big(0.0)), Complex(big(-1.0))
    exponent(x + y) > P && return _w_asymptotic(x, y), zQ, mQ, false
    H = sqrt(P * log(2))
    c = ceil(Int, H / π)                                    # 1/h
    N = ceil(Int, H * c) + 1
    f = setprecision(BigFloat, max(P, precision(x) + 64)) do
        xc = x * c
        xc - round(xc)                                      # x/h modulo 1, exact
    end
    mid = abs(f) <= 0.25
    h = 1 / big(c)
    t0 = mid ? h / 2 : big(0.0)
    # Each weight is the last one times q, and q changes by the factor exp(-2h²)
    g, q, dq = 2h / π * exp(-t0^2), exp(-h * (2t0 + h)), exp(-2h^2)
    weights = Vector{BigFloat}(undef, N)
    for n in 1:N
        weights[n] = g
        g *= q
        q *= dq
    end
    mid || (weights[1] /= 2)
    R = _w_sum(x, y, t0, h, weights)
    y >= c * big(π) && return R, zQ, mQ, false
    return R, _w_pole(f, c * y, mid)..., true
end

# Guard bits for the rounding errors of the sums and of exp(-z²), whose relative error is
# the absolute error of Re(-z²). Beyond 2^64, exp overflows or underflows.
function _bigfloat_guard(z::Complex{BigFloat})
    r = (imag(z) - real(z)) * (imag(z) + real(z))
    return 16 + 2 * ndigits(precision(BigFloat); base = 2) +
           (iszero(r) ? 0 : clamp(exponent(r), 0, 64))
end

_absmax(z::Complex) = max(abs(real(z)), abs(imag(z)))
_round(z::Complex, p) =
    Complex(BigFloat(real(z); precision = p), BigFloat(imag(z); precision = p))

# kernel(z), whose terms cancel where the result is much smaller than 2^scale, as it is near
# the zeros of the functions. More guard bits then make up for the loss.
function _bigfloat_eval(kernel::F, z::Complex{BigFloat}, scale) where {F}
    p = precision(BigFloat)
    guard = _bigfloat_guard(z)
    extra = 16
    while true
        w = setprecision(() -> kernel(z), BigFloat, p + guard + extra)
        isfinite(w) || return _round(w, p)
        loss = iszero(w) ? p + extra : scale - exponent(_absmax(w))
        loss <= extra && return _round(w, p)
        extra = loss + 16
    end
end

function _faddeeva(z::Complex{BigFloat})
    isfinite(z) || return Complex{BigFloat}(_faddeeva(ComplexF64(z)))
    iszero(real(z)) && return Complex(erfcx(imag(z)), real(z))
    return _bigfloat_eval(_w_trapezoidal, z, -max(exponent(_absmax(z)), 0))
end

function _erfc(z::Complex{BigFloat})
    isfinite(z) || return Complex{BigFloat}(_erfc(ComplexF64(z)))
    x, y = reim(z)
    iszero(x) && return Complex(big(1.0), -erfi(y))
    iszero(y) && return Complex(erfc(x), -y)
    p = precision(BigFloat)
    w = setprecision(() -> _expmsq_mul(x, y, _erfcx(z)), BigFloat, p + _bigfloat_guard(z))
    return _round(w, p)
end

function _erf(z::Complex{BigFloat})
    isfinite(z) || return Complex{BigFloat}(_erf(ComplexF64(z)))
    x, y = reim(z)
    iszero(y) && return Complex(erf(x), y)
    iszero(x) && return Complex(x, erfi(y))
    scale = min(exponent(_absmax(z)), 0)
    return x < 0 ? -_bigfloat_eval(_erf_kernel, -z, scale) :
                   _bigfloat_eval(_erf_kernel, z, scale)
end

function _erf_kernel(z::Complex{BigFloat})
    x, y = reim(z)
    iz = Complex(-y, x)
    abs2(z) < 1 || return 1 - _expmsq_mul(x, y, _w_trapezoidal(iz))
    S = 2 / sqrt(big(π)) * _bigfloat_S(iz)  # erf(z) = -i·erfi(iz)
    return Complex(imag(S), -real(S))
end

function _dawson(z::Complex{BigFloat})
    isfinite(z) || return Complex{BigFloat}(_dawson(ComplexF64(z)))
    x, y = reim(z)
    iszero(y) && return Complex(dawson(x), abs(x) < 0.924138873004591767 ? y : -y)
    scale = -abs(exponent(_absmax(z)))
    w = y < 0 ? -_bigfloat_eval(_dawson_kernel, -z, scale) :
                _bigfloat_eval(_dawson_kernel, z, scale)
    return iszero(x) ? Complex(x, imag(w)) : w          # preserves the sign of zero
end

function _dawson_kernel(z::Complex{BigFloat})
    x, y = reim(z)
    abs2(z) < 1 && return _expmsq_mul(x, y, _bigfloat_S(z))
    # dawson(z) = (i√π/2)·(exp(-z²) - w(z))
    v = sqrt(big(π)) / 2 * (_expmsq_mul(x, y, Complex(big(1.0))) - _w_trapezoidal(z))
    return Complex(-imag(v), real(v))
end
