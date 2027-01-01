# Shared derivative kernels for AD package extensions.

# exp(s·x²) for s = ±1. The rounding error of x² is magnified by x² in exp, so x² is split
# into hi + lo exactly and exp(s·lo) ≈ 1 + s·lo.
_exp_x2(x::Number, s) = exp(s * x^2)
_exp_x2(z::Complex, s) = _expmsq(s < 0 ? z : im * z)

# Keep the split square and phase through nested differentiation. In particular,
# complex ^2 and exp can both lose partials on the axes with ForwardDiff 0.10.
_expmsq(z::Complex{T}) where {T<:Union{Float32,Float64}} = _expmsq_mul(z, one(z))
_expmsq(z::Complex{Float16}) = Complex{Float16}(_expmsq(Complex{Float32}(z)))
function _expmsq(z::Complex{BigFloat})
    (iszero(z) || !isfinite(z)) && return exp(-z * z)
    return _bigfloat_eval(t -> _expmsq_mul(t, one(t)), z)
end
_deriv1(::typeof(_expmsq), z::Complex, Ω) = -2 * (z * Ω)

function _exp_x2(x::AbstractFloat, s)
    hi = x * x
    isfinite(hi) || return exp(s * hi)
    lo = fma(x, x, -hi)
    return exp(s * hi) * (1 + s * lo)
end

_deriv1(::typeof(erf), x::Number) = 2 * _exp_x2(float(x), -1) * invsqrtπ
_deriv1(::typeof(erfc), x::Number) = -_deriv1(erf, x)
_deriv1(::typeof(erfi), x::Number) = 2 * _exp_x2(float(x), 1) * invsqrtπ
_deriv1(::typeof(logerfc), x::Real) = -2 * (invsqrtπ / erfcx(x))
_deriv1(f::Union{typeof(erf),typeof(erfc),typeof(erfi),typeof(logerfc)}, x, _) = _deriv1(f, x)

_deriv1(::typeof(erfcx), x::Number, Ω) = _erfcx_deriv(float(x), Ω)
_deriv1(::typeof(dawson), x::Number, Ω) = _dawson_deriv(float(x), Ω)
_deriv1(::typeof(faddeeva), z::Number, Ω) = _faddeeva_deriv(complex(float(z)), Ω)
_deriv1(::typeof(erfcinv), x::Real, Ω) = _erfcinv_deriv(x, Ω)
_deriv1(::typeof(erfinv), x::Real, Ω) = _erfinv_deriv(x, Ω)
_deriv1(::typeof(logerfcx), x::Real, Ω) = _logerfcx_deriv(x, Ω)

_deriv2(::typeof(erf), x::Real, y::Real) = (_deriv1(erfc, x), _deriv1(erf, y))
_deriv2(::typeof(logerf), x::Real, y::Real) = _logerf_deriv(x, y)

_deriv2_x(::typeof(erf), x::Real, ::Real) = _deriv1(erfc, x)
_deriv2_y(::typeof(erf), ::Real, y::Real) = _deriv1(erf, y)
_deriv2_x(::typeof(logerf), x::Real, y::Real) = first(_logerf_deriv(x, y))
_deriv2_y(::typeof(logerf), x::Real, y::Real) = last(_logerf_deriv(x, y))

# In the algebraic tail, z·w(z) ~ i/√π·(1 + S) and 2z·dawson(z) ~ 1 + S.
# Sum S directly, relative to its first term, instead of subtracting the leading 1.
function _deriv_tail(z::Complex{T}) where {T}
    u = inv(z)
    v = u * u / 2     # ^2 can treat Complex{Dual} on the real axis as real
    return _double_factorial_series(v, eps(T) * abs(v))
end

function _faddeeva_deriv(z::Complex{T}, w) where {T}
    isinf(z) && iszero(w) && return -zero(w)
    x, y = reim(z)
    if abs2(z) > precision(T) + 16 && (y >= 0 || abs(x) >= abs(y))
        d = -2 * T(invsqrtπ) * im * _deriv_tail(z)
        # w(z) = 2exp(-z²) - w(-z) below the real axis.
        y < 0 && return d - 4 * (z * _expmsq(z))
        # On the real axis the exponentially small real component is still resolvable.
        return iszero(y) ? d - 2 * (x * _exp_x2(x, -1)) : d
    end
    return 2 * (im * T(invsqrtπ) - z * w)
end

_erfcx_deriv(z::Complex, E) = im * _faddeeva_deriv(im * z, E)

function _dawson_deriv(z::Complex{T}, D) where {T}
    isinf(z) && iszero(D) && return -zero(D)
    x, y = reim(z)
    if abs2(z) > precision(T) + 16 && abs(x) >= abs(y)
        d = -_deriv_tail(z)
        # dawson(z) = i√π/2·(exp(-z²) - w(z)) and dawson is odd.
        return iszero(y) ? d : d - im * copysign(T(sqrtπ), y) * (z * _expmsq(z))
    end
    return muladd(-2z, D, one(D))
end

# Near x = 1 use the smooth exponential directly: differentiating min(x, 2 - x)
# and abs(Ω) at their common kink can give inconsistent one-sided derivatives.
# In the tails exp would magnify the error of Ω by 2Ω², so use erfcx(|Ω|)/erfc(|Ω|).
function _erfcinv_deriv(x::Real, Ω)
    xf = float(x)
    z = min(xf, 2 - xf)
    z >= oftype(z, 0.5) && return -(sqrtπ * (_exp_x2(Ω, 1) / 2))
    iszero(z) && return oftype(Ω, -Inf)
    return -((sqrtπ * erfcx(abs(Ω)) / 2) / z)
end

# For |x| > 1/2, 1 - |x| = erfc(|Ω|) is exact.
_erfinv_deriv(x::Real, Ω) = -_erfcinv_deriv(1 - abs(float(x)), Ω)

# logerfcx'(x) = 2x - 2/(√π·erfcx(x)) cancels for large x > 0, where erfcx'(x)/erfcx(x)
# (or its asymptotic limit -1/x once 1/x² ≪ eps) is used instead
function _logerfcx_deriv(x::Real, Ω)
    xf = float(x)
    xf < zero(xf) && return 2 * muladd(-exp(-Ω), invsqrtπ, xf)
    return _logerfcx_deriv_pos(xf)
end

function _logerfcx_deriv_pos(xf::Real)
    xf > 4 / sqrt(eps(one(xf))) && return -inv(xf)
    E = erfcx(xf)
    return _erfcx_deriv(xf, E) / E
end

# erfcx'(x) is subnormal in Float16 for large x, so the quotient is formed in Float32
_logerfcx_deriv(x::Float16, Ω::Float16) = Float16(_logerfcx_deriv(Float32(x), Float32(Ω)))

function _logerf_deriv(a::Real, b::Real)
    af, bf = promote(float(a), float(b))
    return _logerf_deriv_promoted(af, bf)
end

_logerf_deriv_promoted(a::Float16, b::Float16) =
    Float16.(_logerf_deriv_promoted(Float32(a), Float32(b)))

function _logerf_deriv_promoted(a::T, b::T) where {T<:Real}
    a > b && throw(DomainError((a, b), "`a` cannot be greater than `b`."))
    if a < zero(T) && b < zero(T)
        du, dv = _logerf_deriv_pos(-b, -a)
        return (-dv, -du)
    elseif a > zero(T) && b > zero(T)
        return _logerf_deriv_pos(a, b)
    elseif a == b
        return (oftype(a, -Inf), oftype(b, Inf))
    end
    h = b - a
    h < 3 * cbrt(sqrt(eps(one(a)))) && return _logerf_deriv_gauss(a, b, h)
    E = erf(a, b)
    return (-_deriv1(erf, a) / E, _deriv1(erf, b) / E)
end

function _logerf_deriv_gauss(a::T, b::T, h::T) where {T<:Real}
    m = a + h / 2
    s = (h / 2) * sqrt(oftype(m, 3) / 5)
    I = (5 * (_exp_x2(m - s, -1) + _exp_x2(m + s, -1)) + 8 * _exp_x2(m, -1)) / 18
    return (-(_exp_x2(a, -1) / I) / h, (_exp_x2(b, -1) / I) / h)
end

# Partials of log(erfc(a) - erfc(b)) for 0 < a ≤ b. With Δ = log(erfc(b)/erfc(a)) < 0,
# erfc(a) - erfc(b) = erfc(a)·(-expm1(Δ)) = erfc(b)·(-expm1(Δ))/exp(Δ), avoiding the
# cancellation of -a² - logerf(a, b) and underflow of erfc in the tails.
function _logerf_deriv_pos(a::T, b::T) where {T<:Real}
    if a == b
        isinf(a) && return (oftype(a, NaN), oftype(b, NaN))
        return (oftype(a, -Inf), oftype(b, Inf))
    elseif a < oftype(a, 0.5)
        h = b - a
        h < 3 * cbrt(sqrt(eps(one(a)))) && return _logerf_deriv_gauss(a, b, h)
        if b <= one(b)
            E = erf(a, b)
            return (-_deriv1(erf, a) / E, _deriv1(erf, b) / E)
        end
    end
    ea = erfcx(a)
    isinf(b) && return (-2 * (invsqrtπ / ea), zero(b))
    eb = erfcx(b)
    Δ = a < oftype(a, 0.5) ? logerfc(b) - logerfc(a) : _logerf_tail_delta(a, b, ea, eb)
    d = -expm1(Δ)
    return (-2 * (invsqrtπ / (ea * d)), 2 * (exp(Δ) * invsqrtπ / (eb * d)))
end

function _logerf_tail_delta(a::T, b::T, ea::T, eb::T) where {T<:Real}
    h = b - a
    m = a + h / 2
    # When b - a is small, log(eb / ea) loses precision; integrate logerfcx' by 3-point Gauss.
    dlog = if h < 4 * cbrt(sqrt(eps(one(a)))) * m
        s = (h / 2) * sqrt(oftype(m, 3) / 5)
        g1 = _logerfcx_deriv_pos(m - s)
        gm = _logerfcx_deriv_pos(m)
        g2 = _logerfcx_deriv_pos(m + s)
        h * (5 * (g1 + g2) + 8 * gm) / 18
    else
        log(eb / ea)
    end
    return muladd(-h, a + b, dlog)
end
