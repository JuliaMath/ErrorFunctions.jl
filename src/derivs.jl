# Shared derivative kernels for AD package extensions.

# exp(s·x²) for s = ±1. The rounding error of x² is magnified by x² in exp, so x² is split
# into hi + lo exactly and exp(s·lo) ≈ 1 + s·lo.
_exp_x2(x::Number, s) = exp(s * x^2)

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
_deriv1(::typeof(faddeeva), z::Number, Ω) = 2 * (im * oftype(real(Ω), invsqrtπ) - z * Ω)
_deriv1(::typeof(erfcinv), x::Real, Ω) = _erfcinv_deriv(x, Ω)
_deriv1(::typeof(erfinv), x::Real, Ω) = _erfinv_deriv(x, Ω)
_deriv1(::typeof(logerfcx), x::Real, Ω) = _logerfcx_deriv(x, Ω)

_deriv2(::typeof(erf), x::Real, y::Real) = (_deriv1(erfc, x), _deriv1(erf, y))
_deriv2(::typeof(logerf), x::Real, y::Real) = _logerf_deriv(x, y)

_deriv2_x(::typeof(erf), x::Real, ::Real) = _deriv1(erfc, x)
_deriv2_y(::typeof(erf), ::Real, y::Real) = _deriv1(erf, y)
_deriv2_x(::typeof(logerf), x::Real, y::Real) = first(_logerf_deriv(x, y))
_deriv2_y(::typeof(logerf), x::Real, y::Real) = last(_logerf_deriv(x, y))

# -√π/2·exp(Ω²). exp would magnify the error of Ω by 2Ω², so this uses exp(Ω²) = erfcx(|Ω|)/z
# with z = erfc(|Ω|), which is x or 2 - x.
function _erfcinv_deriv(x::Real, Ω)
    xf = float(x)
    z = min(xf, 2 - xf)
    iszero(z) && return oftype(Ω, -Inf)
    return -(sqrtπ * (erfcx(abs(Ω)) / z) / 2)
end

# For |x| > 1/2, 1 - |x| = erfc(|Ω|) is exact and avoids magnifying the error of Ω in exp(Ω²).
function _erfinv_deriv(x::Real, Ω)
    ax = abs(float(x))
    ax > oftype(ax, 0.5) && return -_erfcinv_deriv(one(ax) - ax, Ω)
    return sqrtπ * (_exp_x2(Ω, 1) / 2)
end

# logerfcx'(x) = 2x - 2/(√π·erfcx(x)) cancels for large x > 0, where erfcx'(x)/erfcx(x) is
# used instead
function _logerfcx_deriv(x::Real, Ω)
    xf = float(x)
    xf < zero(xf) && return 2 * muladd(-exp(-Ω), invsqrtπ, xf)
    E = erfcx(xf)
    iszero(E) && return -zero(xf)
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
    if a < zero(T) && b < zero(T)
        du, dv = _logerf_deriv_pos(-b, -a)
        return (-dv, -du)
    elseif a > zero(T) && b > zero(T)
        return _logerf_deriv_pos(a, b)
    elseif a == b
        return (oftype(a, -Inf), oftype(b, Inf))
    else
        E = erf(a, b)
        return (-_deriv1(erf, a) / E, _deriv1(erf, b) / E)
    end
end

# Partials of log(erfc(a) - erfc(b)) for 0 < a ≤ b. With Δ = log(erfc(b)/erfc(a)) < 0,
# erfc(a) - erfc(b) = erfc(a)·(-expm1(Δ)) = erfc(b)·(-expm1(Δ))/exp(Δ), avoiding the
# cancellation of -a² - logerf(a, b) and underflow of erfc in the tails.
function _logerf_deriv_pos(a::T, b::T) where {T<:Real}
    if a == b
        isinf(a) && return (oftype(a, NaN), oftype(b, NaN))
        return (oftype(a, -Inf), oftype(b, Inf))
    elseif a < oftype(a, 0.5) && b <= one(b)
        E = erf(a, b)
        return (-_deriv1(erf, a) / E, _deriv1(erf, b) / E)
    end
    ea = erfcx(a)
    isinf(b) && return (-2 * (invsqrtπ / ea), zero(b))
    eb = erfcx(b)
    Δ = a < oftype(a, 0.5) ? logerfc(b) - logerfc(a) : _logerf_tail_delta(a, b, ea, eb)
    d = -expm1(Δ)
    return (-2 * (invsqrtπ / (ea * d)), 2 * (exp(Δ) * invsqrtπ / (eb * d)))
end

_logerf_tail_delta(a::Real, b::Real, ea, eb) = muladd(a - b, a + b, log(eb / ea))

function _logerf_tail_delta(a::T, b::T, ea::T, eb::T) where {T<:AbstractFloat}
    h = b - a
    m = (a + b) / 2
    # When b - a is small, log(eb / ea) loses precision; integrate logerfcx' by 3-point Gauss.
    dlog = if h < 4 * cbrt(sqrt(eps(T))) * m
        s = (h / 2) * sqrt(T(3) / 5)
        x1, x2 = m - s, m + s
        e1, em, e2 = erfcx(x1), erfcx(m), erfcx(x2)
        g1 = _erfcx_deriv(x1, e1) / e1
        gm = _erfcx_deriv(m, em) / em
        g2 = _erfcx_deriv(x2, e2) / e2
        h * (5 * (g1 + g2) + 8 * gm) / 18
    else
        log(eb / ea)
    end
    return muladd(-h, a + b, dlog)
end
