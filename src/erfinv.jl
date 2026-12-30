@doc raw"""
    erfinv(x)

Compute the inverse error function of a real ``x``, that is

```math
\operatorname{erfinv}(x) = \operatorname{erf}^{-1}(x)
\quad \text{for} \quad x \in \mathbb{R} \, .
```

External links:
[Wikipedia](https://en.wikipedia.org/wiki/Error_function#Inverse_functions).

See also: [`erf(x)`](@ref erf).

# Extended help

## Implementation
- `Float32`/`Float64`: rational functions of ``x^2`` for ``|x| ≤ 15/16``, and
  [`erfcinv(1 - |x|)`](@ref erfcinv) beyond.
- `Float16`: computed in `Float32`.
- `BigFloat`: Newton iterations.
"""
erfinv(x::Real) = _erfinv(float(x))

function _erfinv(x::T) where {T<:Union{Float32,Float64}}
    a = abs(x)
    if a <= T(0.9375)
        c, r = _erfinv_parts(a)
        return copysign(fma(a, c, r), x)
    elseif a < one(T)
        return copysign(_erfcinv_tail(one(T) - a), x)   # 1 - a is exact
    end
    isnan(x) && return x
    a == one(T) && return copysign(T(Inf), x)
    throw(DomainError(a, "`abs(x)` cannot be greater than 1."))
end

_erfinv(x::Float16) = Float16(_erfinv(Float32(x)))


function _erfinv(y::BigFloat)
    isnan(y) && return y
    a = abs(y)
    a > 1 && throw(DomainError(y, "`abs(x)` cannot be greater than 1."))
    a == 1 && return copysign(BigFloat(Inf), y)
    # 1 - |y| is exact for |y| ≥ 1/2; erfcinv is well conditioned there, erfinv is not.
    a > 0.5 && return copysign(erfcinv(1 - a), y)
    return erfinv_newton(y)
end

@doc raw"""
    erfcinv(x)

Compute the inverse error complementary function of a real ``x``, that is

```math
\operatorname{erfcinv}(x) = \operatorname{erfc}^{-1}(x)
\quad \text{for} \quad x \in \mathbb{R} \, .
```

External links:
[Wikipedia](https://en.wikipedia.org/wiki/Error_function#Inverse_functions).

See also: [`erfc(x)`](@ref erfc).

# Extended help

## Implementation
- `Float32`/`Float64`: [`erfinv(1 - x)`](@ref erfinv) for ``1/16 ≤ x ≤ 31/16``,
  corrected for the rounding of ``1 - x``. For smaller ``x``,
  ``\operatorname{erfcinv}(x) = \sqrt{L}\,f(L)`` with ``L = -\log x`` and ``f`` a
  rational function of ``1/\sqrt{L}``; larger ``x`` use
  ``\operatorname{erfcinv}(x) = -\operatorname{erfcinv}(2 - x)``.
- `Float16`: computed in `Float32`.
- `BigFloat`: Newton iterations.
"""
erfcinv(x::Real) = _erfcinv(float(x))

function _erfcinv(y::T) where {T<:Union{Float32,Float64}}
    if y < T(0.0625)
        y > zero(T) && return _erfcinv_tail(y)
    elseif y < T(0.5)
        return _erfcinv_mid(y)
    elseif y <= T(1.9375)
        return _erfinv(one(T) - y)                    # 1 - y is exact
    elseif y < T(2)
        return -_erfcinv_tail(T(2) - y)               # 2 - y is exact
    end
    isnan(y) && return y
    y == zero(T) && return T(Inf)
    y == T(2) && return T(-Inf)
    throw(DomainError(y, "`y` must be in the interval [0, 2]."))
end

# Float32 and Float64 approximations. gen/erfinv.jl fits the rational functions,
# minimizing the relative error of the result.
#
# For 0 ≤ a ≤ 15/16, erfinv(a) = a·(c + q), where c is a constant and q a correction that
# is small next to c. `_erfinv_parts` returns (c, a·q), and `fma(a, c, a·q)` then exposes
# only the correction to rounding. The rational functions are evaluated in w = 1 - a²:
# all of their zeros and poles lie at a² > 1, so all of their coefficients in w are
# positive and their evaluation involves no cancellation.
@inline function _erfinv_parts(a::T) where {T}
    w = fma(-a, a, one(T))
    if a <= T(0.75)
        # erfinv(a)/a = √π/2 + a²·R(w)
        c, clo = erfinv_sqrtpi_2(T)
        R = _ratio(w, erfinv_central_num(T), erfinv_central_den(T))
        return c, a * fma(a * a, R, clo)
    else
        # erfinv(a)/a = g0 + τ·R(w), with g0 = erfinv(a)/a at a² = 3/4 and τ = a² - 3/4
        c, clo = erfinv_mid_g0(T)
        R = _ratio(w, erfinv_mid_num(T), erfinv_mid_den(T))
        return c, a * fma(fma(a, a, -T(0.75)), R, clo)
    end
end

# erfcinv(z) for 1/16 ≤ z < 1/2, as erfinv(1 - z). Here 1 - z = a + δ exactly, and the
# first-order term δ·D, with D = erfinv'(a) = (√π/2)·exp(x²), enters before the final
# rounding. This term is at most 1.3 ulp of the result, so a quadratic in z is accurate
# enough for D: its error changes the result by at most 0.17 ulp. It is faster than `exp`.
@inline function _erfcinv_mid(z::T) where {T}
    a = one(T) - z
    δ = (one(T) - a) - z
    c, r = _erfinv_parts(a)
    D = @inline(evalpoly(z, erfcinv_mid_deriv(T)))
    return fma(a, c, fma(D, δ, r))
end

# erfcinv(z) for 0 < z < 1/16. With L = -log(z) and t = 1/√L, erfcinv(z) = √L·f(t), where
# f is close to 1 and approximated by rational functions of t: f(t) = c + (t - t0)·R(t)
# down to z = 10^-20 for Float64 and over the whole range for Float32, and
# f(t) = 1 + R(t) below.
_erfcinv_tail(z::Float64) = z >= 1e-20 ? _erfcinv_tail_upper(z) : _erfcinv_tail_lower(z)
_erfcinv_tail(z::Float32) = _erfcinv_tail_upper(z)

function _erfcinv_tail_upper(z::T) where {T}
    r, rlo, t = _sqrt_neglog(z)
    t0 = erfcinv_tail_t0(T)
    c, clo = erfcinv_tail_c(T)
    R = _ratio(t, erfcinv_tail_upper_num(T), erfcinv_tail_upper_den(T))
    return fma(r, c, fma(r, fma(t - t0, R, clo), rlo * c))
end

function _erfcinv_tail_lower(z::T) where {T}
    r, rlo, t = _sqrt_neglog(z)
    R = _ratio(t, erfcinv_tail_lower_num(T), erfcinv_tail_lower_den(T))
    return r + fma(r, R, rlo)
end

# r + rlo ≈ √L for L = -log(z), and t = 1/r. With z = m·2^k, 1 ≤ m < 2, L = A + B, where
# A = -k·ln2_hi is exact and B is small. r is √(A + B) rounded, and rlo is the first-order
# correction for that rounding.
@inline function _sqrt_neglog(z::T) where {T}
    ln2_hi, ln2_lo = erfcinv_ln2(T)
    k = T(exponent(z))
    A = -k * ln2_hi
    B = -fma(k, ln2_lo, log(significand(z)))
    r = sqrt(A + B)
    t = inv(r)
    return r, (fma(-r, r, A) + B) * (t / 2), t
end

@inline _ratio(x, num, den) = @inline(evalpoly(x, num)) / @inline(evalpoly(x, den))

# Pairs (hi, lo) are constants split into a rounded value and its rounding error, except
# for `erfcinv_ln2`, whose hi part is shortened so that k·hi is exact for every exponent k.
erfinv_sqrtpi_2(::Type{Float64}) = (0.886226925452758, -3.8332932499128993e-17)
erfinv_central_num(::Type{Float64}) =
    (0.00017920672212968204, 0.00679190329674674, 0.049411381284938084, 0.1025745632337478,
     0.06368401602976259, 0.009331756896718916, 4.083907061137543e-5)
erfinv_central_den(::Type{Float64}) =
    (0.00013791303528678712, 0.008461628903675212, 0.09650913157149432, 0.3325451330755452,
     0.39407952542340413, 0.15363346450258375, 0.014633203488010657)
erfinv_mid_g0(::Type{Float64}) = (1.223610698407615, 8.146146631848506e-18)
erfinv_mid_num(::Type{Float64}) =
    (0.0005617224992881958, 0.08529583967498883, 2.6192784888124208, 25.030671709591275,
     83.5538369075724, 93.0333252775868, 26.120884364006077, 0.22535444162301235)
erfinv_mid_den(::Type{Float64}) =
    (0.00011454702691619906, 0.027269866582344874, 1.2458058973389154, 18.14255547090933,
     99.2233061929752, 209.29992458177438, 155.43341781880426, 29.402387627863156)
erfcinv_mid_deriv(::Type{Float64}) =
    (5.751261384124015, -23.87256253881106, 29.83675640848487)
erfcinv_ln2(::Type{Float64}) = (0.6931471805598903, 5.497923018708371e-14)
erfcinv_tail_t0(::Type{Float64}) = 0.37396018569021433
erfcinv_tail_c(::Type{Float64}) = (0.8880279032157402, 1.5883968280189635e-17)
erfcinv_tail_upper_num(::Type{Float64}) =
    (-0.2994737694321798, -14.347408400762157, -177.30426485151187, -731.1181902191412,
     -1005.4510018943965, -664.0979274393126, -428.6705146471419, -0.176792421718313)
erfcinv_tail_upper_den(::Type{Float64}) =
    (1.0, 45.28795698213447, 487.83735729887, 1585.4520393794116, 1932.3177729854442,
     1957.0537832844038, 1032.0498539515372, 485.7389513572381)
erfcinv_tail_lower_num(::Type{Float64}) =
    (1.5192333238141063e-6, -0.0014162212026959504, -3.317851271341957, -425.67029384260934,
     -14567.30360133756, -163571.02646712505, -578098.3843416927, -436827.70051228977)
erfcinv_tail_lower_den(::Type{Float64}) =
    (1.0, 171.53848282613424, 7638.214559789282, 116837.48249675582, 647232.964559179,
     1.2219368367726314e6, 806655.7185825603, 485981.09220302186)

erfinv_sqrtpi_2(::Type{Float32}) = (0.88622695f0, -2.66232f-8)
erfinv_central_num(::Type{Float32}) =
    (0.014003522f0, 0.115379445f0, 0.100144275f0, 0.0024864418f0)
erfinv_central_den(::Type{Float32}) =
    (0.01320935f0, 0.23405145f0, 0.5497842f0, 0.20295502f0)
erfinv_mid_g0(::Type{Float32}) = (1.2236106f0, 5.883547f-8)
erfinv_mid_num(::Type{Float32}) =
    (0.028337149f0, 1.2649472f0, 8.228755f0, 8.974401f0, 0.313507f0)
erfinv_mid_den(::Type{Float32}) =
    (0.0067928387f0, 0.5730911f0, 7.429288f0, 21.637548f0, 12.164406f0)
erfcinv_mid_deriv(::Type{Float32}) =
    (5.751261f0, -23.872562f0, 29.836756f0)
erfcinv_ln2(::Type{Float32}) = (0.69314575f0, 1.4286068f-6)
erfcinv_tail_t0(::Type{Float32}) = 0.34948048f0
erfcinv_tail_c(::Type{Float32}) = (0.8982554f0, 1.696339f-8)
erfcinv_tail_upper_num(::Type{Float32}) =
    (-0.2914171f0, -5.0919766f0, -19.451256f0, -13.167293f0, -0.4822186f0)
erfcinv_tail_upper_den(::Type{Float32}) =
    (1.0f0, 14.75025f0, 38.04978f0, 23.818216f0, 18.103521f0)

_erfcinv(y::Float16) = Float16(_erfcinv(Float32(y)))


function _erfcinv(y::BigFloat)
    isnan(y) && return y
    0 <= y <= 2 || throw(DomainError(y, "`y` must be in the interval [0, 2]."))
    y == 0 && return BigFloat(Inf)
    y == 2 && return BigFloat(-Inf)
    # 1 - y and 2 - y are exact in these ranges
    y > 1.5 && return -erfcinv(2 - y)
    y >= 0.5 && return erfinv(1 - y)
    return erfcinv_newton(y)
end

# Newton iterations for the BigFloat inverses. Each runs with guard bits and stops once a
# step falls below half an ulp at the caller's precision; the guard bits keep rounding
# errors in the residual well below that threshold. Arguments are restricted to ranges
# where the inverse is well conditioned.
const NEWTON_GUARD_BITS = 32
const NEWTON_MAXITER = 100

newton_not_converged(f, y) =
    error("Newton iteration for $f did not converge for y = $y; please report this as a bug")

# x with erf(x) = y, for |y| ≤ 1/2
function erfinv_newton(y::BigFloat)
    p = precision(BigFloat)
    x = setprecision(BigFloat, p + NEWTON_GUARD_BITS) do
        x = BigFloat(erfinv(Float64(y)))
        for _ in 1:NEWTON_MAXITER
            Δx = (erf(x) - y) * exp(x^2) * (sqrtπ / 2)
            x -= Δx
            abs(Δx) <= ldexp(abs(x), -p - 1) && return x
        end
        newton_not_converged(erfinv, y)
    end
    return BigFloat(x; precision = p)
end

# x with erfc(x) = y, for 0 < y < 1/2. The iteration is on log(erfc(x)), which is close to
# -x^2, so it converges quickly even when y is far below floatmin(Float64).
function erfcinv_newton(y::BigFloat)
    p = precision(BigFloat)
    x = setprecision(BigFloat, p + NEWTON_GUARD_BITS) do
        xfloat = erfcinv(Float64(y))
        x = if isfinite(xfloat)
            BigFloat(xfloat)
        else
            # Float64(y) underflowed. erfc(x) ≈ exp(-x²)/(x√π) gives x² + log(x) = L.
            L = -log(y * sqrtπ)
            sqrt(L - log(L) / 2)
        end
        logy = log(y)
        for _ in 1:NEWTON_MAXITER
            e = erfc(x)
            Δx = (log(e) - logy) * e * exp(x^2) * (sqrtπ / 2)
            x += Δx
            abs(Δx) <= ldexp(abs(x), -p - 1) && return x
        end
        newton_not_converged(erfcinv, y)
    end
    return BigFloat(x; precision = p)
end
