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

# Implementation
- `Float64`: rational functions of ``x^2`` for ``|x| ≤ 15/16``, and
  [`erfcinv(1 - |x|)`](@ref erfcinv) beyond.
- `Float32`: rational approximants tabulated in Blair, Edwards & Johnson, Math. Comp. 30
  (1976), 827–830.
- `Float16`: computed in `Float32`.
- `BigFloat`: Newton iterations.
"""
erfinv(x::Real) = _erfinv(float(x))

function _erfinv(x::Float64)
    a = abs(x)
    if a <= 0.9375
        c, r = _erfinv_parts(a)
        return copysign(fma(a, c, r), x)
    elseif a < 1.0
        return copysign(_erfcinv_tail(1.0 - a), x)   # 1 - a is exact
    end
    isnan(x) && return x
    a == 1.0 && return copysign(Inf, x)
    throw(DomainError(a, "`abs(x)` cannot be greater than 1."))
end

function _erfinv(x::Float32)
    a = abs(x)
    if a > 1f0
        throw(DomainError(a, "`abs(x)` cannot be greater than 1."))
    elseif a == 1f0
        return copysign(Inf32, x)
    elseif a <= 0.75f0 # Table 10 in Blair et al.
        t = x*x - 0.5625f0
        return x * @evalpoly(t, -0.13095_99674_22f2,
                               0.26785_22576_0f2,
                              -0.92890_57365f1) /
                   @evalpoly(t, -0.12074_94262_97f2,
                               0.30960_61452_9f2,
                              -0.17149_97799_1f2,
                               0.1f1)
    elseif a <= 0.9375f0 # Table 29 in Blair et al.
        t = x*x - 0.87890625f0
        return x * @evalpoly(t, -0.12402_56522_1f0,
                               0.10688_05957_4f1,
                              -0.19594_55607_8f1,
                               0.42305_81357f0) /
                   @evalpoly(t, -0.88276_97997f-1,
                               0.89007_43359f0,
                              -0.21757_03119_6f1,
                               0.1f1)
    else # Table 50 in Blair et al.
        t = inv(sqrt(-log1p(-a)))
        return @evalpoly(t, 0.15504_70003_116f0,
                          0.13827_19649_631f1,
                          0.69096_93488_87f0,
                         -0.11280_81391_617f1,
                          0.68054_42468_25f0,
                         -0.16444_15679_1f0) /
              (copysign(t, x) *
               @evalpoly(t, 0.15502_48498_22f0,
                          0.13852_28141_995f1,
                          0.1f1))
    end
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

# Implementation
- `Float64`: [`erfinv(1 - x)`](@ref erfinv) for ``1/16 ≤ x ≤ 31/16``, corrected for the
  rounding of ``1 - x``. For smaller ``x``, ``\operatorname{erfcinv}(x) = \sqrt{L}\,f(L)``
  with ``L = -\log x`` and ``f`` a rational function of ``1/\sqrt{L}``; larger ``x`` use
  ``\operatorname{erfcinv}(x) = -\operatorname{erfcinv}(2 - x)``.
- `Float32`: rational approximants tabulated in Blair, Edwards & Johnson, Math. Comp. 30
  (1976), 827–830.
- `Float16`: computed in `Float32`.
- `BigFloat`: Newton iterations.
"""
erfcinv(x::Real) = _erfcinv(float(x))

function _erfcinv(y::Float64)
    if y < 0.0625
        y > 0.0 && return _erfcinv_tail(y)
    elseif y < 0.5
        return _erfcinv_mid(y)
    elseif y <= 1.5
        return _erfinv(1.0 - y)                       # 1 - y is exact
    elseif y < 2.0
        z = 2.0 - y                                   # exact
        return -(z < 0.0625 ? _erfcinv_tail(z) : _erfcinv_mid(z))
    end
    isnan(y) && return y
    y == 0.0 && return Inf
    y == 2.0 && return -Inf
    throw(DomainError(y, "`y` must be in the interval [0, 2]."))
end

# Float64 approximations. gen/erfinv.jl fits the rational functions, minimizing the
# relative error of the result.
#
# For 0 ≤ a ≤ 15/16, erfinv(a) = a·(c + q), where c is a constant and q a correction that
# is small next to c. `_erfinv_parts` returns (c, a·q), and `fma(a, c, a·q)` then exposes
# only the correction to rounding. The rational functions are evaluated in w = 1 - a²:
# all of their zeros and poles lie at a² > 1, so all of their coefficients in w are
# positive and their evaluation involves no cancellation.
@inline function _erfinv_parts(a::Float64)
    w = fma(-a, a, 1.0)
    if a <= 0.75
        # erfinv(a)/a = √π/2 + a²·R(w)
        c, clo = erfinv_sqrtpi_2(Float64)
        R = _ratio(w, erfinv_central_num(Float64), erfinv_central_den(Float64))
        return c, a * fma(a * a, R, clo)
    else
        # erfinv(a)/a = g0 + τ·R(w), with g0 = erfinv(a)/a at a² = 3/4 and τ = a² - 3/4
        c, clo = erfinv_mid_g0(Float64)
        R = _ratio(w, erfinv_mid_num(Float64), erfinv_mid_den(Float64))
        return c, a * fma(fma(a, a, -0.75), R, clo)
    end
end

# erfcinv(z) for 1/16 ≤ z < 1/2, as erfinv(1 - z). Here 1 - z = a + δ exactly, and the
# first-order term δ·(√π/2)·exp(x²) enters before the final rounding.
function _erfcinv_mid(z::Float64)
    a = 1.0 - z
    δ = (1.0 - a) - z
    c, r = _erfinv_parts(a)
    x = fma(a, c, r)
    return fma(a, c, fma((sqrtπ / 2) * exp(x * x), δ, r))
end

# erfcinv(z) for 0 < z < 1/16. With L = -log(z) and t = 1/√L, erfcinv(z) = √L·f(t), where
# f is close to 1 and approximated by rational functions of t. With z = m·2^k, 1 ≤ m < 2,
# L = A + B where A = -k·LN2_HI is exact and B is small. r = √L rounded, and rlo is the
# first-order correction for that rounding.
function _erfcinv_tail(z::Float64)
    k = exponent(z)
    A = -k * LN2_HI
    B = -fma(k, LN2_LO, log(significand(z)))
    r = sqrt(A + B)
    t = inv(r)
    rlo = (fma(-r, r, A) + B) * (t / 2)
    if z >= 1e-20
        # f(t) = c + (t - t0)·R(t)
        t0 = erfcinv_tail_t0(Float64)
        c, clo = erfcinv_tail_c(Float64)
        R = _ratio(t, erfcinv_tail_upper_num(Float64), erfcinv_tail_upper_den(Float64))
        return fma(r, c, fma(r, fma(t - t0, R, clo), rlo * c))
    else
        # f(t) = 1 + R(t)
        R = _ratio(t, erfcinv_tail_lower_num(Float64), erfcinv_tail_lower_den(Float64))
        return r + fma(r, R, rlo)
    end
end

# log(2) = LN2_HI + LN2_LO, with the low 21 bits of LN2_HI zero, so that k·LN2_HI is exact
# for any Float64 exponent k
const LN2_HI = 6.93147180369123816490e-01
const LN2_LO = 1.90821492927058770002e-10

# `@inline` keeps the coefficients as immediates; see `_erfcx`.
@inline _ratio(x, num, den) = @inline(evalpoly(x, num)) / @inline(evalpoly(x, den))

# Pairs (hi, lo) are constants split into a rounded value and its rounding error.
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

function _erfcinv(y::Float32)
    if y > 0.0625f0
        return erfinv(1.0f0 - y)
    elseif y <= 0.0f0
        if y == 0.0f0
            return Inf32
        end
        throw(DomainError(y, "`y` must be nonnegative."))
    else # Table 50 in Blair et al.
        t = 1.0f0 / sqrt(-log(y))
        return @evalpoly(t, 0.15504_70003_116f0,
                          0.13827_19649_631f1,
                          0.69096_93488_87f0,
                         -0.11280_81391_617f1,
                          0.68054_42468_25f0,
                         -0.16444_15679_1f0) /
        (t * @evalpoly(t, 0.15502_48498_22f0,
                        0.13852_28141_995f1,
                        0.1f1))
    end
end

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
