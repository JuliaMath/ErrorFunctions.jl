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
- `Float32`/`Float64`: a polynomial in ``x^2`` for ``|x| ≤ 1/8``, a table and a polynomial
  in the distance to the nearest table point for ``|x| ≤ 15/16``, and
  [`erfcinv(1 - |x|)`](@ref erfcinv) beyond.
- `Float16`: computed in `Float32`.
- `BigFloat`: Newton iterations.
"""
erfinv(x::Real) = _erfinv(float(x))

function _erfinv(x::T) where {T<:Union{Float32,Float64}}
    a = abs(x)
    z = one(T) - a                          # exact for a ≥ 1/2
    if z >= T(0.875)
        y = erfinv_central(a)
    elseif z >= T(0.0625)
        # z may round here, but it only selects the row: (1 - z0) - a is exact
        y0, D, z0 = erfcinv_row(z)
        y = erfcinv_taylor(y0, D * ((one(T) - z0) - a))
    elseif z >= zero(T)
        y = erfcinv_tail(z)
    else
        isnan(x) && return x
        throw(DomainError(a, "`abs(x)` cannot be greater than 1."))
    end
    return copysign(y, x)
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
- `Float32`/`Float64`: ``\operatorname{erfcinv}(x) = -\operatorname{erfcinv}(2 - x)`` for
  ``x > 1``. A table and a polynomial in the distance to the nearest table point for
  ``1/16 ≤ x < 7/8``, and [`erfinv(1 - x)`](@ref erfinv) for ``7/8 ≤ x ≤ 1``. For
  ``x < 1/16``, ``\operatorname{erfcinv}(x) = \sqrt{L - 1 - h(L)}`` with ``L = -\log x`` and
  ``h`` a rational function.
- `Float16`: computed in `Float32`.
- `BigFloat`: Newton iterations.
"""
erfcinv(x::Real) = _erfcinv(float(x))

function _erfcinv(y::T) where {T<:Union{Float32,Float64}}
    z = ifelse(y > one(T), T(2) - y, y)     # exact, as is 1 - z for z ≥ 1/2
    if z >= T(0.875)
        x = erfinv_central(one(T) - z)
    elseif z >= T(0.0625)
        y0, D, z0 = erfcinv_row(z)
        x = erfcinv_taylor(y0, D * (z - z0))
    elseif z >= zero(T)
        x = erfcinv_tail(z)
    else
        isnan(y) && return y
        throw(DomainError(y, "`y` must be in the interval [0, 2]."))
    end
    return copysign(x, one(T) - y)
end

# Float32 and Float64 approximations, with coefficients from gen/erfinv.jl. `_erfinv` and
# `_erfcinv` choose between them by z, where the result is ±erfcinv(z) = ±erfinv(1 - z).

# erfinv(a) = a·(√π/2 + a²·P(a²)) for 0 ≤ a ≤ 1/8, with √π/2 as a sum of two floats
@inline function erfinv_central(a::Float64)
    s = a * a
    P = _evalpoly_split(s, (0.23201366653464986, 0.12755617531134295, 0.08655212686647189,
                            0.06496006874959019, 0.05168806672475545, 0.04486392117022388))
    return fma(a, 0.886226925452758, a * fma(s, P, -3.8332932499128993e-17))
end
@inline function erfinv_central(a::Float32)
    s = a * a
    P = @inline(evalpoly(s, (0.23201372f0, 0.1275381f0, 0.08853586f0)))
    return fma(a, 0.88622695f0, a * fma(s, P, -2.66232f-8))
end

# For 1/16 ≤ z < 7/8, each binade is split into 64 (Float64) or 32 (Float32) pieces. With z0
# the middle of the piece, y0 = erfcinv(z0), D = erfcinv'(z0) and u = D·(z - z0),
#     erfcinv(z) = y0 + u + y0·u² + c3·u³ + y0·c4·u⁴ + c5·u⁵ + y0·c6·u⁶,
# and Float32 needs only the terms up to u³. As y'' = 2y·y'², each c is a polynomial in y0²,
# with coefficients close to those of the Taylor series. The table has y0 and D. The rounding
# of y0 adds up to 0.5 ulp to the error; correcting for it would be slower.
@inline function erfcinv_taylor(y0::Float64, u)
    s, u2 = y0 * y0, u * u
    c3 = muladd(s, 1.3333333323092618, 0.33333333331463777)
    c4 = muladd(s, 1.9999999991683821, 1.166666665532722)
    c5 = @inline(evalpoly(s, (0.23333634868297587, 3.066844838030776, 3.20019357428824)))
    c6 = @inline(evalpoly(s, (1.4112078946714903, 7.244881185357213, 5.333596804611138)))
    odd = muladd(u2, c5, c3)
    even = muladd(y0 * u2, muladd(u2, c6, c4), y0)
    return y0 + muladd(u2, muladd(u, odd, even), u)
end
@inline function erfcinv_taylor(y0::Float32, u)
    c3 = muladd(y0 * y0, 1.3337185f0, 0.3332383f0)
    return y0 + muladd(u * u, muladd(u, c3, y0), u)
end

# (y0, D, z0) for 1/16 ≤ z < 7/8. The row number is the exponent and the top bits of the
# significand of z; z0 has these bits, then a one and zeros.
@inline function erfcinv_row(z::T) where {T}
    shift = erfcinv_table_shift(T)
    b = reinterpret(Unsigned, z)
    z0 = reinterpret(T, (b >> shift << shift) | (one(b) << (shift - 1)))
    i = (b >> shift) - (reinterpret(Unsigned, T(0.0625)) >> shift)
    y0, D = @inbounds erfcinv_table(T)[(i % Int) + 1]
    return y0, D, z0
end

# Bits of the significand below those that select the row
erfcinv_table_shift(::Type{Float64}) = 46
erfcinv_table_shift(::Type{Float32}) = 18

# erfcinv(z) for 0 ≤ z < 1/16. With L = -log(z), erfcinv(z) = √(L - 1 - h(L)), where h is a
# rational function that grows slowly. With z = 2^k·(1 + f), only h uses the rounded L. The
# square root is of k·log(2) + (log(1 + f) + 1 + h), negated, which adds the large term once,
# and as h is small next to 1 near z = 1/16, where errors matter most, so is its error. h is
# added last because it is the last to be ready.
function erfcinv_tail(z::T) where {T}
    iszero(z) && return T(Inf)
    k, f = split_exponent(z)
    p = erfcinv_tail_log1p(f)
    L = -muladd(k, T(logtwo), p)
    return sqrt(-muladd(k, T(logtwo), (p + one(T)) + erfcinv_tail_h(L)))
end

# (k, f) with an integer k, z = 2^k·(1 + f) and √½ ≤ 1 + f < √2, for z > 0
@inline function split_exponent(z::T) where {T}
    nbits = precision(T) - 1                # stored bits of the significand
    subnormal = z < floatmin(T)
    b = reinterpret(Signed, ifelse(subnormal, z * T(exp2(nbits + 1)), z))
    k = (b - reinterpret(Signed, T(invsqrt2))) >> nbits
    f = reinterpret(T, b - (k << nbits)) - one(T)
    return k - ifelse(subnormal, oftype(k, nbits + 1), zero(k)), f
end

# log(1 + f) for √½ ≤ 1 + f ≤ √2, with a small absolute error but not a small relative one.
# The first two terms are just f; the compiler removes the addition of -0.0, but not of 0.0.
@inline erfcinv_tail_log1p(f::Float64) =
    _estrin(f, (-0.0, 1.0, -0.49999999999994493, 0.33333333333328047, -0.2500000000182814,
                0.20000000002494545, -0.1666666645993778, 0.14285713906602618,
                -0.12500011218964782, 0.11111137388057465, -0.09999670200407408,
                0.09089945550466261, -0.08338681853359162, 0.07712138602651032,
                -0.07100124167382141, 0.06439570092656113, -0.06312780225170432,
                0.07178028236251073, -0.06765597174750414, 0.030650549134250724))
@inline erfcinv_tail_log1p(f::Float32) =
    _estrin(f, (-0.0f0, 1.0f0, -0.50000584f0, 0.33335263f0, -0.24961466f0, 0.19888279f0,
                -0.17325999f0, 0.16335627f0, -0.10034585f0))

# h(L) for L ≥ log(16)
@inline function erfcinv_tail_h(L::Float64)
    if L < 46.0
        num = (-0.9999618539056647, -1.74835618998536, -0.6978352201263655,
               0.12695405071158744, 0.11673255276111891, 0.021725637337707604,
               0.0016262459591555403, 5.2587344972538704e-5, 6.971865802223803e-7,
               3.1822930481363517e-9, 3.096198500618066e-12)
        den = (1.0, 2.7481120508533805, 2.661379893432281, 1.1594268539910564,
               0.24551819493844887, 0.02584031029881075, 0.001335933053291246,
               3.236168328836167e-5, 3.3196445278328225e-7, 1.1662004605324228e-9,
               8.050440323992577e-13)
        return _estrin(L, num) / _estrin(L, den)
    else
        num = (-0.7573517707682066, 0.16203248761321684, 0.04941137415571104,
               0.00252715340204943, 4.391005602686719e-5, 3.03820255309557e-7,
               8.640615504824296e-10, 9.573871929159887e-13, 3.478533603320788e-16,
               2.5505388290449236e-20)
        den = (1.0, 0.4917805520331715, 0.05009403898781276, 0.0016917834765192241,
               2.263668781740823e-5, 1.2830441225243633e-7, 3.0726537043961317e-10,
               2.887896552510198e-13, 8.769941036320626e-17, 4.998053749063562e-21)
        return _estrin(L, num) / _estrin(L, den)
    end
end
@inline function erfcinv_tail_h(L::Float32)
    num = (-0.98557645f0, -0.17442524f0, 0.16086914f0, 0.021201424f0, 0.00046509347f0,
           1.4164189f-6)
    den = (1.0f0, 1.1270133f0, 0.26963344f0, 0.016045773f0, 0.00021731075f0, 4.1546852f-7)
    return _estrin(L, num) / _estrin(L, den)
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

# x with erf(x) = y, for |y| ≤ 1/2, starting from x0
function erfinv_newton(y::BigFloat, x0 = erfinv(Float64(y)))
    p = precision(BigFloat)
    x = setprecision(BigFloat, p + NEWTON_GUARD_BITS) do
        x = BigFloat(x0)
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

# (y0, D) for each row of the table used by `erfcinv_row`. The Newton iterations cannot
# start from the Float64 result, which needs this table.
function make_erfcinv_table(::Type{T}) where {T}
    n = 1 << (precision(T) - 1 - erfcinv_table_shift(T))    # pieces per binade
    setprecision(BigFloat, 256) do
        Tuple(map(0:(15n ÷ 4 - 1)) do i
            e, j = divrem(i, n)
            a = 1 - big(2.0)^(e - 4) * (1 + big(2j + 1) / 2n)
            y = erfinv_newton(a, a * sqrtπ / 2)
            (T(y), T(-sqrt(big(π)) / 2 * exp(y^2)))
        end)
    end
end
const ERFCINV_TABLE64 = make_erfcinv_table(Float64)
const ERFCINV_TABLE32 = make_erfcinv_table(Float32)
erfcinv_table(::Type{Float64}) = ERFCINV_TABLE64
erfcinv_table(::Type{Float32}) = ERFCINV_TABLE32
