@doc raw"""
    erf(x)

Compute the error function of ``x``, defined by

```math
\operatorname{erf}(x) = \frac{2}{\sqrt{\pi}} \int_0^x \exp(-t^2) \; \mathrm{d}t
\quad \text{for} \quad x \in \mathbb{C} \, .
```

External links:
[DLMF 7.2.1](https://dlmf.nist.gov/7.2.1),
[Wikipedia](https://en.wikipedia.org/wiki/Error_function).

See also:
[`erfc(x)`](@ref erfc), [`erfcx(x)`](@ref erfcx),
[`erfinv(x)`](@ref erfinv), [`erfcinv(x)`](@ref erfcinv).

# Extended help

## Implementation
- `Float16`: computed in `Float32`.
- `Float32`, `Float64`: for ``|x| < 1/2``, a polynomial approximation. Otherwise a table
  with spacing 1/64 and a polynomial in the distance to the nearest table point.
- `BigFloat`: [MPFR](https://www.mpfr.org/).
- `Complex`: power series near the origin, otherwise as for [`faddeeva`](@ref);
  `ComplexF16` is computed in `ComplexF32`.
"""
# `_erf` is inlined here so that `@inline erf(x)` in a loop is enough to vectorize it.
erf(x::Number) = @inline _erf(float(x))

# For |x| < 1/2, erf(x) = x + x·P(x²).
#
# For 1/2 ≤ |x| < xmax, let r be the multiple of 1/64 nearest to |x| and d = |x| - r. Then
#     erf(r + d) = erf(r) + s,   erfc(r + d) = erfc(r) - s,
#     s = erf'(r)·d·(1 + t·p0(t) + u·p1(t) + u²·p2(t) + …),   t = r·d, u = d²,
# with coefficients close to those of the Taylor series. `erfc` needs more of them because its
# relative error matters. A table has erfc(r) as a sum of two floats, and erf'(r).
# `erfc` uses this for all |x| < xmax, as erfc(x) does not go to 0 at x = 0.
#
# The coefficients are from gen/erf.jl. The polynomials are evaluated by Estrin's scheme, for
# latency, except that the constant term of P is added last, for accuracy.
# Highest measured errors of `_erf` are 0.79 ulp (Float64, x = 0.426611) and 0.70 ulp
# (Float32, x = 0.4272525).
function _erf(x::T) where {T<:Union{Float32,Float64}}
    a = abs(x)
    if !(a ≥ T(0.5))  # or NaN
        return fma(x, erf_small(x * x), x)  # the fma is required for accuracy
    elseif a < erf_xmax(T)
        c, cl, S, r, d = erf_reduce(a)
        return copysign((1 - c) + erf_step(cl, S, r, d), x)
    else
        return copysign(one(T), x)
    end
end

# P(y)
@inline function erf_small(y::Float64)
    y2 = y * y
    lo = _estrin(y, y2, -0.37612638903183476, 0.1128379167092556, -0.026866170632954052,
                 0.005223977374060244)
    hi = _estrin(y, y2, -0.0008548297842296059, 0.00012053339312877525,
                 -1.4845952344186326e-5, 1.4726896172512747e-6)
    return muladd(y, muladd(y2 * y2, hi, lo), 0.12837916709551256)
end
@inline function erf_small(y::Float32)
    p = _estrin(y, y * y, -0.37612608f0, 0.11282838f0, -0.026758155f0, 0.0047199284f0)
    return muladd(y, p, 0.12837917f0)
end

# erf(x) rounds to 1, and erfc(-x) to 2, for x ≥ xmax
erf_xmax(::Type{Float64}) = 6.0
erf_xmax(::Type{Float32}) = 4.0f0

# (c, cl, erf'(r)) with c + cl = erfc(r), for r = 0, 1/64, …, xmax.
# c is a multiple of ulp(1/2), so that 1 - c is exact, unless that needs |cl| > c/24. This
# happens only near xmax. There a larger cl would make `erfc` less accurate, and the rounding
# error of 1 - c does not increase the largest error of `erf`.
function make_erf_table(::Type{T}) where {T}
    setprecision(BigFloat, 256) do
        Tuple(map(big.(0:64*Int(erf_xmax(T))) ./ 64) do r
            y = _erfc(r)
            ulp = eps(T(0.5))
            c = T(y + clamp(round(y / ulp) * ulp - y, -y / 24, y / 24))
            (c, T(y - c), T(2 * exp(-r^2) / sqrt(big(π))))
        end)
    end
end
const ERF_TABLE64 = make_erf_table(Float64)
const ERF_TABLE32 = make_erf_table(Float32)
erf_table(::Type{Float64}) = ERF_TABLE64
erf_table(::Type{Float32}) = ERF_TABLE32

# Adding `shift` rounds a to a multiple of 1/64 and leaves 64r in the low bits of the sum.
# This is faster than `round`.
erf_shift(::Type{Float64}) = 0x1.8p46
erf_shift(::Type{Float32}) = Float32(0x1.8p17)

# The table row for r, then r and d, for 0 ≤ a < xmax
@inline function erf_reduce(a::T) where {T}
    z = a + erf_shift(T)
    r = z - erf_shift(T)
    d = a - r
    c, cl, S = @inbounds erf_table(T)[(reinterpret(Signed, z) & 0x01ff) + 1]
    return c, cl, S, r, d
end

# s - cl, for erf. Float64 multiplies by S early, for latency, and Float32 late, which is
# more accurate and here not slower.
@inline function erf_step(cl, S::Float64, r, d)
    t, u = r * d, d * d
    t2 = t * t
    p0 = _estrin(t, t2, -1.0, 0.6666666667393832, -0.3333333334154796, 0.13333121520210636,
                 -0.04444380451568517)
    p1 = _estrin(t, t2, -0.3333333334310849, 0.5000000001926524, -0.3999966763038372,
                 0.22222093837492576)
    p2 = muladd(t, -0.16666827357949313, 0.10000120285883374)
    q = S * d
    return muladd(q * t, p0, muladd(q * u, muladd(u, p2, p1), q - cl))
end
@inline function erf_step(cl, S::Float32, r, d)
    t, u = r * d, d * d
    p0 = muladd(t, 0.6666473f0, -1f0)
    w = muladd(d * t, p0, muladd(d * u, -0.333328f0, d))
    return fma(w, S, -cl)
end

_erf(x::Float16) = Float16(_erf(Float32(x)))

# |x| ≤ 1/√2. Comparing with the `Irrational` itself rounds it through BigFloat at run
# time unless the compiler folds the comparison, which GPUCompiler does not.
_le_invsqrt2(x) = abs(x) ≤ oftype(float(x), invsqrt2)

"""
    erf(x, y)

Accurate version of `erf(y) - erf(x)` (for real arguments only).
"""
function erf(x::Real, y::Real)
    if _le_invsqrt2(x) && _le_invsqrt2(y)
        erf(y) - erf(x)
    elseif 0 ≤ x && 0 ≤ y
        erfc(x) - erfc(y)
    elseif x ≤ 0 && y ≤ 0
        erfc(-y) - erfc(-x)
    else
        erf(y) - erf(x)
    end
end
