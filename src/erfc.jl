@doc raw"""
    erfc(x)

Compute the complementary error function of ``x``, defined by

```math
\operatorname{erfc}(x)
= 1 - \operatorname{erf}(x)
= \frac{2}{\sqrt{\pi}} \int_x^\infty \exp(-t^2) \; \mathrm{d}t
\quad \text{for} \quad x \in \mathbb{C} \, .
```

This is the accurate version of `1-erf(x)` for large ``x``.

External links: [DLMF 7.2.2](https://dlmf.nist.gov/7.2.2),
[Wikipedia](https://en.wikipedia.org/wiki/Error_function#Complementary_error_function).

See also: [`erf(x)`](@ref erf), [`erfcx(x)`](@ref erfcx).

# Extended help

## Implementation
- `Float16`: computed in `Float32`.
- `Float32`, `Float64`: for ``|x|`` up to 4 or 6, a table with spacing 1/64 and a polynomial
  in the distance to the nearest table point. For larger ``x``,
  ``e^{-x^2} (1 + v) / (x \sqrt{\pi})``, where ``v`` is a polynomial in ``1/x^2`` and the
  other factors are carried in extra precision. This is the approach of
  [CORE-MATH](https://core-math.gitlabpages.inria.fr/), simplified.
- `BigFloat`: [MPFR](https://www.mpfr.org/), or ``e^{-x^2}`` times a continued fraction
  ([DLMF 8.9.2](https://dlmf.nist.gov/8.9.2)) for large ``x``, where it is faster.
- `Complex`: power series near the origin, otherwise as for [`faddeeva`](@ref);
  `ComplexF16` is computed in `ComplexF32`.
"""
erfc(x::Number) = _erfc(float(x))

# See src/erf.jl for the method used for |x| < xmax. There is one case for all such x because
# mispredicted branches would cost more than the arithmetic. Highest measured errors are
# 0.92 ulp (Float64, x = 5.757691) and 0.76 ulp (Float32, x = 9.21013).
function _erfc(x::T) where {T<:Union{Float32,Float64}}
    a = abs(x)
    if a < erf_xmax(T)
        c, cl, S, r, d = erf_reduce(a)
        y = c - erfc_step(cl, S, r, d)
        return ifelse(x < 0, 2 - y, y)
    elseif isnan(x)
        return x
    elseif x < 0
        return T(2)
    else
        return _erfc_tail(x)
    end
end

# s - cl, for erfc. See `erf_step` for the difference between the types.
@inline function erfc_step(cl, S::Float64, r, d)
    t, u = r * d, d * d
    t2 = t * t
    p0 = muladd(t2 * t2,
                _estrin(t, t2, -0.04444433540478213, 0.01269829986450119,
                        -0.0031638450433345688, 0.000602032887765556),
                _estrin(t, t2, -1.0, 0.6666666666658694, -0.3333333333992541,
                        0.13333333388060925))
    p1 = muladd(t2 * t2, muladd(t, 0.030630118020330204, -0.09525706651693223),
                _estrin(t, t2, -0.3333333333240156, 0.5000000026212172, -0.3999999690835454,
                        0.2222196178970492))
    p2 = _estrin(t, t2, 0.09999955554507683, -0.1667167784585081, 0.14267094695163005)
    p = muladd(u, muladd(u, -0.019245193042822906, p2), p1)
    q = S * d
    return muladd(q * t, p0, muladd(q * u, p, q - cl))
end
@inline function erfc_step(cl, S::Float32, r, d)
    t, u = r * d, d * d
    p0 = _estrin(t, t * t, -1f0, 0.66679525f0, -0.3320956f0)
    p1 = muladd(t, 0.48018405f0, -0.3339416f0)
    w = muladd(d * t, p0, muladd(d * u, p1, d))
    return fma(w, S, -cl)
end

# erfc(x) = exp(-x²)·(1 + v)/(x√π) for x ≥ xmax, with v = s·G(s), s = 1/x². G is a polynomial
# from gen/erfc.jl. |v| < 0.03, so v is not needed in extra precision. exp(-x²), from
# `_exp_parts` with x² = h + l exactly, and 1/(x√π) are carried as sums of two floats.
# This is the approach of `erfc_asympt_fast` in CORE-MATH's erfc.c (MIT license), which uses
# exp(-x²)·p(1/x) with p odd, in double-double arithmetic for correct rounding.
function _erfc_tail(x::T) where {T<:Union{Float32,Float64}}
    x < erfc_xzero(T) || return zero(T)
    h, l = two_prod(x, x)
    k, eh, el = _exp_parts(-h, -l)           # exp(-x²) = 2^k·(1 + eh + el)
    ix = 1 / x
    s = ix * ix
    v = s * erfc_tail_poly(s)
    wl = fma(eh + el, v, v) + el             # (1 + eh + el)(1 + v) = 1 + eh + wl
    ch, cl = erfc_invsqrtpi(T)
    ih = ch * ix
    il = (fma(-ih, x, ch) + cl) * ix         # 1/(x√π) = ih + il
    # y = (1 + eh + wl)·(ih + il)
    m, ml = two_prod(ih, eh)
    y, t = fast_two_sum(ih, m)               # |eh| < 1
    return _mul_pow2(y + (t + (ml + fma(ih, wl, il * (1 + eh)))), k)
end

# erfc(x) rounds to 0 for x ≥ xzero
erfc_xzero(::Type{Float64}) = 28.0
erfc_xzero(::Type{Float32}) = 10.06f0
erfc_invsqrtpi(::Type{Float64}) = (0.5641895835477563, 7.66772980658294e-18)
erfc_invsqrtpi(::Type{Float32}) = (0.5641896f0, -2.9317691f-8)

# G(s)
@inline function erfc_tail_poly(s::Float64)
    s2 = s * s
    s4 = s2 * s2
    lo = _estrin(s, s2, -0.4999999999999438, 0.7499999999199364, -1.8749999563770052,
                 6.562487610766016)
    mid = _estrin(s, s2, -29.529160833307458, 162.19811798793347, -1039.9824960619321,
                  7178.290520934048)
    hi = muladd(s, 162408.9969360486, -44201.526571015595)
    return muladd(s4, muladd(s4, hi, mid), lo)
end
@inline erfc_tail_poly(s::Float32) =
    _estrin(s, s * s, -0.49999774f0, 0.74957013f0, -1.8452458f0, 5.576038f0, -12.4469185f0)

_erfc(x::Float16) = Float16(_erfc(Float32(x)))
