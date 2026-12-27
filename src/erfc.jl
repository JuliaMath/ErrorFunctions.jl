# The Float64 `_erfc_tail` translates part of `erfc` from OpenLibm (src/s_erf.c), which
# derives from FDLIBM and carries this notice:
#
# ====================================================
# Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
#
# Developed at SunPro, a Sun Microsystems, Inc. business.
# Permission to use, copy, modify, and distribute this
# software is freely granted, provided that this notice
# is preserved.
# ====================================================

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
  in the distance to the nearest table point. For larger ``x``:
  - `Float32`: ``\operatorname{erfc}(x) = e^{-x^2} (1 + p) / (1 + 2x)``, where
    ``p = (1 + 2x)\operatorname{erfcx}(x) - 1`` is a polynomial fit, with intermediates
    carried in extra precision.
  - `Float64`: a translation of `erfc` from
    [OpenLibm](https://github.com/JuliaMath/openlibm), which derives from FDLIBM.
- `BigFloat`: [MPFR](https://www.mpfr.org/).
- `Complex`: power series near the origin, otherwise as for [`faddeeva`](@ref);
  `ComplexF16` is computed in `ComplexF32`.
"""
erfc(x::Number) = _erfc(float(x))

# See src/erf.jl for the method used for |x| < xmax. There is one case for all such x because
# mispredicted branches would cost more than the arithmetic. Highest measured errors there
# are 0.92 ulp (Float64, x = 5.757691) and 0.76 ulp (Float32, x = -0.24168663). Above xmax they
# are 2.67 ulp (Float64, x = 17.345527) and 0.83 ulp (Float32, x = 9.198889).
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

# FDLIBM method for 1/0.35 ≤ x < 28, used from x = 6:
#     erfc(x) = exp(-x² - 0.5625 + R(1/x²)/S(1/x²)) / x.
# To keep the rounding error of x² out of the exponential, x is split as z + (x - z), where z
# has a short enough significand that z² is exact, and
#     exp(-x² + c) = exp(-z² - 0.5625)·exp((z-x)(z+x) + c).
function _erfc_tail(x::Float64)
    x < 28 || return 0.0
    s = 1.0 / (x * x)
    rb = (-9.86494292470009928597e-03, -7.99283237680523006574e-01,
          -1.77579549177547519889e+01, -1.60636384855821916062e+02,
          -6.37566443368389627722e+02, -1.02509513161107724954e+03,
          -4.83519191608651397019e+02)
    R = @inline(evalpoly(s, rb))
    sb = (1.0, 3.03380607434824582924e+01, 3.25792512996573918826e+02,
          1.53672958608443695994e+03, 3.19985821950859553908e+03,
          2.55305040643316442583e+03, 4.74528541206955367215e+02,
          -2.24409524465858183362e+01)
    S = @inline(evalpoly(s, sb))
    z = reinterpret(Float64, reinterpret(UInt64, x) & 0xffffffff00000000)
    return exp(-z * z - 0.5625) * exp((z - x) * (z + x) + R / S) / x
end

# Float32 erfc(a) for 1/2 ≤ a < 10.06, used from a = 4:
#
#   erfc(a) = exp(-a²)·(1 + p)/(1 + 2a),   p = (1 + 2a)·erfcx(a) - 1 ∈ [0.13, 0.29],
#
# with p a polynomial in q = (a - 5/2)/(a + 5/2), and exp(-a²) from `_exp_parts` with
# a² = h + l exactly. gen/erfc.jl generates the coefficients.
# Each of e = exp(r + rlo) - 1, p, (1 + e)(1 + p) - 1 and 1/(1 + 2a) is carried as an
# unevaluated sum of two floats, using `fma` for exact products and `two_sum` for exact
# sums. Apart from the final addition, rounding errors enter only through terms that are
# small compared with the result.
# p = p0 + q·P(q); p0 as a sum of two floats
erfc_p0(::Type{Float32}) = (0.2648382f0, -5.7094813f-9)
erfc_p_poly(::Type{Float32}) =
    (-0.12235677f0, -0.099024385f0, 0.15763031f0, -0.10297039f0, 0.03275556f0,
     0.0009571584f0, -0.004349045f0, 0.00041324034f0, 0.00053567457f0)

function _erfc_tail(a::T) where {T}
    a < T(10.06) || return zero(T)              # erfc(10.06) < nextfloat(0f0)/2
    # exp(-a²) = 2^k·(1 + eh + el)
    h, l = two_prod(a, a)
    k, eh, el = _exp_parts(-h, -l)
    # q = (a - K)/(a + K), corrected for the rounding of numerator, denominator and quotient
    K = T(2.5)
    nh, nl = two_sum(a, -K)
    dh, dl = two_sum(a, K)
    idh = 1 / dh
    q = nh * idh
    q = fma(fma(-q, dh, nh) + muladd(-q, dl, nl), idh, q)
    # p = ph + pt
    p0h, p0l = erfc_p0(T)
    ph, pt = fast_two_sum(p0h, fma(q, @inline(evalpoly(q, erfc_p_poly(T))), p0l))
    # (1 + e)(1 + p) = 1 + wh + wl
    ep, epl = two_prod(eh, ph)
    s1, t1 = two_sum(eh, ph)
    s2, t2 = two_sum(s1, ep)
    tail = (t1 + t2) + (epl + (fma(el, ph, el) + fma(eh, pt, pt)))
    wh, wl = two_sum(s2, tail)
    # 1/(1 + 2a) = ih + il
    Dh, Dl = fast_two_sum(2a, one(T))           # 2a ≥ 1
    ih = 1 / Dh
    il = ih * muladd(-ih, Dl, fma(-ih, Dh, one(T)))
    # y = (1 + wh + wl)·(ih + il)
    m, ml = two_prod(ih, wh)
    s, t = fast_two_sum(ih, m)                  # |wh| < 1
    y = s + (t + (ml + fma(ih, wl, il * (1 + wh))))
    return _mul_pow2(y, k)
end

_erfc(x::Float16) = Float16(_erfc(Float32(x)))
