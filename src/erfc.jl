# The Float64 method of `_erfc`, and the |x| < 1/2 branch of the Float32 method, translate
# `erfc` and `erfcf` from OpenLibm (src/s_erf.c and src/s_erff.c), which derive from FDLIBM
# and carry this notice:
#
# ====================================================
# Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
#
# Developed at SunPro, a Sun Microsystems, Inc. business.
# Permission to use, copy, modify, and distribute this
# software is freely granted, provided that this notice
# is preserved.
# ====================================================
#
# The Float32 version was converted from the Float64 one by Ian Lance Taylor,
# Cygnus Support.
#
# FDLIBM method, for x ≥ 0 (erfc(-x) = 2 - erfc(x)):
#   |x| < 0.84375:      erfc(x) = 1 - x - x·R(x²), with R rational
#   0.84375 ≤ |x| < 1.25: erfc(x) = (1 - c) - P(s)/Q(s), s = |x| - 1, c ≈ erf(1)
#   1.25 ≤ |x| < 28:
#       erfc(x) = exp(-x² - 0.5625 + R(1/x²)/S(1/x²)) / x,
#       with R/S fitted separately below and above 1/0.35. To keep the rounding error of
#       x² out of the exponential, x is split as z + (x - z), where z has a short enough
#       significand that z² is exact, and exp(-x² + c) = exp(-z² - 0.5625)·exp((z-x)(z+x) + c).
#   larger |x|: erfc(x) underflows to 0 (x > 0) or rounds to 2 (x < 0).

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
- `Float32`: for ``|x| < 1/2``, a translation of `erfcf` from
  [OpenLibm](https://github.com/JuliaMath/openlibm), which derives from FDLIBM. Otherwise
  ``\operatorname{erfc}(|x|) = e^{-x^2} (1 + p) / (1 + 2|x|)``, where
  ``p = (1 + 2|x|)\operatorname{erfcx}(|x|) - 1`` is a polynomial fit, with intermediates
  carried in extra precision.
- `Float64`: a translation of `erfc` from OpenLibm.
- `BigFloat`: [MPFR](https://www.mpfr.org/).
- `Complex`: power series near the origin, otherwise as for [`faddeeva`](@ref);
  `ComplexF16` is computed in `ComplexF32`.
"""
erfc(x::Number) = _erfc(float(x))

# FDLIBM coefficients, shared with the Float64 `_erf`.
# erf(x) = x + x·R(x²) for |x| < 0.84375, R = num/den
erf_small_num(::Type{Float64}) =
    (1.28379167095512558561e-01, -3.25042107247001499370e-01, -2.84817495755985104766e-02,
     -5.77027029648944159157e-03, -2.37630166566501626084e-05)
erf_small_den(::Type{Float64}) =
    (1.0, 3.97917223959155352819e-01, 6.50222499887672944485e-02,
     5.08130628187576562776e-03, 1.32494738004321644526e-04, -3.96022827877536812320e-06)
# erf(1 + s) = erx + P(s)/Q(s) for 0.84375 ≤ 1 + s < 1.25, erx = erf(1) rounded to 24 bits
erf_erx(::Type{Float64}) = 8.45062911510467529297e-01
erf_mid_num(::Type{Float64}) =
    (-2.36211856075265944077e-03, 4.14856118683748331666e-01, -3.72207876035701323847e-01,
     3.18346619901161753674e-01, -1.10894694282396677476e-01, 3.54783043256182359371e-02,
     -2.16637559486879084300e-03)
erf_mid_den(::Type{Float64}) =
    (1.0, 1.06420880400844228286e-01, 5.40397917702171048937e-01,
     7.18286544141962662868e-02, 1.26171219808761642112e-01, 1.36370839120290507362e-02,
     1.19844998467991074170e-02)

function _erfc(x::Float64)
    isnan(x) && return x
    hx = (reinterpret(Int64, x) >> 32) % Int32   # high word, with sign
    ix = hx & Int32(0x7fffffff)
    ix >= Int32(0x7ff00000) && return hx > 0 ? 0.0 : 2.0

    if ix < Int32(0x3feb0000)                    # |x| < 0.84375
        ix < Int32(0x3c700000) && return 1.0 - x # |x| < 2^-56
        z = x * x
        y = @inline(evalpoly(z, erf_small_num(Float64))) /
            @inline(evalpoly(z, erf_small_den(Float64)))
        if hx < Int32(0x3fd00000)                # x < 1/4, including all negative x
            return 1.0 - (x + x * y)
        else
            return 0.5 - (x * y + (x - 0.5))
        end
    end
    if ix < Int32(0x3ff40000)                    # 0.84375 <= |x| < 1.25
        s = abs(x) - 1.0
        P = @inline(evalpoly(s, erf_mid_num(Float64)))
        Q = @inline(evalpoly(s, erf_mid_den(Float64)))
        erx = erf_erx(Float64)
        return hx >= 0 ? (1.0 - erx) - P / Q : 1.0 + (erx + P / Q)
    end
    if ix < Int32(0x403c0000)                    # |x| < 28
        a = abs(x)
        s = 1.0 / (a * a)
        if ix < Int32(0x4006db6d)                # |x| < 1/0.35
            ra = (-9.86494403484714822705e-03, -6.93858572707181764372e-01,
                  -1.05586262253232909814e+01, -6.23753324503260060396e+01,
                  -1.62396669462573470355e+02, -1.84605092906711035994e+02,
                  -8.12874355063065934246e+01, -9.81432934416914548592e+00)
            R = @inline(evalpoly(s, ra))
            sa = (1.0, 1.96512716674392571292e+01, 1.37657754143519042600e+02,
                  4.34565877475229228821e+02, 6.45387271733267880336e+02,
                  4.29008140027567833386e+02, 1.08635005541779435134e+02,
                  6.57024977031928170135e+00, -6.04244152148580987438e-02)
            S = @inline(evalpoly(s, sa))
        else
            hx < 0 && ix >= Int32(0x40180000) && return 2.0   # x <= -6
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
        end
        z = reinterpret(Float64, reinterpret(UInt64, a) & 0xffffffff00000000)
        r = exp(-z * z - 0.5625) * exp((z - a) * (z + a) + R / S)
        return hx > 0 ? r / a : 2.0 - r / a
    end
    return hx > 0 ? 0.0 : 2.0
end

function _erfc(x::Float32)
    a = abs(x)
    if a < 0.5f0
        a < Float32(0x1p-24) && return 1f0 - x
        z = x * x
        r = @inline(evalpoly(z, (1.28379166f-1, -3.36030394f-1, -1.86260219f-3)))
        s = @inline(evalpoly(z, (1f0, 3.12324286f-1, 2.16070302f-2, -1.98859419f-3)))
        y = r / s
        return x < 0.25f0 ? 1f0 - (x + x * y) : 0.5f0 - (x * y + (x - 0.5f0))
    elseif a < 10.06f0                           # erfc(10.06) < nextfloat(0f0)/2
        y = _erfc_mid(a)
        return x > 0 ? y : 2f0 - y
    end
    isnan(x) && return x
    return x > 0 ? 0f0 : 2f0
end

# Float32 erfc(a) for 1/2 ≤ a < 10.06:
#
#   erfc(a) = exp(-a²)·(1 + p)/(1 + 2a),   p = (1 + 2a)·erfcx(a) - 1 ∈ [0.13, 0.29],
#
# with p a polynomial in q = (a - 5/2)/(a + 5/2), and exp(-a²) from `_exp_parts` with
# a² = h + l exactly. gen/erfc.jl generates the coefficients.
# Each of e = exp(r + rlo) - 1, p, (1 + e)(1 + p) - 1 and 1/(1 + 2a) is carried as an
# unevaluated sum of two floats, using `fma` for exact products and `two_sum` for exact
# sums. Apart from the final addition, rounding errors enter only through terms that are
# small compared with the result.
exp_ln2(::Type{Float32}) = (0.6931472f0, -1.9046542f-9)
# (expm1(r) - r - r²/2)/r³ on |r| ≤ 0.36
exp_expm1_poly(::Type{Float32}) =
    (0.16666666f0, 0.04166645f0, 0.008333433f0, 0.0013936749f0, 0.00019822788f0)
# p = p0 + q·P(q); p0 as a sum of two floats
erfc_p0(::Type{Float32}) = (0.2648382f0, -5.7094813f-9)
erfc_p_poly(::Type{Float32}) =
    (-0.12235677f0, -0.099024385f0, 0.15763031f0, -0.10297039f0, 0.03275556f0,
     0.0009571584f0, -0.004349045f0, 0.00041324034f0, 0.00053567457f0)

# s + t = a + b exactly
@inline function two_sum(a, b)
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)
end

# s + t = a + b exactly, provided |a| ≥ |b|
@inline function fast_two_sum(a, b)
    s = a + b
    return s, b - (s - a)
end

pow2(::Type{Float32}, n::Integer) = reinterpret(Float32, (n % Int32 + Int32(127)) << 23)
pow2(::Type{Float64}, n::Integer) = reinterpret(Float64, (n % Int64 + Int64(1023)) << 52)

# exp(h + l) = 2^k·(1 + eh + el), for |h| ≤ erfi_xmax(T)² and |l| ≤ ulp(h)/2, with
# eh + el = exp(r) - 1 carried as an unevaluated sum of two floats. Here
# k = round(h/log(2)), r = h - k·log(2)_hi is exact (|r| ≤ 0.36, and r is a multiple of
# ulp(1/2)), and rlo = l - k·log(2)_lo enters to first order. expm1(r) = r + r²/2 + r³·Q(r),
# with Q a polynomial. Used for exp(-a²) in erfc and exp(a²) in erfi.
@inline function _exp_parts(h::T, l::T) where {T}
    ln2hi, ln2lo = exp_ln2(T)
    k = round(h * T(1.4426950408889634))        # h/log(2)
    r = fma(-k, ln2hi, h)
    rlo = fma(-k, ln2lo, l)
    r2 = r * r
    eh, el = fast_two_sum(r, r2 / 2)
    el += fma(r2 * r, @inline(evalpoly(r, exp_expm1_poly(T))), fma(r, r, -r2) / 2)
    el += fma(eh + el, rlo, rlo)                 # exp(r + rlo) = exp(r)·(1 + rlo)
    return k, eh, el
end

function _erfc_mid(a::T) where {T}
    # exp(-a²) = 2^k·(1 + eh + el)
    h = a * a
    k, eh, el = _exp_parts(-h, -fma(a, a, -h))
    # q = (a - K)/(a + K), corrected for the rounding of numerator, denominator and quotient
    K = T(2.5)
    nh, nl = two_sum(a, -K)
    dh, dl = two_sum(a, K)
    idh = 1 / dh
    q = nh * idh
    q = fma(fma(-q, dh, nh) + (nl - q * dl), idh, q)
    # p = ph + pt
    p0h, p0l = erfc_p0(T)
    ph, pt = fast_two_sum(p0h, fma(q, @inline(evalpoly(q, erfc_p_poly(T))), p0l))
    # (1 + e)(1 + p) = 1 + wh + wl
    ep = eh * ph
    s1, t1 = two_sum(eh, ph)
    s2, t2 = two_sum(s1, ep)
    tail = (t1 + t2) + (fma(eh, ph, -ep) + (fma(el, ph, el) + fma(eh, pt, pt)))
    wh, wl = two_sum(s2, tail)
    # 1/(1 + 2a) = ih + il
    Dh, Dl = fast_two_sum(2a, one(T))           # 2a ≥ 1
    ih = 1 / Dh
    il = ih * (fma(-ih, Dh, one(T)) - ih * Dl)
    # y = (1 + wh + wl)·(ih + il)
    m = ih * wh
    s, t = fast_two_sum(ih, m)                  # |wh| < 1
    y = s + (t + (fma(ih, wh, -m) + fma(ih, wl, il * (1 + wh))))
    # 2^k·y, in two steps because 2^k can be below floatmin(T)
    n = unsafe_trunc(Int, k)
    return y * pow2(T, n >> 1) * pow2(T, n - (n >> 1))
end

_erfc(x::Float16) = Float16(_erfc(Float32(x)))
