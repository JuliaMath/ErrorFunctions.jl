# The Float64 and Float32 methods of `_erfc` translate `erfc` and `erfcf` from OpenLibm
# (src/s_erf.c and src/s_erff.c), which derive from FDLIBM and carry this notice:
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
# Method, for x ≥ 0 (erfc(-x) = 2 - erfc(x)):
#   |x| < 0.84375:      erfc(x) = 1 - x - x·R(x²), with R rational
#   0.84375 ≤ |x| < 1.25: erfc(x) = (1 - c) - P(s)/Q(s), s = |x| - 1, c ≈ erf(1)
#   1.25 ≤ |x| < 28 (Float64) or 11 (Float32):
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
\quad \text{for} \quad x \in \mathbb{R} \, .
```

This is the accurate version of `1-erf(x)` for large ``x``.

External links: [DLMF 7.2.2](https://dlmf.nist.gov/7.2.2),
[Wikipedia](https://en.wikipedia.org/wiki/Error_function#Complementary_error_function).

See also: [`erf(x)`](@ref erf), [`erfcx(x)`](@ref erfcx).

# Implementation
- `Float16`: computed in `Float32`.
- `Float32`/`Float64`: a translation of `erfcf`/`erfc` from
  [OpenLibm](https://github.com/JuliaMath/openlibm), which derive from FDLIBM.
- `BigFloat`: [MPFR](https://www.mpfr.org/).
"""
erfc(x::Number) = _erfc(float(x))

function _erfc(x::Float64)
    isnan(x) && return x
    hx = (reinterpret(Int64, x) >> 32) % Int32   # high word, with sign
    ix = hx & Int32(0x7fffffff)
    ix >= Int32(0x7ff00000) && return hx > 0 ? 0.0 : 2.0

    if ix < Int32(0x3feb0000)                    # |x| < 0.84375
        ix < Int32(0x3c700000) && return 1.0 - x # |x| < 2^-56
        z = x * x
        r = evalpoly(z, (1.28379167095512558561e-01, -3.25042107247001499370e-01,
                         -2.84817495755985104766e-02, -5.77027029648944159157e-03,
                         -2.37630166566501626084e-05))
        s = evalpoly(z, (1.0, 3.97917223959155352819e-01, 6.50222499887672944485e-02,
                         5.08130628187576562776e-03, 1.32494738004321644526e-04,
                         -3.96022827877536812320e-06))
        y = r / s
        if hx < Int32(0x3fd00000)                # x < 1/4, including all negative x
            return 1.0 - (x + x * y)
        else
            return 0.5 - (x * y + (x - 0.5))
        end
    end
    if ix < Int32(0x3ff40000)                    # 0.84375 <= |x| < 1.25
        s = abs(x) - 1.0
        P = evalpoly(s, (-2.36211856075265944077e-03, 4.14856118683748331666e-01,
                         -3.72207876035701323847e-01, 3.18346619901161753674e-01,
                         -1.10894694282396677476e-01, 3.54783043256182359371e-02,
                         -2.16637559486879084300e-03))
        Q = evalpoly(s, (1.0, 1.06420880400844228286e-01, 5.40397917702171048937e-01,
                         7.18286544141962662868e-02, 1.26171219808761642112e-01,
                         1.36370839120290507362e-02, 1.19844998467991074170e-02))
        erx = 8.45062911510467529297e-01         # erf(1) rounded to 24 bits
        return hx >= 0 ? (1.0 - erx) - P / Q : 1.0 + (erx + P / Q)
    end
    if ix < Int32(0x403c0000)                    # |x| < 28
        a = abs(x)
        s = 1.0 / (a * a)
        if ix < Int32(0x4006db6d)                # |x| < 1/0.35
            R = evalpoly(s, (-9.86494403484714822705e-03, -6.93858572707181764372e-01,
                             -1.05586262253232909814e+01, -6.23753324503260060396e+01,
                             -1.62396669462573470355e+02, -1.84605092906711035994e+02,
                             -8.12874355063065934246e+01, -9.81432934416914548592e+00))
            S = evalpoly(s, (1.0, 1.96512716674392571292e+01, 1.37657754143519042600e+02,
                             4.34565877475229228821e+02, 6.45387271733267880336e+02,
                             4.29008140027567833386e+02, 1.08635005541779435134e+02,
                             6.57024977031928170135e+00, -6.04244152148580987438e-02))
        else
            hx < 0 && ix >= Int32(0x40180000) && return 2.0   # x <= -6
            R = evalpoly(s, (-9.86494292470009928597e-03, -7.99283237680523006574e-01,
                             -1.77579549177547519889e+01, -1.60636384855821916062e+02,
                             -6.37566443368389627722e+02, -1.02509513161107724954e+03,
                             -4.83519191608651397019e+02))
            S = evalpoly(s, (1.0, 3.03380607434824582924e+01, 3.25792512996573918826e+02,
                             1.53672958608443695994e+03, 3.19985821950859553908e+03,
                             2.55305040643316442583e+03, 4.74528541206955367215e+02,
                             -2.24409524465858183362e+01))
        end
        z = reinterpret(Float64, reinterpret(UInt64, a) & 0xffffffff00000000)
        r = exp(-z * z - 0.5625) * exp((z - a) * (z + a) + R / S)
        return hx > 0 ? r / a : 2.0 - r / a
    end
    return hx > 0 ? 0.0 : 2.0
end

function _erfc(x::Float32)
    isnan(x) && return x
    hx = reinterpret(Int32, x)
    ix = hx & Int32(0x7fffffff)
    ix >= Int32(0x7f800000) && return hx > 0 ? 0f0 : 2f0

    if ix < Int32(0x3f580000)                    # |x| < 0.84375
        ix < Int32(0x33800000) && return 1f0 - x # |x| < 2^-24
        z = x * x
        r = evalpoly(z, (1.28379166f-1, -3.36030394f-1, -1.86260219f-3))
        s = evalpoly(z, (1f0, 3.12324286f-1, 2.16070302f-2, -1.98859419f-3))
        y = r / s
        if hx < Int32(0x3e800000)                # x < 1/4, including all negative x
            return 1f0 - (x + x * y)
        else
            return 0.5f0 - (x * y + (x - 0.5f0))
        end
    end
    if ix < Int32(0x3fa00000)                    # 0.84375 <= |x| < 1.25
        s = abs(x) - 1f0
        P = evalpoly(s, (3.64939137f-6, 4.15109694f-1, -1.65179938f-1, 1.10914491f-1))
        Q = evalpoly(s, (1f0, 6.02074385f-1, 5.35934687f-1, 1.68576106f-1, 5.62181212f-2))
        erx = 8.42697144f-1                      # erf(1) rounded to 16 bits
        return hx >= 0 ? (1f0 - erx) - P / Q : 1f0 + (erx + P / Q)
    end
    if ix < Int32(0x41300000)                    # |x| < 11
        a = abs(x)
        s = 1f0 / (a * a)
        if ix < Int32(0x4036db6d)                # |x| < 1/0.35
            R = evalpoly(s, (-9.87132732f-3, -5.53605914f-1, -2.17589188f0, -1.43268085f0))
            S = evalpoly(s, (1f0, 5.45995426f0, 6.69798088f0, 1.43113089f0, -5.77397496f-2))
        else
            hx < 0 && ix >= Int32(0x40a00000) && return 2f0   # x <= -5
            R = evalpoly(s, (-9.86494310f-3, -6.25171244f-1, -6.16498327f0, -1.66696873f1,
                             -9.53764343f0))
            S = evalpoly(s, (1f0, 1.26884899f1, 4.51839523f1, 4.72810211f1, 8.93033314f0))
        end
        z = reinterpret(Float32, reinterpret(UInt32, a) & 0xffffe000)
        r = exp(-z * z - 0.5625f0) * exp((z - a) * (z + a) + R / S)
        return hx > 0 ? r / a : 2f0 - r / a
    end
    return hx > 0 ? 0f0 : 2f0
end

_erfc(x::Float16) = Float16(_erfc(Float32(x)))
