# The complex-argument methods derive from the Faddeeva Package (Faddeeva.cc), by
# Steven G. Johnson, which carries this notice:
#
# Copyright (c) 2012 Massachusetts Institute of Technology
#
# Permission is hereby granted, free of charge, to any person obtaining
# a copy of this software and associated documentation files (the
# "Software"), to deal in the Software without restriction, including
# without limitation the rights to use, copy, modify, merge, publish,
# distribute, sublicense, and/or sell copies of the Software, and to
# permit persons to whom the Software is furnished to do so, subject to
# the following conditions:
#
# The above copyright notice and this permission notice shall be
# included in all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
# EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
# MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
# NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
# LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
# OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
# WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
#
# w(z) is computed by the modified trapezoidal rules of Al Azah & Chandler-Wilde,
# "Computation of the complex error function using modified trapezoidal rules", SIAM J.
# Numer. Anal. 59 (2021), 2346–2367 (arXiv:2010.05659). This is an independent
# implementation from the formulas; see `_w_parts`. The other functions use the same sums.
# Near the origin, where the terms cancel, all of them use power series. On the axes, they
# use the real functions of this package.

@doc raw"""
    faddeeva(z)

Compute the Faddeeva function of ``z``, defined by

```math
w(z) = e^{-z^2} \operatorname{erfc}(-iz) \quad \text{for} \quad z \in \mathbb{C} \, .
```

This function is also named `w` (Faddeeva Package) or `wofz` (SciPy), and equals
[`erfcx(-iz)`](@ref erfcx). Real arguments are treated as complex numbers with zero
imaginary part.

External links: [DLMF 7.2.3](https://dlmf.nist.gov/7.2.3),
[Wikipedia](https://en.wikipedia.org/wiki/Faddeeva_function).

See also: [`erfcx(x)`](@ref erfcx), [`erf(x)`](@ref erf).

# Extended help

## Implementation
- `ComplexF16`, `ComplexF32`: computed in `ComplexF64`.
- `ComplexF64`: power series for ``|z| < 1/2``, otherwise the modified trapezoidal rules
  of [Al Azah & Chandler-Wilde (2021)](https://arxiv.org/abs/2010.05659) with 13 nodes.
  Parts of the code derive from the
  [Faddeeva Package](http://ab-initio.mit.edu/Faddeeva) by Steven G. Johnson (MIT
  license).
"""
faddeeva(z::Number) = _faddeeva(float(complex(z)))

_faddeeva(z::Complex{Float32}) = Complex{Float32}(_faddeeva(Complex{Float64}(z)))
_faddeeva(z::Complex{Float16}) = Complex{Float16}(_faddeeva(Complex{Float32}(z)))

for f in (:_erf, :_erfc, :_erfcx, :_erfi, :_dawson)
    @eval begin
        $f(z::Complex{Float32}) = Complex{Float32}($f(Complex{Float64}(z)))
        $f(z::Complex{Float16}) = Complex{Float16}($f(Complex{Float32}(z)))
    end
end

# p + e = a·b exactly
@inline function two_prod(a, b)
    p = a * b
    return p, fma(a, b, -p)
end

# exp(-z²)·v for z = x + iy. Re(-z²) and Im(-z²) are formed as unevaluated sums, so that
# their rounding errors are not amplified by `exp`, `cos` and `sin`. When exp(Re(-z²))
# overflows, it is applied as two factors, so that a finite product stays finite.
@inline function _expmsq_mul(x::Float64, y::Float64, v::Complex{Float64})
    if abs(x) < 0x1p500 && abs(y) < 0x1p500
        x2, x2l = two_prod(x, x)
        y2, y2l = two_prod(y, y)
        r, rl = two_sum(y2, -x2)
        rl += y2l - x2l
        t = -2x                             # exact
        p, pl = two_prod(t, y)
    else
        r, rl = (y - x) * (x + y), 0.0
        p, pl = -2x * y, 0.0
    end
    # exp(r) underflows to zero for r < -746; the phase may then be infinite or NaN
    r < -746 && isfinite(v) && return zero(v)
    s, c = isfinite(p) ? sincos(p) : (NaN, NaN)
    uv = Complex(fma(-pl, s, c), fma(pl, c, s)) * v
    if r < 709
        e = exp(r)
        return fma(e, rl, e) * uv
    else
        e = exp(r / 2)
        e = isfinite(e) ? fma(e, rl / 2, e) : e
        return (e * uv) * e
    end
end

# exp(-x²) and exp(x²) for real x, with the rounding error of x² kept out of `exp`.
@inline function _expmsq(x::Float64)
    h, l = two_prod(x, x)
    h > 746 && return 0.0                  # exp(-h) underflows, and l may be NaN
    e = exp(-h)
    return fma(-e, l, e)
end
@inline function _expsq(x::Float64)
    h, l = two_prod(x, x)
    e = exp(h)
    return isfinite(e) ? fma(e, l, e) : e
end

const ISPI = 0.56418958354775628694807945156       # 1/√π

# exp(-t²)/π for t = 0, 1/2, …, 6 (the first halved) and for t = 1/4, 3/4, …, 25/4.
# gen/faddeeva.jl generates these constants.
const W_TRAP = (
    0.15915494309189535, 0.24789998861930593, 0.11709966304863832, 0.033549615174146834,
    0.005830048930056387, 0.00061448263638567, 3.9282560692794874e-5,
    1.5231501724646621e-6, 3.582105865656037e-8, 5.109599595451596e-10,
    4.4206698309835716e-12, 2.3197546274792352e-14, 7.383270480955346e-17)
const W_MID = (
    0.29902446510372366, 0.18136750608957886, 0.06672137678689243, 0.014887551487783037,
    0.002014810997298772, 0.00016538575794068584, 8.234072037663923e-6,
    2.4864743044832886e-7, 4.55413654670324e-9, 5.059188713200906e-11,
    3.4088545407919113e-13, 1.3931209375186925e-15, 3.4532015562339372e-18)

# (2ihz/π)·Σ exp(-t²)/(z² - t²) for z = x + iy, h = 1/2 and t = t0, t0 + h, …. The terms of
# the real part are all positive.
@inline function _w_sum(x::Float64, y::Float64, t0::Float64, weights::NTuple{13,Float64})
    y2 = y * y
    r2 = fma(x, x, y2)
    q = 4 * (x * x) * y2
    re = im = 0.0
    @inbounds @simd for n in 1:13
        t = t0 + 0.5 * (n - 1)              # exact, as is t²
        d = (x - t) * (x + t) - y2          # Re(z² - t²)
        g = weights[n] / muladd(d, d, q)
        re += g * (r2 + t * t)
        im += g * (r2 - t * t)
    end
    return Complex(y * re, x * im)
end

# For z = x + iy with x ≥ 0, y ≥ 0 and z ≠ 0, return R, Q, Q - 1 and whether Q ≠ 0, where
#   w(z) = R + exp(-z²)·Q.
# R is the trapezoidal or midpoint rule with step h = 1/2 for the integral
#   w(z) = (2iz/π)∫₀^∞ exp(-t²)/(z² - t²) dt,
# whichever has its nodes farther from x. The second term is the residue at the pole t = z,
# with Q = 1 - i·cot(πz/h) or 1 + i·tan(πz/h) respectively. It is dropped for y ≥ π/h, as it
# must be, and where it is negligible: there |exp(-z²)| is tiny next to Re w ≈ y/(√π·|z|²).
@inline function _w_parts(x::Float64, y::Float64)
    zQ, mQ = Complex(0.0), Complex(-1.0)
    x + y > 2e8 && return _w_asymptotic(x, y), zQ, mQ, false
    if y > 6.28 || (x > 6.5 && (y > 0.1 || (x > 8 && y > 1e-10) || x > 28))
        return _w_sum(x, y, 0.25, W_MID), zQ, mQ, false
    end
    f = 2x - round(2x)                      # x/h modulo 1, exact
    mid = abs(f) <= 0.25
    R = _w_sum(x, y, ifelse(mid, 0.25, 0.0), ifelse(mid, W_MID, W_TRAP))
    sn, cs = sincospi(2f)
    # The choice of rule makes ±cs ≥ 0, so nothing below cancels.
    sn, cs = ifelse(mid, sn, -sn), ifelse(mid, cs, -cs)
    em = expm1(12.566370614359172 * y)      # exp(2πy/h) - 1
    E = em + 1
    iE = 1 / E
    D = (E + iE) / 2 + cs
    return R, Complex((iE + cs) / D, sn / D), Complex(-(em + em * iE) / (2D), sn / D), true
end

# w(z) ≈ i/(√π·z) for large |z| and x, y ≥ 0, scaled to avoid overflow
@inline function _w_asymptotic(x::Float64, y::Float64)
    if x > y
        s = y / x
        d = ISPI / (x + s * y)
        return Complex(d * s, d)
    elseif isinf(y)
        return Complex(0.0, 0.0)
    else
        s = x / y
        d = ISPI / (s * x + y)
        return Complex(d, d * s)
    end
end

function _faddeeva(z::Complex{Float64})
    x0, y = reim(z)
    iszero(x0) && return Complex(erfcx(y), x0)
    iszero(y) && return Complex(_expmsq(x0), 2 * ISPI * dawson(x0))
    (isnan(x0) || isnan(y)) && return Complex(NaN, NaN)
    if abs2(z) < 0.25
        d = 2 * ISPI * _dawson_taylor(z)
        return _expmsq_mul(x0, y, Complex(1.0)) + Complex(-imag(d), real(d))
    end
    x = abs(x0)
    R, Q, Qm1, corrected = _w_parts(x, abs(y))
    if y > 0
        w = corrected ? R + _expmsq_mul(x, y, Q) : R
    else
        # w(z) = 2exp(-z²) - conj(w(conj(z))) for real(z) = x
        isinf(y) && return Complex(NaN, NaN)
        w = _expmsq_mul(x, y, 1 - conj(Qm1)) - conj(R)
    end
    return x0 < 0 ? conj(w) : w             # w(-conj(z)) = conj(w(z))
end

_erfcx(z::Complex{Float64}) = _faddeeva(Complex(-imag(z), real(z)))

# exp(-z²)·R and Q - 1 for w(iz) = R + exp(z²)·Q, for z = x + iy with x ≥ 0, so that
# erfc(z) = exp(-z²)·R + Q and erf(z) = -(exp(-z²)·R + (Q - 1)).
@inline function _erfc_parts(x::Float64, y::Float64)
    R, Q, Qm1, _ = _w_parts(abs(y), x)
    if y > 0                                # iz = -y + ix
        R, Q, Qm1 = conj(R), conj(Q), conj(Qm1)
    end
    return _expmsq_mul(x, y, R), Q, Qm1
end

function _erf(z::Complex{Float64})
    x, y = reim(z)
    iszero(y) && return Complex(erf(x), y)              # preserves the sign of zero
    iszero(x) && return Complex(x, erfi(y))
    (y - x) * (x + y) < -750 && return Complex(copysign(1.0, x))
    (isnan(x) || isnan(y)) && return Complex(NaN, NaN)
    # Near the imaginary axis, the terms of the other formula cancel up to larger |z|; near
    # the real axis, those of the series do.
    2x * x + y * y < 1.5 && return _erf_taylor(z)
    s = copysign(1.0, x)                                # erf(-z) = -erf(z)
    eR, _, Qm1 = _erfc_parts(s * x, s * y)
    return -s * (eR + Qm1)
end

# erf(z) = (2/√π)·Σ (-z²)ⁿ·z/(n!(2n+1)), truncated for |z|² < 3/2
function _erf_taylor(z)
    return z * @inline(evalpoly(-z * z, (1.1283791670955126, 0.37612638903183754,
                                         0.11283791670955126, 0.026866170645131252,
                                         0.005223977625442188, 0.0008548327023450853,
                                         0.00012055332981789664, 1.492565035840625e-5,
                                         1.6462114365889248e-6, 1.6365844691234924e-7,
                                         1.4807192815879218e-8, 1.2290555301717928e-9,
                                         9.422759064650411e-11, 6.7113668551641105e-12,
                                         4.4632242632864775e-13, 2.7835162072109215e-14,
                                         1.6342614095367152e-15, 9.063970842808673e-17,
                                         4.763348040515068e-18, 2.3784598852774293e-19,
                                         1.131218725924631e-20)))
end

function _erfi(z::Complex{Float64})
    e = _erf(Complex(-imag(z), real(z)))
    return Complex(imag(e), -real(e))
end

function _erfc(z::Complex{Float64})
    x, y = reim(z)
    iszero(x) && return Complex(1.0, -erfi(y))
    iszero(y) && return Complex(erfc(x), -y)            # preserves the sign of zero
    (y - x) * (x + y) < -750 && return Complex(x >= 0 ? 0.0 : 2.0)
    (isnan(x) || isnan(y)) && return Complex(NaN, NaN)
    # as in `_erf`, except where 1 - erf(z) cancels
    x < 0.5 && 2x * x + y * y < 1.5 && return 1 - _erf_taylor(z)
    if x > 0
        eR, Q, _ = _erfc_parts(x, y)
        return eR + Q
    else
        eR, _, Qm1 = _erfc_parts(-x, -y)                # erfc(z) = 2 - erfc(-z)
        return (1 - Qm1) - eR
    end
end

function _dawson(z::Complex{Float64})
    spi2 = 0.8862269254527580136490837416705725913990     # √π/2
    x0, y0 = reim(z)
    # Im dawson(x + iy) ≈ y·(1 - 2x·dawson(x)), which changes sign at |x| ≈ 0.924
    iszero(y0) && return Complex(dawson(x0), abs(x0) < 0.924138873004591767 ? y0 : -y0)
    # dawson(iy) = i·(√π/2)·exp(y²)·erf(y)
    iszero(x0) && return Complex(x0, spi2 * _expsq(y0) * erf(y0))
    # The terms of Im dawson(z) cancel in the other formulas here, near the zero above
    abs(y0) <= 0.1 && 0.5 < abs(x0) < 2 && return _dawson_near_real(x0, y0)
    abs2(z) < 1.7 && return _dawson_taylor(z)
    (isnan(x0) || isnan(y0)) && return Complex(NaN, NaN)
    # dawson(z) = (i√π/2)·(exp(-z²) - w(z)), and dawson is odd with real coefficients
    x, y = abs(x0), abs(y0)
    R, _, Qm1, _ = _w_parts(x, y)
    v = R + _expmsq_mul(x, y, Qm1)
    return Complex(copysign(spi2, x0) * imag(v), -copysign(spi2, y0) * real(v))
end

# dawson(x + iy) = Σ cₙ·(iy)ⁿ for |y| ≤ 0.1, truncated after n = 13, where c₀ = dawson(x),
# c₁ = 1 - 2x·c₀ and n·cₙ = -2(x·cₙ₋₁ + cₙ₋₂)
function _dawson_near_real(x::Float64, y::Float64)
    a = dawson(x)
    b = fma(-2x, a, 1.0)
    re, im = a, b
    p = 1.0
    for k in 1:6
        a = -(1 / k) * (x * b + a)          # c₂ₖ
        b = -(2 / (2k + 1)) * (x * a + b)   # c₂ₖ₊₁
        p *= -y * y
        re += p * a
        im += p * b
    end
    return Complex(re, y * im)
end

# dawson(z) = Σ 2ⁿ(-z²)ⁿ·z/(2n+1)!!, truncated for |z|² < 1.7
function _dawson_taylor(z)
    return z * @inline(evalpoly(-z * z, (1.0, 0.6666666666666666, 0.26666666666666666,
                                         0.0761904761904762, 0.016931216931216932,
                                         0.0030784030784030783, 0.0004736004736004736,
                                         6.314672981339648e-5, 7.4290270368701745e-6,
                                         7.820028459863341e-7, 7.447646152250801e-8,
                                         6.476214045435479e-9, 5.180971236348383e-10,
                                         3.8377564713691727e-11, 2.6467286009442573e-12,
                                         1.7075668393188757e-13, 1.0348889935265912e-14,
                                         5.913651391580522e-16, 3.196568319773255e-17,
                                         1.6392658050119255e-18, 7.996418561033783e-20,
                                         3.719264446992458e-21, 1.6530064208855367e-22)))
end
