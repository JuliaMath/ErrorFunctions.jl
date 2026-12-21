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
- `ComplexF16`: computed in `ComplexF32`.
- `ComplexF32`/`ComplexF64`: power series near the origin, otherwise the modified
  trapezoidal rules of
  [Al Azah & Chandler-Wilde (2021)](https://arxiv.org/abs/2010.05659) with step 1/2.
  Parts of the code derive from the
  [Faddeeva Package](http://ab-initio.mit.edu/Faddeeva) by Steven G. Johnson (MIT
  license).
"""
faddeeva(z::Number) = _faddeeva(float(complex(z)))

for f in (:_faddeeva, :_erf, :_erfc, :_erfcx, :_erfi, :_dawson)
    @eval $f(z::Complex{Float16}) = Complex{Float16}($f(Complex{Float32}(z)))
end

# p + e = a·b exactly
@inline function two_prod(a, b)
    p = a * b
    return p, fma(a, b, -p)
end

# Base computes sincos(::Float32) and sincospi(::Float32) in Float64, which costs about a
# third of the time of the Float32 methods below. These stay in Float32. `_sincos` returns
# NaN for infinite x instead of throwing an error.
@inline _sincos(x::Float64) = isfinite(x) ? sincos(x) : (NaN, NaN)
@inline function _sincos(x::Float32)
    abs(x) <= 1000 || return isfinite(x) ? sincos(x) : (NaN32, NaN32)
    k = round(x * 0.63661975f0)                         # x = k·π/2 + r
    r = fma(-k, -4.371139f-8, fma(-k, 1.5707964f0, x))
    return _sincos_quadrant(r, k)
end
_sincospi(x::Float64) = sincospi(x)
@inline function _sincospi(x::Float32)                  # for |x| ≤ 1
    k = round(2x)
    return _sincos_quadrant(3.1415927f0 * (x - k / 2), k)
end

# sin and cos of k·π/2 + r for |r| ≤ π/4; gen/faddeeva.jl generates the coefficients
@inline function _sincos_quadrant(r::Float32, k::Float32)
    z = r * r
    s = fma(r * z, @inline(evalpoly(z, (-0.16666664f0, 0.008332748f0, -0.0001958789f0))), r)
    c = fma(z, fma(z, @inline(evalpoly(z, (0.041666664f0, -0.0013888302f0, 2.4547942f-5))),
                   -0.5f0), 1.0f0)
    n = unsafe_trunc(Int32, k)
    s, c = ifelse(isodd(n), c, s), ifelse(isodd(n), s, c)
    return ifelse(iszero(n & Int32(2)), s, -s),
           ifelse(iszero((n + Int32(1)) & Int32(2)), c, -c)
end

# exp(-z²)·v for z = x + iy. Re(-z²) and Im(-z²) are formed as unevaluated sums, so that
# their rounding errors are not amplified by `exp`, `cos` and `sin`. When exp(Re(-z²))
# overflows, it is applied as two factors, so that a finite product stays finite.
@inline function _expmsq_mul(x::T, y::T, v::Complex{T}) where {T<:Union{Float32,Float64}}
    big = T === Float32 ? T(0x1p60) : T(0x1p500)        # its square does not overflow
    if abs(x) < big && abs(y) < big
        x2, x2l = two_prod(x, x)
        y2, y2l = two_prod(y, y)
        r, rl = two_sum(y2, -x2)
        rl += y2l - x2l
        t = -2x                             # exact
        p, pl = two_prod(t, y)
    else
        r, rl = (y - x) * (x + y), zero(T)
        p, pl = -2x * y, zero(T)
    end
    # exp(r) underflows to zero for r < -746; the phase may then be infinite or NaN
    r < -746 && isfinite(v) && return zero(v)
    s, c = _sincos(p)
    uv = Complex(fma(-pl, s, c), fma(pl, c, s)) * v
    if r < (T === Float32 ? 88 : 709)
        e = exp(r)
        return fma(e, rl, e) * uv
    else
        e = exp(r / 2)
        e = isfinite(e) ? fma(e, rl / 2, e) : e
        return (e * uv) * e
    end
end

# exp(-x²) and exp(x²) for real x, with the rounding error of x² kept out of `exp`.
@inline function _expmsq(x::T) where {T<:Union{Float32,Float64}}
    h, l = two_prod(x, x)
    h > 746 && return zero(T)              # exp(-h) underflows, and l may be NaN
    e = exp(-h)
    return fma(-e, l, e)
end
@inline function _expsq(x::T) where {T<:Union{Float32,Float64}}
    h, l = two_prod(x, x)
    e = exp(h)
    return isfinite(e) ? fma(e, l, e) : e
end

const ISPI = 0.56418958354775628694807945156       # 1/√π

# exp(-t²)/π for t = 0, 1/2, … (the first halved) and for t = 1/4, 3/4, …. For Float32, the
# negligible weights are zero; 16 of them fill the SIMD lanes. gen/faddeeva.jl generates
# these constants.
w_trap(::Type{Float64}) = (
    0.15915494309189535, 0.24789998861930593, 0.11709966304863832, 0.033549615174146834,
    0.005830048930056387, 0.00061448263638567, 3.9282560692794874e-5,
    1.5231501724646621e-6, 3.582105865656037e-8, 5.109599595451596e-10,
    4.4206698309835716e-12, 2.3197546274792352e-14, 7.383270480955346e-17)
w_mid(::Type{Float64}) = (
    0.29902446510372366, 0.18136750608957886, 0.06672137678689243, 0.014887551487783037,
    0.002014810997298772, 0.00016538575794068584, 8.234072037663923e-6,
    2.4864743044832886e-7, 4.55413654670324e-9, 5.059188713200906e-11,
    3.4088545407919113e-13, 1.3931209375186925e-15, 3.4532015562339372e-18)
w_trap(::Type{Float32}) = (
    0.15915494f0, 0.2479f0, 0.117099665f0, 0.033549614f0, 0.005830049f0, 0.0006144826f0,
    3.928256f-5, 1.5231502f-6, 3.582106f-8, 5.1095994f-10, 4.42067f-12, 0.0f0, 0.0f0,
    0.0f0, 0.0f0, 0.0f0)
w_mid(::Type{Float32}) = (
    0.29902446f0, 0.1813675f0, 0.06672138f0, 0.014887552f0, 0.002014811f0, 0.00016538576f0,
    8.234072f-6, 2.4864744f-7, 4.5541366f-9, 5.059189f-11, 3.4088544f-13, 0.0f0, 0.0f0,
    0.0f0, 0.0f0, 0.0f0)

# (2ihz/π)·Σ exp(-t²)/(z² - t²) for z = x + iy, h = 1/2 and t = t0, t0 + h, …. The terms of
# the real part are all positive.
@inline function _w_sum(x::T, y::T, t0::T, weights::NTuple{N,T}) where {T,N}
    y2 = y * y
    r2 = fma(x, x, y2)
    q = 4 * (x * x) * y2
    re = im = zero(T)
    @inbounds @simd for n in 1:N
        t = t0 + T(n - 1) / 2               # exact, as is t²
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
@inline function _w_parts(x::T, y::T) where {T<:Union{Float32,Float64}}
    zQ, mQ = Complex(zero(T)), Complex(-one(T))
    # the relative error of the asymptotic form is 1/(2|z|²)
    x + y > (T === Float32 ? T(1e4) : T(2e8)) && return _w_asymptotic(x, y), zQ, mQ, false
    if y > T(6.28) || (x > T(6.5) && (y > T(0.1) || (x > 8 && y > T(1e-10)) || x > 28))
        return _w_sum(x, y, T(0.25), w_mid(T)), zQ, mQ, false
    end
    f = 2x - round(2x)                      # x/h modulo 1, exact
    mid = abs(f) <= T(0.25)
    R = _w_sum(x, y, ifelse(mid, T(0.25), zero(T)), ifelse(mid, w_mid(T), w_trap(T)))
    sn, cs = _sincospi(2f)
    # The choice of rule makes ±cs ≥ 0, so nothing below cancels.
    sn, cs = ifelse(mid, sn, -sn), ifelse(mid, cs, -cs)
    em = expm1(T(12.566370614359172) * y)   # exp(2πy/h) - 1
    E = em + 1
    iE = 1 / E
    D = (E + iE) / 2 + cs
    return R, Complex((iE + cs) / D, sn / D), Complex(-(em + em * iE) / (2D), sn / D), true
end

# w(z) ≈ i/(√π·z) for large |z| and x, y ≥ 0, scaled to avoid overflow
@inline function _w_asymptotic(x::T, y::T) where {T<:Union{Float32,Float64}}
    if x > y
        s = y / x
        d = T(ISPI) / (x + s * y)
        return Complex(d * s, d)
    elseif isinf(y)
        return Complex(zero(T), zero(T))
    else
        s = x / y
        d = T(ISPI) / (s * x + y)
        return Complex(d, d * s)
    end
end

function _faddeeva(z::Complex{T}) where {T<:Union{Float32,Float64}}
    x0, y = reim(z)
    iszero(x0) && return Complex(erfcx(y), x0)
    iszero(y) && return Complex(_expmsq(x0), T(2 * ISPI) * dawson(x0))
    (isnan(x0) || isnan(y)) && return Complex(T(NaN), T(NaN))
    # For larger Im z, the terms here cancel; for smaller Im z, those of the other formula do.
    if y < T(0.3) && abs2(z) < T(1.7)
        d = T(2 * ISPI) * _dawson_taylor(z)
        return _expmsq_mul(x0, y, Complex(one(T))) + Complex(-imag(d), real(d))
    end
    x = abs(x0)
    R, Q, Qm1, corrected = _w_parts(x, abs(y))
    if y > 0
        w = corrected ? R + _expmsq_mul(x, y, Q) : R
    else
        # w(z) = 2exp(-z²) - conj(w(conj(z))) for real(z) = x
        isinf(y) && return Complex(T(NaN), T(NaN))
        w = _expmsq_mul(x, y, 1 - conj(Qm1)) - conj(R)
    end
    return x0 < 0 ? conj(w) : w             # w(-conj(z)) = conj(w(z))
end

_erfcx(z::Complex{<:Union{Float32,Float64}}) = _faddeeva(Complex(-imag(z), real(z)))

# exp(-z²)·R and Q - 1 for w(iz) = R + exp(z²)·Q, for z = x + iy with x ≥ 0, so that
# erfc(z) = exp(-z²)·R + Q and erf(z) = -(exp(-z²)·R + (Q - 1)).
@inline function _erfc_parts(x::T, y::T) where {T<:Union{Float32,Float64}}
    R, Q, Qm1, _ = _w_parts(abs(y), x)
    if y > 0                                # iz = -y + ix
        R, Q, Qm1 = conj(R), conj(Q), conj(Qm1)
    end
    return _expmsq_mul(x, y, R), Q, Qm1
end

function _erf(z::Complex{T}) where {T<:Union{Float32,Float64}}
    x, y = reim(z)
    iszero(y) && return Complex(erf(x), y)              # preserves the sign of zero
    iszero(x) && return Complex(x, erfi(y))
    (y - x) * (x + y) < -750 && return Complex(copysign(one(T), x))
    (isnan(x) || isnan(y)) && return Complex(T(NaN), T(NaN))
    # Near the imaginary axis, the terms of the other formula cancel up to larger |z|; near
    # the real axis, those of the series do.
    _use_erf_taylor(x, y) && return _erf_taylor(z)
    s = copysign(one(T), x)                             # erf(-z) = -erf(z)
    eR, _, Qm1 = _erfc_parts(s * x, s * y)
    return -s * (eR + Qm1)
end

# erf(z) = (2/√π)·Σ (-z²)ⁿ·z/(n!(2n+1)), truncated for |z| < 1.6
@inline _use_erf_taylor(x::T, y::T) where {T} = T(3.4) * x * x + y * y < T(2.56)
_erf_taylor(z::Complex{T}) where {T} = z * @inline(evalpoly(-z * z, erf_taylor(T)))
erf_taylor(::Type{Float64}) =
    (1.1283791670955126, 0.37612638903183754, 0.11283791670955126, 0.026866170645131252,
     0.005223977625442188, 0.0008548327023450853, 0.00012055332981789664,
     1.492565035840625e-5, 1.6462114365889248e-6, 1.6365844691234924e-7,
     1.4807192815879218e-8, 1.2290555301717928e-9, 9.422759064650411e-11,
     6.7113668551641105e-12, 4.4632242632864775e-13, 2.7835162072109215e-14,
     1.6342614095367152e-15, 9.063970842808673e-17, 4.763348040515068e-18,
     2.3784598852774293e-19, 1.131218725924631e-20, 5.136209054585811e-22,
     2.2308786802746453e-23, 9.28672901131906e-25, 3.71153285316323e-26,
     1.4263930180784176e-27)
erf_taylor(::Type{Float32}) =
    (1.1283792f0, 0.37612638f0, 0.11283792f0, 0.026866172f0, 0.005223978f0, 0.0008548327f0,
     0.000120553326f0, 1.492565f-5, 1.6462114f-6, 1.6365844f-7, 1.4807193f-8, 1.2290555f-9,
     9.422759f-11, 6.7113667f-12, 4.4632242f-13, 2.7835163f-14)

function _erfi(z::Complex{<:Union{Float32,Float64}})
    e = _erf(Complex(-imag(z), real(z)))
    return Complex(imag(e), -real(e))
end

function _erfc(z::Complex{T}) where {T<:Union{Float32,Float64}}
    x, y = reim(z)
    iszero(x) && return Complex(one(T), -erfi(y))
    iszero(y) && return Complex(erfc(x), -y)            # preserves the sign of zero
    (y - x) * (x + y) < -750 && return Complex(x >= 0 ? zero(T) : T(2))
    (isnan(x) || isnan(y)) && return Complex(T(NaN), T(NaN))
    # as in `_erf`, except where 1 - erf(z) cancels
    x < T(0.5) && _use_erf_taylor(x, y) && return 1 - _erf_taylor(z)
    if x > 0
        eR, Q, _ = _erfc_parts(x, y)
        return eR + Q
    else
        eR, _, Qm1 = _erfc_parts(-x, -y)                # erfc(z) = 2 - erfc(-z)
        return (1 - Qm1) - eR
    end
end

function _dawson(z::Complex{T}) where {T<:Union{Float32,Float64}}
    spi2 = T(0.8862269254527580136490837416705725913990)  # √π/2
    x0, y0 = reim(z)
    # Im dawson(x + iy) ≈ y·(1 - 2x·dawson(x)), which changes sign at |x| ≈ 0.924
    iszero(y0) && return Complex(dawson(x0), abs(x0) < T(0.924138873004591767) ? y0 : -y0)
    # dawson(iy) = i·(√π/2)·exp(y²)·erf(y)
    iszero(x0) && return Complex(x0, spi2 * _expsq(y0) * erf(y0))
    # The terms of Im dawson(z) cancel in the other formulas here, near the zero above
    abs(y0) <= T(0.1) && T(0.5) < abs(x0) < 2 && return _dawson_near_real(x0, y0)
    abs2(z) < T(1.7) && return _dawson_taylor(z)
    (isnan(x0) || isnan(y0)) && return Complex(T(NaN), T(NaN))
    # dawson(z) = (i√π/2)·(exp(-z²) - w(z)), and dawson is odd with real coefficients
    x, y = abs(x0), abs(y0)
    R, _, Qm1, _ = _w_parts(x, y)
    v = R + _expmsq_mul(x, y, Qm1)
    return Complex(copysign(spi2, x0) * imag(v), -copysign(spi2, y0) * real(v))
end

# dawson(x + iy) = Σ cₙ·(iy)ⁿ for |y| ≤ 0.1, truncated after n = 13 (Float64) or n = 7
# (Float32), where c₀ = dawson(x), c₁ = 1 - 2x·c₀ and n·cₙ = -2(x·cₙ₋₁ + cₙ₋₂)
function _dawson_near_real(x::T, y::T) where {T<:Union{Float32,Float64}}
    a = dawson(x)
    b = fma(-2x, a, one(T))
    re, im = a, b
    p = one(T)
    for k in 1:(T === Float32 ? 3 : 6)
        a = -(1 / T(k)) * (x * b + a)           # c₂ₖ
        b = -(2 / T(2k + 1)) * (x * a + b)      # c₂ₖ₊₁
        p *= -y * y
        re += p * a
        im += p * b
    end
    return Complex(re, y * im)
end

# dawson(z) = Σ 2ⁿ(-z²)ⁿ·z/(2n+1)!!, truncated for |z|² < 1.7
_dawson_taylor(z::Complex{T}) where {T} = z * @inline(evalpoly(-z * z, dawson_taylor(T)))
dawson_taylor(::Type{Float64}) =
    (1.0, 0.6666666666666666, 0.26666666666666666, 0.0761904761904762, 0.016931216931216932,
     0.0030784030784030783, 0.0004736004736004736, 6.314672981339648e-5,
     7.4290270368701745e-6, 7.820028459863341e-7, 7.447646152250801e-8,
     6.476214045435479e-9, 5.180971236348383e-10, 3.8377564713691727e-11,
     2.6467286009442573e-12, 1.7075668393188757e-13, 1.0348889935265912e-14,
     5.913651391580522e-16, 3.196568319773255e-17, 1.6392658050119255e-18,
     7.996418561033783e-20, 3.719264446992458e-21, 1.6530064208855367e-22)
dawson_taylor(::Type{Float32}) =
    (1.0f0, 0.6666667f0, 0.26666668f0, 0.07619048f0, 0.016931217f0, 0.0030784032f0,
     0.00047360046f0, 6.314673f-5, 7.429027f-6, 7.8200287f-7, 7.447646f-8, 6.4762142f-9,
     5.180971f-10, 3.8377565f-11, 2.6467285f-12)
