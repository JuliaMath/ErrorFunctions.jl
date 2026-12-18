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
# w(z) combines two methods:
# - for large |z|, the continued fraction of Gautschi, SIAM J. Numer. Anal. 7 (1970),
#   187–198, and Poppe & Wijers, ACM Trans. Math. Softw. 16 (1990), 38–46;
# - otherwise, the sums of Zaghloul & Ali, "Algorithm 916: Computing the Faddeyeva and
#   Voigt functions", ACM Trans. Math. Softw. 38 (2011), 15.
# On the axes, w(iy) = erfcx(y) and w(x) = exp(-x²) + (2i/√π)·dawson(x) use the real
# functions of this package. The other functions follow from w. Where those formulas
# cancel, they use power series near the origin, and Algorithm 916 forms
# w(z) - exp(-z²) directly.
#
# Compared with the Faddeeva Package, this translation forms z², the arguments of the
# exponentials in Algorithm 916, and the products xy as unevaluated sums of two floats;
# writes the sums of Algorithm 916 in terms of cosh and sinh; uses a smaller Algorithm 916
# parameter a; evaluates the error term Q below in closed form; takes more terms of the
# continued fraction; and replaces the short power series by longer ones on |z| < 1/2.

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
- `ComplexF64`: derived from the
  [Faddeeva Package](http://ab-initio.mit.edu/Faddeeva) by Steven G. Johnson (MIT
  license): the continued fraction of Gautschi (1970) and Poppe & Wijers (1990) for large
  ``|z|``, and Algorithm 916 of Zaghloul & Ali (2011) otherwise, with intermediates
  carried in extra precision where their rounding errors would be amplified.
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

# Im w(x) = (2/√π)·dawson(x) for real x.
@inline _w_im(x::Float64) = 1.1283791670955126 * dawson(x)

# sin(x)/x, given sin(x)
@inline _sinc(x, sinx) = abs(x) < 1e-4 ? 1 - x * x / 6 : sinx / x

# Algorithm 916 parameter a = π/√(-log(ϵ/2) + 7) for ϵ = eps(Float64), so that its
# truncation error, of order exp(-π²/a²), is below 1e-3 ϵ; a is rounded to 46 significant
# bits so that a·n is exact for n < 128. Also a2 = a², c = 2a/π, π/a, exp(-π²/a²), and
# exp(-a²n²) for n = 1, 2, …, 55, followed by zero. gen/faddeeva.jl generates these
# constants.
const W_A = 0.4750358295504782
const W_A2 = 0.22565903935671097
const W_C = 0.3024172016748706
const W_PIA = 6.613380419246801
const W_EXPMPIA2 = 1.0123923538991792e-19
const W_EXPA2N2 = (
    0.797990138517076, 0.4054992895645516, 0.13121325820178942, 0.027037117638259302,
    0.0035476282977010727, 0.00029642230425766313, 1.5771706855974e-5,
    5.343693775634107e-7, 1.1529208086516185e-8, 1.583990022220794e-10,
    1.3857996723350816e-12, 7.720466020344012e-15, 2.7389343725211998e-17,
    6.187493924315788e-20, 8.90108592734236e-23, 8.153916325142329e-26,
    4.756467746632372e-29, 1.7668427985891104e-32, 4.1793266289747167e-36,
    6.295203392098966e-40, 6.038210754898527e-44, 3.6880926045255926e-48,
    1.4344665185166393e-52, 3.552827023407768e-57, 5.603414632316999e-62,
    5.627642555754309e-67, 3.599111482306741e-72, 1.4657474320345394e-77,
    3.801176482644566e-83, 6.2772868409408e-89, 6.601170703595025e-95,
    4.420434927460463e-101, 1.884968464222613e-107, 5.11844716499483e-114,
    8.850491908075853e-121, 9.745219888474806e-128, 6.832992203962926e-135,
    3.0508809166967975e-142, 8.674303960815997e-150, 1.570504066549709e-157,
    1.8106668183971458e-165, 1.3293308066722458e-173, 6.214735429321877e-182,
    1.8501514012890368e-190, 3.5074132798213687e-199, 4.234105390857517e-208,
    3.254853414612935e-217, 1.5932952227806272e-226, 4.966564984388224e-236,
    9.858504510596502e-246, 1.246123268280863e-255, 1.0030117491063682e-265,
    5.140982007982013e-276, 1.677958426526096e-286, 3.487477045467111e-297, 0.0)

const ISPI = 0.56418958354775628694807945156       # 1/√π

# Whether w(z) uses Algorithm 916, for x = |Re z| and ya = |Im z| not NaN. Elsewhere the
# continued fraction is faster. Near the real axis, where the continued fraction loses
# relative accuracy, Algorithm 916 extends to |Re z| ≤ 28.
@inline _w_uses_916(x, ya) =
    !(ya > 7 || (x > 6.5 && (ya > 0.1 || (x > 8 && ya > 1e-10) || x > 28)))

function _faddeeva(z::Complex{Float64})
    x0, y = reim(z)
    iszero(x0) && return Complex(erfcx(y), x0)
    iszero(y) && return Complex(_expmsq(x0), _w_im(x0))
    (isnan(x0) || isnan(y)) && return Complex(NaN, NaN)
    x, ya = abs(x0), abs(y)
    _w_uses_916(x, ya) || return _faddeeva_cf(x0, y)
    return x < 10 ? _faddeeva_916(x0, y) : _faddeeva_916_large(x0, y)
end

# Continued fraction for w(z), for large |z|; w(z) = 2exp(-z²) - w(-z) for Im z < 0.
function _faddeeva_cf(x0::Float64, y::Float64)
    x, ya = abs(x0), abs(y)
    xs = y < 0 ? -x0 : x0                   # Re(z) or Re(-z), whichever has Im ≥ 0
    # The truncated fractions below have relative errors 1/(2|z|²) and 1/(2|z|⁴), at most
    # eps/4 in their ranges, since |z| ≥ (x + |y|)/√2.
    if x + ya > 2e4
        if x + ya > 2e8
            # w(z) = i/(√π z), scaled to avoid overflow
            if x > ya
                yax = ya / xs
                denom = ISPI / (xs + yax * ya)
                ret = Complex(denom * yax, denom)
            elseif isinf(ya)
                return (isnan(x) || y < 0) ? Complex(NaN, NaN) : Complex(0.0, 0.0)
            else
                xya = xs / ya
                denom = ISPI / (xya * xs + ya)
                ret = Complex(denom, denom * xya)
            end
        else
            # w(z) = (i/√π)·z/(z² - 1/2)
            dr = xs * xs - ya * ya - 0.5
            di = 2 * xs * ya
            denom = ISPI / (dr * dr + di * di)
            ret = Complex(denom * (xs * di - ya * dr), denom * (xs * dr + ya * di))
        end
    else
        # Number of terms: the fit of the Faddeeva Package plus one, which keeps the
        # truncation error below eps/4.
        nu = floor(4.9 + 11.398 / (0.08254 * x + 0.1421 * ya + 0.2023))
        wr, wi = xs, ya
        nu = (nu - 1) / 2
        while nu > 0.4
            # w ← z - nu/w
            denom = nu / (wr * wr + wi * wi)
            wr = xs - wr * denom
            wi = ya + wi * denom
            nu -= 0.5
        end
        denom = ISPI / (wr * wr + wi * wi)
        ret = Complex(denom * wi, denom * wr)
    end
    if y < 0
        return _expmsq_mul(x0, y, Complex(2.0)) - ret
    end
    return ret
end

# Algorithm 916 for |Re z| < 10. With x = |Re z|, y = Im z, and the sums
#   S1 = Σ exp(-a²n²)/(a²n² + y²)
#   C  = Σ exp(-a²n²)·cosh(2anx)/(a²n² + y²)
#   S  = Σ an·exp(-a²n²)·sinh(2anx)/(a²n² + y²)
# over n ≥ 1, A = erfcx(y) - c·y·S1 and Q = c - 2y·A,
#   Re w = exp(-x²)·[A·cos(2xy) + c·x·sin(xy)·sinc(xy) + c·y·C]
#   Im w = exp(-x²)·[x·sinc(2xy)·Q + c·S]·sign(Re z).
# 2anx and xy are formed as unevaluated sums (a·n is exact), so that their rounding errors
# are not amplified by cosh, sinh, sin and cos.
#
# c/(2y) + c·y·S1 is the trapezoidal rule with step a for the integral
# erfcx(y) = (2y/π)∫₀^∞ exp(-t²)/(t² + y²) dt, so Q is 4y²/π times the error of that rule,
# a small difference of O(1) terms when y ≥ 1. By the Poisson summation formula, with
# ω = 2π/a,
#   Q = 2y·Σₖ [exp(y(y - kω))·erfc(y - kω/2) + exp(-k²ω²/4)·erfcx(y + kω/2)],  k ≥ 1.
# For 1 ≤ y ≤ 7 the terms k ≥ 2 reduce to 4y·exp(y(y - kω)), and those for k ≥ 4 are
# negligible.
#
# With `minus_expmsq = Val(true)` and y ≥ 0, the function returns w(z) - exp(-z²) instead,
# which replaces A by A - exp(y²) = -exp(y²)·erf(y) - c·y·S1 in Re w and adds
# exp(y² - x²)·sin(2xy) to Im w. Neither form cancels as y → 0.
function _faddeeva_916(x0::Float64, y::Float64,
                       ::Val{minus_expmsq} = Val(false)) where {minus_expmsq}
    a, a2, c = W_A, W_A2, W_C
    ϵ = eps(Float64) / 8
    x = abs(x0)
    y2 = y * y
    S1 = C = S = 0.0
    n = 1
    while true
        t = W_EXPA2N2[n] / (a2 * (n * n) + y2)
        an = a * n
        h, l = two_prod(2an, x)
        em = expm1(h)
        E = em + 1
        iE = 1 / E
        sh = (em + em * iE) / 2
        ch = (E + iE) / 2
        sh, ch = fma(l, ch, sh), fma(l, sh, ch)
        tc, ts = t * ch, (an * t) * sh
        S1 += t
        C += tc
        S += ts
        an > x && t <= ϵ * S1 && tc <= ϵ * C && ts <= ϵ * S && break
        n += 1
    end
    A = erfcx(y) - c * y * S1
    if y >= 1
        ω = 2 * W_PIA
        Q = 2y * (exp(y * (y - ω)) * erfc(y - W_PIA) + W_EXPMPIA2 * erfcx(y + W_PIA) +
                  2 * (exp(y * (y - 2ω)) + exp(y * (y - 3ω))))
    else
        Q = c - 2y * A
    end
    p, pl = two_prod(x0, y)
    sp, cp = sincos(p)
    sp, cp = fma(pl, cp, sp), fma(-pl, sp, cp)
    s2 = 2 * sp * cp                    # sin(2xy)
    c2 = (cp - sp) * (cp + sp)          # cos(2xy)
    im = x0 * _sinc(2p, s2) * Q + c * copysign(S, x0)
    if minus_expmsq
        ey2 = _expsq(y)
        A = -(ey2 * erf(y) + c * y * S1)
        im += ey2 * s2
    end
    re = A * c2 + c * x0 * sp * _sinc(p, sp) + c * y * C
    return _expmsq(x) * Complex(re, im)
end

# Algorithm 916 for |Re z| ≥ 10, where only sum3 and sum5 contribute. The continued
# fraction covers this range except for |Im z| ≤ 1e-10, so the real part needs only
# exp(-x²) besides the sums.
#
# With `minus_expmsq = Val(true)`, the function returns w(z) - exp(-z²) instead, whose
# real part replaces exp(-x²) by exp(-x²)·(1 - exp(y²)·cos(2xy)) = exp(-x²)·(2x² - 1)·y²
# and whose imaginary part gains exp(y² - x²)·sin(2xy) = exp(-x²)·2xy, to the precision
# for |y| ≤ 1e-10.
function _faddeeva_916_large(x0::Float64, y::Float64,
                             ::Val{minus_expmsq} = Val(false)) where {minus_expmsq}
    a, a2, c = W_A, W_A2, W_C
    ϵ = eps(Float64)
    x = abs(x0)
    y2 = y * y
    ex2 = _expmsq(x)
    ret = minus_expmsq ? ex2 * Complex((2 * x * x - 1) * y2, 2 * x0 * y) : Complex(ex2)
    # sum in both directions, starting at n0 = round(x/a)
    n0 = floor(x / a + 0.5)
    dx = a * n0 - x
    sum3 = exp(-dx * dx) / (a2 * (n0 * n0) + y2)
    sum5 = a * n0 * sum3
    exp1 = exp(4a * dx)
    exp1dn = 1.0
    dn = 1
    converged = false
    while n0 - dn > 0
        np, nm = n0 + dn, n0 - dn
        tp = exp(-(a * dn + dx)^2)
        exp1dn *= exp1
        tm = tp * exp1dn                    # exp(-(a·dn - dx)²)
        tp /= a2 * (np * np) + y2
        tm /= a2 * (nm * nm) + y2
        sum3 += tp + tm
        sum5 += a * (np * tp + nm * tm)
        if a * (np * tp + nm * tm) < ϵ * sum5
            converged = true
            break
        end
        dn += 1
    end
    while !converged
        np = n0 + dn
        tp = exp(-(a * dn + dx)^2) / (a2 * (np * np) + y2)
        sum3 += tp
        sum5 += a * np * tp
        converged = a * np * tp < ϵ * sum5
        dn += 1
    end
    return ret + Complex((c / 2) * y * sum3, (c / 2) * copysign(sum5, x0))
end

_erfcx(z::Complex{Float64}) = _faddeeva(Complex(-imag(z), real(z)))

function _erf(z::Complex{Float64})
    x, y = reim(z)
    iszero(y) && return Complex(erf(x), y)              # preserves the sign of zero
    iszero(x) && return Complex(x, erfi(y))
    mRe_z2 = (y - x) * (x + y)                           # Re(-z²), without overflow
    mIm_z2 = -2 * x * y                                  # Im(-z²)
    mRe_z2 < -750 && return Complex(copysign(1.0, x))
    abs2(z) < 0.25 && return _erf_taylor(z)
    (isnan(x) || isnan(y)) && return Complex(NaN, NaN)
    # For small |x|, 1 - exp(-z²)·w(iz) cancels in its real part. There
    # erf(z) = -exp(-z²)·(w(iz) - exp(z²)), whose second factor Algorithm 916 forms without
    # cancellation; erf(-z) = -erf(z).
    if abs(x) < 0.5 && _w_uses_916(abs(y), abs(x))
        ys = x >= 0 ? y : -y                         # Im z or Im(-z), whichever has Re ≥ 0
        v = _expmsq_mul(x, y, _faddeeva_minus_expmsq(Complex(-ys, abs(x))))
        return x >= 0 ? -v : v
    end
    abs(x) < 5e-3 && abs(mIm_z2) < 5e-3 && return _erf_taylor_erfi(x, y)
    # Each sign of x uses the mirror symmetry of w that keeps exp(-z²)·w(…) from
    # overflowing or underflowing.
    if x >= 0
        return 1 - _expmsq_mul(x, y, _faddeeva(Complex(-y, x)))
    else
        return _expmsq_mul(x, y, _faddeeva(Complex(y, -x))) - 1
    end
end

# erf(z) = (2/√π)·Σ (-z²)ⁿ·z/(n!(2n+1)), truncated for |z| < 1/2
function _erf_taylor(z)
    return z * @inline(evalpoly(-z * z, (1.1283791670955126, 0.37612638903183754,
                                         0.11283791670955126, 0.026866170645131252,
                                         0.005223977625442188, 0.0008548327023450853,
                                         0.00012055332981789664, 1.492565035840625e-5,
                                         1.6462114365889248e-6, 1.6365844691234924e-7,
                                         1.4807192815879218e-8, 1.2290555301717928e-9)))
end

# For small |x| and |xy|:
#   erf(x+iy) = erf(iy) + (2/√π)·exp(y²)·[x·(1 - x²(1+2y²)/3 + x⁴(3+12y²+4y⁴)/30 + …)
#                                         - i·x²y·(1 - x²(3+2y²)/6 + …)]
# with erf(iy) = i·erfi(y).
function _erf_taylor_erfi(x, y)
    x2, y2 = x * x, y * y
    re = x * (1.1283791670955125739 -
              x2 * (0.37612638903183752464 + 0.75225277806367504925 * y2) +
              x2 * x2 * (0.11283791670955125739 +
                         y2 * (0.45135166683820502956 + 0.15045055561273500986 * y2)))
    d = x2 * y * (1.1283791670955125739 - x2 * (0.56418958354775628695 +
                                               0.37612638903183752464 * y2))
    expy2 = _expsq(y)
    isfinite(expy2) && return Complex(expy2 * re, erfi(y) - expy2 * d)
    # exp(y²) overflows: apply it as two factors
    h, l = two_prod(y, y)
    e = exp(h / 2)
    e = isfinite(e) ? fma(e, l / 2, e) : e
    return Complex((e * re) * e, (e * (_w_im(y) - d)) * e)
end

function _erfi(z::Complex{Float64})
    e = _erf(Complex(-imag(z), real(z)))
    return Complex(imag(e), -real(e))
end

function _erfc(z::Complex{Float64})
    x, y = reim(z)
    iszero(x) && return Complex(1.0, -erfi(y))
    iszero(y) && return Complex(erfc(x), -y)            # preserves the sign of zero
    mRe_z2 = (y - x) * (x + y)
    mRe_z2 < -750 && return Complex(x >= 0 ? 0.0 : 2.0)
    if x >= 0
        return _expmsq_mul(x, y, _faddeeva(Complex(-y, x)))
    else
        return 2 - _expmsq_mul(x, y, _faddeeva(Complex(y, -x)))
    end
end

# w(z) - exp(-z²) for Im z ≥ 0. Where Algorithm 916 applies, it forms the difference
# without cancellation. Elsewhere |exp(-z²)| is negligible next to Re w(z) or comparable
# to |w(z)|, so the difference does not lose accuracy.
function _faddeeva_minus_expmsq(z::Complex{Float64})
    x0, y = reim(z)
    x = abs(x0)
    if !iszero(x0) && !iszero(y) && !isnan(x0) && !isnan(y) && _w_uses_916(x, y)
        return x < 10 ? _faddeeva_916(x0, y, Val(true)) :
                        _faddeeva_916_large(x0, y, Val(true))
    end
    return _faddeeva(z) - _expmsq_mul(x0, y, Complex(1.0))
end

function _dawson(z::Complex{Float64})
    spi2 = 0.8862269254527580136490837416705725913990     # √π/2
    x, y = reim(z)
    # Im dawson(x + iy) ≈ y·(1 - 2x·dawson(x)), which changes sign at |x| ≈ 0.924
    iszero(y) && return Complex(dawson(x), abs(x) < 0.924138873004591767 ? y : -y)
    # dawson(iy) = i·(√π/2)·exp(y²)·erf(y)
    iszero(x) && return Complex(x, spi2 * _expsq(y) * erf(y))
    abs2(z) < 0.25 && return _dawson_taylor(z)
    isnan(y) && return Complex(NaN, NaN)
    # dawson(z) = (i√π/2)·(exp(-z²) - w(z)), with w(z) = 2exp(-z²) - w(-z) for y < 0
    res = y >= 0 ? -_faddeeva_minus_expmsq(z) : _faddeeva_minus_expmsq(-z)
    return spi2 * Complex(-imag(res), real(res))
end

# dawson(z) = Σ 2ⁿ(-z²)ⁿ·z/(2n+1)!!, truncated for |z| < 1/2
function _dawson_taylor(z)
    return z * @inline(evalpoly(-z * z, (1.0, 0.6666666666666666, 0.26666666666666666,
                                         0.0761904761904762, 0.016931216931216932,
                                         0.0030784030784030783, 0.0004736004736004736,
                                         6.314672981339648e-5, 7.4290270368701745e-6,
                                         7.820028459863341e-7, 7.447646152250801e-8,
                                         6.476214045435479e-9, 5.180971236348383e-10)))
end
