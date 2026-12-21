@doc raw"""
    erfi(x)

Compute the imaginary error function of ``x``, defined by

```math
\operatorname{erfi}(x)
= -i \operatorname{erf}(ix)
= \frac{2}{\sqrt{\pi}} \int_0^x \exp(t^2) \; \mathrm{d}t
\quad \text{for} \quad x \in \mathbb{C} \, .
```

External links:
[Wikipedia](https://en.wikipedia.org/wiki/Error_function#Imaginary_error_function).

See also: [`erf(x)`](@ref erf), [`dawson(x)`](@ref dawson).

# Extended help

## Implementation
- `Float16`: computed in `Float32`.
- `Float32`/`Float64`: a polynomial for ``|x| < 0.75``; otherwise
  ``\operatorname{erfi}(x) = \frac{2}{\sqrt{\pi}} e^{x^2} \operatorname{dawson}(x)``, with
  ``x^2``, ``e^{x^2}`` and the product carried in extra precision.
- `BigFloat`: the power series [DLMF 7.6.1](https://dlmf.nist.gov/7.6.1) with ``z = ix``,
  or ``\frac{2}{\sqrt{\pi}} e^{x^2} \operatorname{dawson}(x)`` for large ``x``.
- `Complex`: power series for ``|x| < 1/2``, otherwise from [`faddeeva`](@ref);
  `ComplexF16` and `ComplexF32` are computed in `ComplexF64`.
"""
erfi(x::Number) = _erfi(float(x))

@doc raw"""
    dawson(x)

Compute the Dawson function (scaled imaginary error function) of ``x``, defined by

```math
\operatorname{dawson}(x)
= \frac{\sqrt{\pi}}{2} e^{-x^2} \operatorname{erfi}(x)
= e^{-x^2} \int_0^x \exp(t^2) \; \mathrm{d}t
\quad \text{for} \quad x \in \mathbb{C} \, .
```

This is the accurate version of ``\frac{\sqrt{\pi}}{2} e^{-x^2} \operatorname{erfi}(x)``
for large ``x``.

External links: [DLMF 7.2.5](https://dlmf.nist.gov/7.2.5),
[Wikipedia](https://en.wikipedia.org/wiki/Dawson_function).

See also: [`erfi(x)`](@ref erfi).

# Extended help

## Implementation
- `Float16`: computed in `Float32`.
- `Float32`/`Float64`: a polynomial for ``|x| < 0.75``, rational functions on four
  intervals up to ``|x| = 6``, and a polynomial in ``1/x^2`` beyond. Each is written as an
  exactly representable constant plus a correction that is small next to it.
- `BigFloat`: ``e^{-x^2}`` times the power series of ``\int_0^x \exp(t^2) \, \mathrm{d}t``,
  with guard bits, or the asymptotic series
  ``\operatorname{dawson}(x) \sim \frac{1}{2x} \sum_{k \ge 0} \frac{(2k-1)!!}{(2x^2)^k}``
  for large ``x``.
- `Complex`: power series for ``|x| < 1/2``, otherwise from [`faddeeva`](@ref);
  `ComplexF16` and `ComplexF32` are computed in `ComplexF64`.
"""
dawson(x::Number) = _dawson(float(x))

function _dawson(x::T) where {T<:Union{Float32,Float64}}
    a = abs(x)
    if a < T(0.75)
        y = _dawson_small(a)
    elseif isinf(a)
        y = zero(T)
    else
        q, r = _dawson_parts(a)
        y = q + r
    end
    return copysign(y, x)
end

# dawson'(x) = 1 - 2x·dawson(x), given D = dawson(x). For |x| ≥ 6 the two terms cancel
# more and more, so the tail form 2a·dawson(a) = 1 + t·P(t) of `_dawson_parts` gives
# dawson'(x) = -t·P(t) directly.
_dawson_deriv(x::Number, D) = 1 - 2 * x * D

function _dawson_deriv(x::T, D::T) where {T<:Union{Float32,Float64}}
    a = abs(x)
    a < 6 && return 1 - 2 * x * D
    t = inv(a)^2
    return -t * @inline(evalpoly(t, dawson_tail(T)))
end

_dawson_deriv(x::Float16, D::Float16) = Float16(_dawson_deriv(Float32(x), Float32(D)))

# dawson(a) = a·(1 + c) for 0 ≤ a < 0.75, with c = -(2/3)·s + s²·P(s), s = a², and P a
# polynomial. s, the product s·(2/3) and the products and sums that form the result are
# carried as unevaluated sums of two floats, so that the rounding errors that remain are
# those of terms small next to the result.
@inline function _dawson_small(a::T) where {T}
    s = a * a
    sl = fma(a, a, -s)
    kh, kl = dawson_2_3(T)
    r = fma(s * s, @inline(evalpoly(s, dawson_small(T))), -fma(s, kl, sl * kh))
    p = -s * kh
    ch, cl = fast_two_sum(p, r)
    cl += fma(-s, kh, -p)
    m = a * ch
    y, yl = fast_two_sum(a, m)
    return y + (yl + (fma(a, ch, -m) + a * cl))
end

function _erfi(x::T) where {T<:Union{Float32,Float64}}
    a = abs(x)
    a < T(0.75) && return copysign(_erfi_small(a), x)
    a < erfi_xmax(T) || return isnan(x) ? x : copysign(T(Inf), x)
    Kh, Kl = erfi_2_sqrtpi(T)
    q, r = _dawson_parts(a)
    # (2/√π)·dawson(a) = ph + pl
    ph = q * Kh
    pl = fma(q, Kh, -ph) + fma(q, Kl, r * Kh)
    # exp(a²)·(ph + pl) = 2^k·(1 + eh + el)·(ph + pl)
    k, eh, el = _exp_square(a)
    m = eh * ph
    y, yl = fast_two_sum(ph, m)                  # |eh| < 1/2
    y += yl + (fma(eh, ph, -m) + fma(el, ph, pl * (1 + eh)))
    # 2^k·y, in two steps because 2^k can exceed floatmax(T)
    n = unsafe_trunc(Int, k)
    return copysign(y * pow2(T, n >> 1) * pow2(T, n - (n >> 1)), x)
end

# erfi(a) = a·(K + c) for 0 ≤ a < 0.75, with K = 2/√π, c = (K/3)·s + s²·P(s), s = a², and
# P a polynomial, evaluated like `_dawson_small`. a is scaled by 2^(p+2), p the precision of
# T, so that the low-order parts stay normal for a near floatmin(T); scaling back is exact
# unless the result is subnormal.
@inline function _erfi_small(a::T) where {T}
    s = a * a
    sl = fma(a, a, -s)
    Kh, Kl = erfi_2_sqrtpi(T)
    kh, kl = erfi_2_3sqrtpi(T)
    r = fma(s * s, @inline(evalpoly(s, erfi_small(T))), fma(s, kl, sl * kh))
    p = s * kh
    ch, cl = fast_two_sum(p, r)
    cl += fma(s, kh, -p)
    gh, gl = fast_two_sum(Kh, ch)
    gl += Kl + cl
    b = a * pow2(T, precision(T) + 2)
    m = b * gh
    y = m + (fma(b, gh, -m) + b * gl)
    return y * pow2(T, -precision(T) - 2)
end

# erfi(x) overflows for |x| above about 26.71 (Float64) and 9.57 (Float32)
erfi_xmax(::Type{Float64}) = 27.0
erfi_xmax(::Type{Float32}) = 10.0f0

# exp(a²) = 2^k·(1 + eh + el) for 0.75 ≤ a < erfi_xmax, with eh + el = exp(r) - 1 carried
# as an unevaluated sum of two floats. Here a² = h + l exactly, k = round(h/log(2)),
# r = h - k·log(2)_hi is exact (|r| ≤ 0.35, and r is a multiple of ulp(1/2)), and
# rlo = l - k·log(2)_lo enters to first order. expm1(r) = r + r²/2 + r³·Q(r), with Q a
# polynomial.
@inline function _exp_square(a::T) where {T}
    ln2hi, ln2lo = erfi_ln2(T)
    h = a * a
    l = fma(a, a, -h)
    k = round(h * T(1.4426950408889634))        # h/log(2)
    r = fma(-k, ln2hi, h)
    rlo = fma(-k, ln2lo, l)
    r2 = r * r
    eh, el = fast_two_sum(r, r2 / 2)
    el += fma(r2 * r, @inline(evalpoly(r, erfi_expm1_poly(T))), fma(r, r, -r2) / 2)
    el += fma(eh + el, rlo, rlo)                 # exp(r + rlo) = exp(r)·(1 + rlo)
    return k, eh, el
end
erfi_ln2(::Type{Float32}) = erfc_ln2(Float32)
erfi_expm1_poly(::Type{Float32}) = erfc_expm1_poly(Float32)

# dawson(a) = q + r for 0.75 ≤ a < ∞, with |r| ≤ ulp(q). Each piece is an exactly
# representable constant plus a correction that is small next to it:
# - a < 1.25, around the maximum of dawson at xc ≈ 0.924:
#       dawson(a) = c0 + R(a - xc), where a - xc is exact;
# - 1.25 ≤ a < 6, on three intervals:
#       2a·dawson(a) = c + R(a² - s0),
#   with c and s0 chosen per interval; a² - s0 = fma(a, a, -s0) has a single rounding;
# - a ≥ 6, from the asymptotic expansion:
#       2a·dawson(a) = 1 + t·P(t),   t = 1/a².
# R are rational functions and P a polynomial. Dividing c + R by 2a is corrected for its
# rounding, so the result has the accuracy of the sum. gen/dawson.jl generates the
# coefficients.
@inline function _dawson_parts(a::T) where {T}
    if a < T(1.25)
        xc, c0 = dawson_peak(T)
        return fast_two_sum(c0, _ratio(a - xc, dawson_peak_num(T), dawson_peak_den(T)))
    end
    rx = 1 / a
    if a < T(2)
        v = fma(a, a, -T(2.25))
        yh, yl = fast_two_sum(T(1.28125), _ratio(v, dawson_mid1_num(T), dawson_mid1_den(T)))
    elseif a < T(3.5)
        v = fma(a, a, -T(4))
        yh, yl = fast_two_sum(T(1.125), _ratio(v, dawson_mid2_num(T), dawson_mid2_den(T)))
    elseif a < T(6)
        v = fma(a, a, -T(12.25))
        yh, yl = fast_two_sum(T(1.03125), _ratio(v, dawson_mid3_num(T), dawson_mid3_den(T)))
    else
        t = rx * rx
        yh, yl = fast_two_sum(one(T), t * @inline(evalpoly(t, dawson_tail(T))))
    end
    # (yh + yl)/(2a) = q + r
    yh, yl = yh / 2, yl / 2
    q = yh * rx
    return q, (fma(-q, a, yh) + yl) * rx
end

# Float64
dawson_2_3(::Type{Float64}) = (0.6666666666666666, 3.700743415417188e-17)
dawson_small(::Type{Float64}) =
    (0.266666666666666, -0.07619047619044052, 0.016931216930440186, -0.003078403069359151,
     0.0004736004099123562, -6.314644198107032e-5, 7.428171338845601e-6,
     -7.803330674159107e-7, 7.240623953760373e-8, -4.975012985226254e-9)
erfi_2_sqrtpi(::Type{Float64}) = (1.1283791670955126, 1.533545961316588e-17)
erfi_2_3sqrtpi(::Type{Float64}) = (0.37612638903183754, -1.3391897206030649e-17)
erfi_small(::Type{Float64}) =
    (0.1128379167095511, 0.026866170645140353, 0.00522397762524006, 0.0008548327047337824,
     0.00012055331282674824, 1.4925727501554883e-5, 1.645982657987334e-6,
     1.640990729139619e-7, 1.427839437535339e-8, 1.5834005654834179e-9)
dawson_peak(::Type{Float64}) = (0.924138873, 0.5410442246351816)
dawson_peak_num(::Type{Float64}) =
    (5.065888769521189e-17, 4.9688211808849204e-12, -0.5410442246317914,
     -0.5357747296992432, 0.07870219966986364, -0.09157266433639757, -0.030989844315198075,
     -0.0008592707700479701)
dawson_peak_den(::Type{Float64}) =
    (1.0, 1.6063530917723867, 1.059521147507018, 0.8418665463500885, 0.3090203273602501,
     0.15942929780014306, 0.031193176896008548, 0.010843599315318371)
dawson_mid1_num(::Type{Float64}) =
    (0.0034972132561958765, 0.0026056774048041653, -0.06288175691090792,
     0.001683999186788151, -0.001136566209420951, 9.94114404947504e-6,
     -3.124440657027014e-6, 2.0221098508032264e-10)
dawson_mid1_den(::Type{Float64}) =
    (1.0, 0.529996257482202, 0.13050778178401393, 0.01950107211597648,
     0.0019272655194367597, 0.0001274277649129199, 5.2972906860574165e-6,
     1.0899545388637523e-7)
dawson_mid2_num(::Type{Float64}) =
    (0.08036155569516787, -0.008708917359731347, -0.01362190915090586,
     -0.001248946397964195, -0.00036784644042801504, -2.2258220669083483e-5,
     -2.270456191595193e-6, -9.661213106497225e-8, -3.906636713363249e-9,
     -7.653096813295816e-11)
dawson_mid2_den(::Type{Float64}) =
    (1.0, 0.5721945459588124, 0.15652376459376655, 0.02705228225592592,
     0.0032833614958477364, 0.00029339916233526943, 1.9585895783678696e-5,
     9.616559431421285e-7, 3.254877344357153e-8, 6.223866069735934e-10)
dawson_mid3_num(::Type{Float64}) =
    (0.01610115156529539, 0.00418699184087623, 0.0002727387125625724, -6.378571203085976e-5,
     -1.9076034985279808e-5, -2.6651496247672443e-6, -2.5375278899581943e-7,
     -1.7538442981295213e-8, -9.299705580323218e-10, -3.400490940500009e-11,
     -9.838052929184815e-13)
dawson_mid3_den(::Type{Float64}) =
    (1.0, 0.5458688327991332, 0.1442512947020281, 0.024561346977928108,
     0.0030057254514702044, 0.00027916956840124524, 2.0180502533433134e-5,
     1.1434002780492625e-6, 4.981435603259924e-8, 1.5918622520454839e-9,
     3.148178381535443e-11)
dawson_tail(::Type{Float64}) =
    (0.4999999999999971, 0.750000000009293, 1.8749999896242726, 6.562505841318165,
     29.529307225370776, 162.83795253098316, 995.3859605021536, 14021.741551668281,
     -368545.7387484372, 2.2573198134527594e7, -7.56364987893608e8, 1.7611092813276295e10,
     -2.4000142297086874e11, 1.5363929888789373e12)
erfi_ln2(::Type{Float64}) = (0.6931471805599453, 2.3190468138462996e-17)
erfi_expm1_poly(::Type{Float64}) =
    (0.16666666666666677, 0.04166666666666657, 0.00833333333332126, 0.0013888888888947024,
     0.00019841269887560064, 2.4801587191989627e-5, 2.7557242365786675e-6,
     2.755738975482919e-7, 2.510979719704939e-8, 2.087894820065201e-9)

# Float32
dawson_2_3(::Type{Float32}) = (0.6666667f0, -1.9868216f-8)
dawson_small(::Type{Float32}) =
    (0.26666647f0, -0.07618699f0, 0.016908554f0, -0.003009148f0, 0.00037118178f0)
erfi_2_sqrtpi(::Type{Float32}) = (1.1283792f0, -5.8635383f-8)
erfi_2_3sqrtpi(::Type{Float32}) = (0.37612638f0, 1.0257194f-8)
erfi_small(::Type{Float32}) =
    (0.11283798f0, 0.026865026f0, 0.00523144f0, 0.00083248276f0, 0.00015144744f0)
dawson_peak(::Type{Float32}) = (0.92413884f0, 0.54104424f0)
dawson_peak_num(::Type{Float32}) =
    (-1.0611659f-8, 2.5811223f-8, -0.54104424f0, 0.094660275f0, -0.08023022f0)
dawson_peak_den(::Type{Float32}) =
    (1.0f0, 0.44113445f0, 0.6353865f0, 0.16039325f0, 0.120632686f0)
dawson_mid1_num(::Type{Float32}) =
    (0.0034972134f0, 0.0026971635f0, -0.06284314f0, 1.5177144f-5, -0.00056249124f0)
dawson_mid1_den(::Type{Float32}) =
    (1.0f0, 0.5561549f0, 0.13592635f0, 0.017904358f0, 0.0011425412f0)
dawson_mid2_num(::Type{Float32}) =
    (0.08036155f0, 0.0048467233f0, -0.017396485f0, -0.0028029736f0, -0.00041157912f0,
     -5.733625f-5)
dawson_mid2_den(::Type{Float32}) =
    (1.0f0, 0.7408763f0, 0.2243661f0, 0.043146025f0, 0.0048146895f0, 0.00046651228f0)
dawson_mid3_num(::Type{Float32}) =
    (0.016101152f0, 0.0013893822f0, -7.8649864f-5, -8.939043f-5, -9.116269f-6)
dawson_mid3_den(::Type{Float32}) =
    (1.0f0, 0.3721172f0, 0.072762996f0, 0.0075289235f0, 0.00029170848f0)
dawson_tail(::Type{Float32}) =
    (0.5000001f0, 0.74993473f0, 1.8853148f0, 5.867107f0, 49.56546f0)

_erfi(x::Float16) = Float16(_erfi(Float32(x)))
_dawson(x::Float16) = Float16(_dawson(Float32(x)))

# BigFloat. With S(x) = Σₙ x^(2n+1)/(n!(2n+1)) = ∫₀ˣ exp(t²) dt, erfi(x) = (2/√π)·S(x) and
# dawson(x) = exp(-x²)·S(x). The terms of S are all positive. For x² > p + 16, with p the
# precision, the asymptotic series dawson(x) ~ (1/2x)·Σₖ (2k-1)!!/(2x²)^k reaches precision
# p before its terms start to grow, and is used instead.
_bigfloat_series_ok(x::BigFloat) = x^2 <= precision(BigFloat) + 16

function _bigfloat_S(x::BigFloat)
    x2 = x * x
    t = s = x
    ϵ = eps(BigFloat) / 8
    n = 0
    while true
        n += 1
        t *= x2 / n
        w = t / (2n + 1)
        s += w
        w <= ϵ * s && return s
    end
end

# dawson(x) for x² > p + 16. The terms decrease while 2k+1 < 2x², and the smallest one is
# about exp(-x²) < 2^-(p+16).
function _bigfloat_dawson_asymptotic(x::BigFloat)
    ϵ = eps(BigFloat) / 8
    v = 1 / (2 * x * x)
    k = 1
    s = w = v
    while w > ϵ
        k += 2
        w *= k * v
        s += w
    end
    return (1 + s) / (2x)
end

# Guard bits for exp(±x²), whose relative error is the absolute error of x², plus margin
# for the rounding errors accumulated over the terms of a series
_bigfloat_guard(x::BigFloat) = 32 + 2 * clamp(exponent(x), 0, 64)

function _dawson(x::BigFloat)
    (isnan(x) || iszero(x)) && return x
    isinf(x) && return copysign(BigFloat(0), x)
    a = abs(x)
    p = precision(BigFloat)
    y = setprecision(BigFloat, p + _bigfloat_guard(a)) do
        b = BigFloat(a)
        _bigfloat_series_ok(b) ? exp(-b^2) * _bigfloat_S(b) : _bigfloat_dawson_asymptotic(b)
    end
    return copysign(BigFloat(y; precision = p), x)
end

function _erfi(x::BigFloat)
    (isnan(x) || iszero(x) || isinf(x)) && return x
    a = abs(x)
    p = precision(BigFloat)
    y = setprecision(BigFloat, p + _bigfloat_guard(a)) do
        b = BigFloat(a)
        c = 2 / sqrt(BigFloat(π))
        _bigfloat_series_ok(b) ? c * _bigfloat_S(b) :
                                 c * exp(b^2) * _bigfloat_dawson_asymptotic(b)
    end
    return copysign(BigFloat(y; precision = p), x)
end
