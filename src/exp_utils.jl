# Error-free transformations, polynomials and exp(±x²) kernels shared by the real and complex
# methods.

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

# p + e = a·b exactly
@inline function two_prod(a, b)
    p = a * b
    return p, fma(a, b, -p)
end

# Polynomials in t of degree 2 to 4, given t2 = t²
@inline _estrin(t, t2, a, b, c) = muladd(t2, c, muladd(t, b, a))
@inline _estrin(t, t2, a, b, c, d) = muladd(t2, muladd(t, d, c), muladd(t, b, a))
@inline _estrin(t, t2, a, b, c, d, e) = muladd(t2, _estrin(t, t2, c, d, e), muladd(t, b, a))

pow2(::Type{Float32}, n::Integer) = reinterpret(Float32, (n % Int32 + Int32(127)) << 23)
pow2(::Type{Float64}, n::Integer) = reinterpret(Float64, (n % Int64 + Int64(1023)) << 52)

# 2^k·y for integral k, in two steps because 2^k alone can overflow or underflow
@inline function _mul_pow2(y::T, k::T) where {T}
    n = unsafe_trunc(Int, k)
    return y * pow2(T, n >> 1) * pow2(T, n - (n >> 1))
end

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
    r2, r2l = two_prod(r, r)
    eh, el = fast_two_sum(r, r2 / 2)
    el += fma(r2 * r, @inline(evalpoly(r, exp_expm1_poly(T))), r2l / 2)
    el += fma(eh + el, rlo, rlo)                 # exp(r + rlo) = exp(r)·(1 + rlo)
    return k, eh, el
end
# Q on |r| ≤ 0.36 (Float32, gen/erfc.jl) and |r| ≤ 0.35 (Float64, gen/dawson.jl)
exp_ln2(::Type{Float32}) = (0.6931472f0, -1.9046542f-9)
exp_expm1_poly(::Type{Float32}) =
    (0.16666666f0, 0.04166645f0, 0.008333433f0, 0.0013936749f0, 0.00019822788f0)
exp_ln2(::Type{Float64}) = (0.6931471805599453, 2.3190468138462996e-17)
exp_expm1_poly(::Type{Float64}) =
    (0.16666666666666677, 0.04166666666666657, 0.00833333333332126, 0.0013888888888947024,
     0.00019841269887560064, 2.4801587191989627e-5, 2.7557242365786675e-6,
     2.755738975482919e-7, 2.510979719704939e-8, 2.087894820065201e-9)

# exp(h + l)·v, to first order in l. When exp(h) may overflow, it is applied as two factors,
# so that a finite product stays finite.
@inline function _exp_mul(h::T, l::T, v) where {T<:Union{Float32,Float64}}
    if h < (T === Float32 ? 88 : 709)
        e = exp(h)
        return fma(e, l, e) * v
    else
        e = exp(h / 2)
        e = isfinite(e) ? fma(e, l / 2, e) : e
        return (e * v) * e
    end
end

# exp(-x²) for real x, with the rounding error of x² kept out of `exp`.
@inline function _expmsq(x::T) where {T<:Union{Float32,Float64}}
    h, l = two_prod(x, x)
    h > 746 && return zero(T)              # exp(-h) underflows, and l may be NaN
    return _exp_mul(-h, -l, one(T))
end
