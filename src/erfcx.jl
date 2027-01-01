@doc raw"""
    erfcx(x)

Compute the scaled complementary error function of ``x``, defined by

```math
\operatorname{erfcx}(x)
= e^{x^2} \operatorname{erfc}(x)
\quad \text{for} \quad x \in \mathbb{C} \, .
```

This is the accurate version of ``e^{x^2} \operatorname{erfc}(x)`` for large ``x``.

External links: [DLMF 7.2.3](https://dlmf.nist.gov/7.2.3),
[Wikipedia](https://en.wikipedia.org/wiki/Error_function#Complementary_error_function).

See also: [`erfc(x)`](@ref erfc), [`faddeeva(z)`](@ref faddeeva).

# Extended help

## Implementation
- `Float16`: computed in `Float32`.
- `Float32`/`Float64`: polynomial fits to ``(1+2|x|)\operatorname{erfcx}(|x|)`` in the
  variable of Shepherd & Laframboise, Math. Comp. 36 (1981), 249–253,
  with ``\operatorname{erfcx}(x) = 2e^{x^2} - \operatorname{erfcx}(-x)`` for ``x < 0``.
- `BigFloat`: ``e^{x^2} \operatorname{erfc}(x)`` with guard bits, or a continued
  fraction ([DLMF 8.9.2](https://dlmf.nist.gov/8.9.2)) for large ``x``.
- `Complex`: from [`faddeeva`](@ref); `ComplexF16` is computed in `ComplexF32`.
"""
erfcx(x::Number) = _erfcx(float(x))

# Write `a = |x|`, and split the `a` axis into two pieces, `0 <= a <= K` and `a > K`, with
# `K = 4` as in Shepherd & Laframboise, "Chebyshev approximation of (1+2x)exp(x²)erfc x in
# 0 ≤ x < ∞", Math. Comp. 36 (1981), 249–253. Let `q = (a-K)/(a+K) ∈ [-1, 1]`.
# `(1+2a)·erfcx(a) - 1` is a smooth function of `q`. It vanishes at `q = -1`, so it is
# approximated as `(1+q)·P(q)`, where `P` is a polynomial fitted by Chebyshev interpolation:
# - for a ≤ K, as a polynomial in q ∈ [-1, 0] (degree 16 for Float64, 9 for Float32);
# - for a > K, as a polynomial in t = 1-q = 2K/(a+K) ∈ [0, 1) (degree 16 and 8), which
#   avoids the cancellation that a polynomial in q suffers as q → 1.
# gen/erfcx.jl generates the coefficients.
#
# For x < 0, erfcx(x) = 2exp(x²) - erfcx(-x) = 1 + ((1 - erfcx(-x)) + 2expm1(x²)), with
# x² carried as an unevaluated sum so that its rounding error does not get amplified by the
# exponential.
erfcx_poly_lo(::Type{Float64}) =
    (0.2329951186255525, -0.37261623546611666, 0.38799588756859515, -0.3198988333184551,
     0.21885976721019174, -0.1251269328086628, 0.05879656493679807, -0.021629041728155322,
     0.005431438204814293, -0.00039868930304582745, -0.0003561779003207195,
     0.00016450216427967875, 5.028103510341998e-7, -4.8257468204271175e-6,
     1.405399941423392e-5, 6.38137303548841e-6, 8.35519637588042e-7)
erfcx_poly_hi(::Type{Float64}) =
    (0.0641895835477563, 0.06735664074561246, 0.04690151373725776, 0.02758300479277195,
     0.014583516633658209, 0.0070916018397625515, 0.0031963420527593807,
     0.0013344991045696375, 0.0005124323669276837, 0.00017718225076302947,
     5.5414432656661666e-5, 1.0495638905366652e-5, 5.713732162910026e-6,
     -4.023455176829721e-6, 2.2851032547748307e-6, -1.3265940744500632e-6,
     2.426959851353712e-7)
erfcx_poly_lo(::Type{Float32}) =
    (0.23299512f0, -0.372616f0, 0.3880044f0, -0.31978893f0, 0.21958144f0, -0.12240323f0,
     0.06505113f0, -0.01277494f0, 0.012890545f0, 0.002864056f0)
erfcx_poly_hi(::Type{Float32}) =
    (0.06418959f0, 0.0673559f0, 0.04692092f0, 0.027387086f0, 0.015568144f0, 0.0043394268f0,
     0.0076349345f0, -0.0026842419f0, 0.0022833485f0)

function _erfcx(x::T) where {T<:Union{Float32,Float64}}
    a = abs(x)
    b = a + T(4)
    # p = (1+2a)·erfcx(a) - 1 = (1+q)·P
    p = if a <= 4
        s = 2 * (a / b)                                     # 1 + q
        s * _evalpoly_split(s - one(T), erfcx_poly_lo(T))
    else
        t = 8 / b                                           # 1 - q
        P = _evalpoly_split(t, erfcx_poly_hi(T))
        fma(-t, P, 2P)                                      # (2 - t)·P with one rounding
    end
    # erfcx(a) = (1+p)/(1+2a). Dividing by a+1/2 rather than 1+2a avoids overflow; the
    # residual (1+p) - r·(1+2a) then corrects r.
    rd = T(0.5) / (a + T(0.5))
    r = fma(p, rd, rd)
    e = (p - r) + fma(r + r, -a, one(T))
    r = ifelse(isinf(a), zero(T), fma(e, rd, r))
    if x < 0
        x2, δ = two_prod(x, x)              # x² = x2 + δ exactly
        em = expm1(x2)
        u = em + fma(em, δ, δ)              # expm1(x2 + δ) to first order in δ
        r = isinf(em) ? em : 1 + ((1 - r) + 2 * u)
    end
    return r
end

_erfcx(x::Float16) = Float16(_erfcx(Float32(x)))

# erfcx'(x) = 2x·erfcx(x) - 2/√π, given E = erfcx(x). For x ≥ 0 the two terms cancel as x
# grows, so the derivative of erfcx(a) = (1+p)/(1+2a) is used instead:
# erfcx'(a) = (p' - 2E)/(1+2a), where p' and -2E have the same sign for large a.
_erfcx_deriv(x::Number, E) =
    isinf(x) && iszero(E) ? -zero(E) : 2 * muladd(x, E, -oftype(E, invsqrtπ))
_erfcx_deriv(x::T, E::T) where {T<:Union{Float32,Float64}} = _erfcx_deriv(x, E, T)

function _erfcx_deriv(x::T, E::T, ::Type{F}) where {T<:Real,F<:Union{Float32,Float64}}
    x < 0 && return 2 * muladd(x, E, -oftype(E, invsqrtπ))
    b = x + F(4)
    dp = if x <= 4
        s = 2 * (x / b)                                     # ds/dx = 8/b²
        P, dP = _evalpoly_deriv(s - one(F), erfcx_poly_lo(F))
        fma(s, dP, P) * (8 / (b * b))
    else
        t = 8 / b                                           # dt/dx = -t²/8
        P, dP = _evalpoly_deriv(t, erfcx_poly_hi(F))
        fma(2 - t, dP, -P) * (-(t * t) / 8)
    end
    return (dp - 2E) / (1 + 2x)
end

_erfcx_deriv(x::Float16, E::Float16) = Float16(_erfcx_deriv(Float32(x), Float32(E)))

# evalpoly(x, c), with the even and odd powers of x summed separately by Horner's rule in x².
# The two sums are independent, so the CPU can overlap them, which roughly halves the
# latency of a long polynomial. As with `@inline(evalpoly(x, c))`, c stays a set of immediates.
@inline function _evalpoly_split(x, c::NTuple{N}) where {N}
    even = ntuple(i -> c[2i-1], Val((N + 1) ÷ 2))
    odd = ntuple(i -> c[2i], Val(N ÷ 2))
    x2 = x * x
    return muladd(x, @inline(evalpoly(x2, odd)), @inline(evalpoly(x2, even)))
end

# evalpoly(x, c) and its derivative with respect to x, by Horner's rule. foldl over a tuple
# unrolls, so c stays a set of immediates as with `@inline(evalpoly(x, c))`.
@inline _evalpoly_deriv(x, c::Tuple) =
    foldl(reverse(Base.front(c)); init = (c[end], zero(c[end]))) do (p, dp), ci
        (fma(p, x, ci), fma(dp, x, p))
    end
