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

# Implementation
- `Float16`: computed in `Float32`.
- `Float32`/`Float64`: polynomial fits to ``(1+2|x|)\operatorname{erfcx}(|x|)`` in the
  variable of Shepherd & Laframboise, Math. Comp. 36 (1981), 249–253,
  with ``\operatorname{erfcx}(x) = 2e^{x^2} - \operatorname{erfcx}(-x)`` for ``x < 0``.
- `BigFloat`: ``e^{x^2} \operatorname{erfc}(x)`` with guard bits, or the asymptotic series
  [DLMF 7.12.1](https://dlmf.nist.gov/7.12.1) for large ``x``.
- `Complex`: from [`faddeeva`](@ref); `ComplexF16` and `ComplexF32` are computed in
  `ComplexF64`.
"""
erfcx(x::Number) = _erfcx(float(x))

# Write `a = |x|`, and split the `a` axis into two pieces, `0 <= a <= K` and `a > K`, with
# `K = 4` as in Shepherd & Laframboise, "Chebyshev approximation of (1+2x)exp(x²)erfc x in
# 0 ≤ x < ∞", Math. Comp. 36 (1981), 249–253. Let `q = (a-K)/(a+K) ∈ [-1, 1]`.
# `(1+2a)·erfcx(a) - 1` is a smooth function of `q`. It vanishes at `q = -1`, so it is
# approximated as `(1+q)·P(q)`, where `P` is a polynomial fitted by Chebyshev interpolation:
# - for a ≤ K, as a polynomial in q ∈ [-1, 0] (degree 18 for Float64, 10 for Float32);
# - for a > K, as a polynomial in t = 1-q = 2K/(a+K) ∈ (0, 1] (degree 17 and 9), which
#   avoids the cancellation that a polynomial in q suffers as q → 1.
# gen/erfcx.jl generates the coefficients.
#
# For x < 0, erfcx(x) = 2exp(x²) - erfcx(-x) = 1 + ((1 - erfcx(-x)) + 2expm1(x²)), with
# x² carried as an unevaluated sum so that its rounding error does not get amplified by the
# exponential.
erfcx_poly_lo(::Type{Float64}) =
    (0.2329951186255525, -0.37261623546611494, 0.38799588756874076, -0.3198988333137835,
     0.2188597672839452, -0.12512693218928395, 0.05879656732052493, -0.021629045370725797,
     0.005431342528262366, -0.00039926226315619145, -0.0003582303309479649,
     0.00015946483849941777, -8.354599711832533e-6, -1.6133452615258434e-5,
     3.6324363745202897e-6, -3.8518233794940066e-7, -2.10317272373958e-6,
     -7.666054035753991e-7, -9.085596365874973e-8)
erfcx_poly_hi(::Type{Float64}) =
    (0.0641895835477563, 0.06735664074561228, 0.04690151373727461, 0.027583004792131924,
     0.014583516646458685, 0.007091601684450108, 0.0031963432952589275, 0.001334492195726002,
     0.0005124600023022253, 0.00017710097024967172, 5.559239420169759e-5,
     1.0204429104398777e-5, 6.068248442349178e-6, -4.339792780021579e-6,
     2.485952526642677e-6, -1.4124744527659699e-6, 2.6485866341044387e-7,
     -2.6073739147144374e-9)
erfcx_poly_lo(::Type{Float32}) =
    (0.23299512f0, -0.37261623f0, 0.3879964f0, -0.31989133f0, 0.21891595f0, -0.12488772f0,
     0.059404545f0, -0.020717392f0, 0.0061394596f0, -0.0003129252f0, -0.0006353962f0)
erfcx_poly_hi(::Type{Float32}) =
    (0.06418958f0, 0.06735668f0, 0.046900213f0, 0.027599718f0, 0.014474609f0, 0.0074985293f0,
     0.0022740331f0, 0.0026177485f0, -0.00054437976f0, 0.00062838406f0)

function _erfcx(x::T) where {T<:Union{Float32,Float64}}
    a = abs(x)
    b = a + T(4)
    s = ifelse(isinf(a), T(2), 2 * (a / b))                             # 1 + q
    # `@inline` keeps the coefficients as immediates. Otherwise the Float64 tuples can become
    # a global passed by pointer through an address-space cast, which the Khronos
    # SPIR-V/LLVM translator used for OpenCL devices rejects.
    P = a <= 4 ? @inline(evalpoly(s - one(T), erfcx_poly_lo(T))) :     # q
                 @inline(evalpoly(8 / b, erfcx_poly_hi(T)))             # 1 - q
    p = s * P                                                            # (1+2a)·erfcx(a) - 1
    # erfcx(a) = (1+p)/(1+2a). Dividing by a+1/2 rather than 1+2a avoids overflow; the
    # residual (1+p) - r·(1+2a) then corrects r.
    rd = T(0.5) / (a + T(0.5))
    r = fma(p, rd, rd)
    e = (p - r) + fma(r + r, -a, one(T))
    r = ifelse(isinf(a), zero(T), fma(e, rd, r))
    if x < 0
        x2 = x * x
        δ = fma(x, x, -x2)                  # x² = x2 + δ exactly
        em = expm1(x2)
        u = em + fma(em, δ, δ)              # expm1(x2 + δ) to first order in δ
        r = isinf(em) ? em : 1 + ((1 - r) + 2 * u)
    end
    return r
end

_erfcx(x::Float16) = Float16(_erfcx(Float32(x)))
