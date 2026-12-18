# Generates the coefficients used by the Float32 and Float64 methods of `_dawson` and
# `_erfi` in src/dawson.jl. See that file for the forms being approximated.
#
# From the package root, run
#
#     julia --project=gen -e 'using Pkg; Pkg.instantiate()'
#     julia --project=gen gen/dawson.jl
#

using ErrorFunctions: dawson, erfi

include("ratfit.jl")

setprecision(BigFloat, 256)

hilo(::Type{T}, x) where {T} = (hi = T(x); (hi, T(x - hi)))
show_tuple(T, c) = "(" * join(repr.(T.(c)), ", ") * ")"

const CACHE = Dict{BigFloat,BigFloat}()
F(x::BigFloat) = get!(() -> dawson(x), CACHE, x)
F(x) = F(big(x))
# 2x·dawson(x) as a function of s = x²
Y(s) = (x = sqrt(big(s)); 2x * F(x))

# |x| < xA: dawson(x) = x·(1 - (2/3)·s + s²·P(s)), and
# erfi(x) = x·(K + (K/3)·s + s²·Pe(s)), K = 2/√π, s = x²
function fit_small(n, ne, xA)
    smax = big(xA)^2
    tiny = big"1e-40"
    g(s) = (x = sqrt(s); F(x) / x)
    P(s) = (s = max(s, tiny); (g(s) - 1 + 2s / 3) / s^2)
    P, _, e = ratfit(P, s -> (s + tiny)^2 / g(s + tiny), 0, smax, n, 0; sk = 1, lawson = 300)
    K = 2 / sqrt(big(π))
    ge(s) = (x = sqrt(s); erfi(x) / x)
    Pe(s) = (s = max(s, tiny); (ge(s) - K - K * s / 3) / s^2)
    Pe, _, ee = ratfit(Pe, s -> (s + tiny)^2 / ge(s + tiny), 0, smax, ne, 0; sk = 1,
                       lawson = 300)
    return P, e, Pe, ee
end

# xlo ≤ |x| < xhi: dawson(x) = c0 + R(u), u = x - xc, with c0 = dawson(xc) rounded to T
function fit_peak(T, xlo, xhi, xc, n, d)
    xc = big(T(xc))
    c0 = big(T(F(xc)))
    N, D, e = ratfit(u -> F(xc + u) - c0, u -> 1 / F(xc + u), big(xlo) - xc, big(xhi) - xc,
                     n, d)
    return xc, c0, N, D, e
end

# xlo ≤ |x| < xhi: 2x·dawson(x) = c + g(v), v = x² - s0
function fit_mid(xlo, xhi, s0, c, n, d)
    s0 = big(s0)
    N, D, e = ratfit(v -> Y(s0 + v) - c, v -> 1 / Y(s0 + v), big(xlo)^2 - s0, big(xhi)^2 - s0,
                     n, d)
    return N, D, e
end

# |x| ≥ xT: 2x·dawson(x) = 1 + t·P(t), t = 1/x², with P a polynomial
function fit_tail(xT, n)
    P(t) = iszero(t) ? big(1) / 2 : (Y(1 / t) - 1) / t
    P, _, e = ratfit(P, t -> t / (1 + t * P(t)), 0, 1 / big(xT)^2, n, 0; sk = 1, lawson = 300)
    return P, e
end

# (expm1(r) - r - r²/2)/r³ on |r| ≤ 0.35, for exp(a²) in erfi; the Float32 method
# reuses `erfc_expm1_poly(Float32)` from gen/erfc.jl
function fit_expm1(n)
    Q3(r) = abs(r) < big"1e-40" ? big(1) / 6 + r / 24 : (expm1(r) - r - r^2 / 2) / r^3
    c, _, e = ratfit(Q3, r -> r^3 / expm1(r + big"1e-70"), -0.35, 0.35, n, 0; sk = 1,
                     lawson = 300)
    return c, e
end

# Breakpoints shared by both types; per-type degrees
const XA, XB, XC, XD, XE = 0.75, 1.25, 2.0, 3.5, 6.0
const XPEAK = 0.9241388730              # location of the maximum of dawson
const MID = ((XB, XC, 2.25, 1.28125), (XC, XD, 4.0, 1.125), (XD, XE, 12.25, 1.03125))

for (T, degs) in ((Float64, (small = (9, 9), peak = 7, mid = (7, 9, 10), tail = 13)),
                  (Float32, (small = (4, 4), peak = 4, mid = (4, 5, 4), tail = 4)))
    println("# $T")
    P, e, Pe, ee = fit_small(degs.small..., XA)
    println("# fit errors (relative): small ", Float64(e), ", ", Float64(ee))
    println("dawson_2_3(::Type{$T}) = ", hilo(T, big(2) / 3))
    println("dawson_small(::Type{$T}) = ", show_tuple(T, P))
    println("erfi_2_sqrtpi(::Type{$T}) = ", hilo(T, 2 / sqrt(big(π))))
    println("erfi_2_3sqrtpi(::Type{$T}) = ", hilo(T, 2 / (3 * sqrt(big(π)))))
    println("erfi_small(::Type{$T}) = ", show_tuple(T, Pe))
    xc, c0, N, D, e = fit_peak(T, XA, XB, XPEAK, degs.peak, degs.peak)
    println("# peak ", Float64(e))
    println("dawson_peak(::Type{$T}) = ", (T(xc), T(c0)))
    println("dawson_peak_num(::Type{$T}) = ", show_tuple(T, N))
    println("dawson_peak_den(::Type{$T}) = ", show_tuple(T, D))
    for (i, (xlo, xhi, s0, c)) in enumerate(MID)
        N, D, e = fit_mid(xlo, xhi, s0, c, degs.mid[i], degs.mid[i])
        println("# mid$i ", Float64(e))
        println("dawson_mid$(i)_num(::Type{$T}) = ", show_tuple(T, N))
        println("dawson_mid$(i)_den(::Type{$T}) = ", show_tuple(T, D))
    end
    P, e = fit_tail(XE, degs.tail)
    println("# tail ", Float64(e))
    println("dawson_tail(::Type{$T}) = ", show_tuple(T, P))
    if T == Float64
        c, e = fit_expm1(9)
        println("# expm1 (relative) ", Float64(e))
        println("erfi_ln2(::Type{$T}) = ", hilo(T, log(big(2))))
        println("erfi_expm1_poly(::Type{$T}) = ", show_tuple(T, c))
    end
end
