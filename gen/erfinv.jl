# Generates the rational-function coefficients used by `_erfinv` and `_erfcinv` in
# src/erfinv.jl. See that file for the forms being approximated.
#
# From the package root, run
#
#     julia --project=gen -e 'using Pkg; Pkg.instantiate()'
#     julia --project=gen gen/erfinv.jl
#

using ErrorFunctions: erfinv, erfcinv

include("ratfit.jl")

setprecision(BigFloat, 256)

hilo(::Type{T}, x) where {T} = (hi = T(x); (hi, T(x - hi)))
show_tuple(T, c) = "(" * join(repr.(T.(c)), ", ") * ")"

const SQRTPI_2 = sqrt(big(π)) / 2

# erfinv(a)/a as a function of s = a²
g(s) = (a = sqrt(s); erfinv(a) / a)

# |a| ≤ 1/8: g(s) = √π/2 + s·P(s)
function fit_central(n)
    R(s) = s < big"1e-60" ? SQRTPI_2 * big(π) / 12 : (g(s) - SQRTPI_2) / s
    P, _, e = ratfit(R, s -> (s + big"1e-30") / g(s + big"1e-60"), 0, big(1) / 64, n, 0)
    return P, e
end

# 1/16 ≤ z < 7/8, with each binade split into N pieces: the polynomials c3, c4, … in s = y0²
# of `erfcinv_taylor`, which have lens[k-2] coefficients, by least squares over all pieces. The
# error is in ulps.
function fit_table(::Type{T}, N, lens) where {T}
    rows, b = Vector{BigFloat}[], BigFloat[]
    for i in 0:(15N ÷ 4 - 1)
        e, j = divrem(i, N)
        z0 = exp2(big(e - 4)) * (1 + big(2j + 1) / 2N)
        y0 = erfcinv(z0)
        D = -SQRTPI_2 * exp(y0^2)
        for t in 1:12
            h = exp2(big(e - 5)) / N * cospi(big(2t - 1) / 24)
            u, y = D * h, erfcinv(z0 + h)
            w = 1 / eps(T(y))
            push!(rows, [w * u^k * (iseven(k) ? y0 : 1) * y0^2m
                         for k in 3:2+length(lens) for m in 0:lens[k-2]-1])
            push!(b, w * (y - y0 - u - y0 * u^2))
        end
    end
    A = permutedims(reduce(hcat, rows))
    c = T.(qr(A) \ b)
    return c, maximum(abs, A * c - b)
end

# log(1 + f) for √½ ≤ 1 + f ≤ √2, with the first two coefficients fixed at 0 and 1. Only the
# absolute error matters. The zero is -0.0 because adding that is free.
function fit_log(n)
    P, _, e = ratfit(f -> (log(1 + f) - f) / f^2, abs2, sqrt(big(0.5)) - 1, sqrt(big(2)) - 1,
                     n - 2, 0; sk = 1)
    return [big(-0.0); 1; P], e
end

# 0 < z < 1/16, with L = -log(z): erfcinv(z)² = L - 1 - h(L), with h of degrees n and n. The
# error is in ulps of erfcinv(z).
function fit_tail(::Type{T}, n) where {T}
    y(L) = erfcinv(exp(-L))
    return ratfit(L -> L - 1 - y(L)^2, L -> 1 / (2 * y(L) * eps(T(y(L)))),
                  log(big(16)), -log(big(nextfloat(zero(T)))), n, n)
end

# For each type: the degree of the central fit, the pieces per binade and the lengths of the
# polynomials for the table, and the degrees of the fits of log and of the tail.
for (T, dc, N, lens, dlog, dtail) in ((Float64, 5, 64, (2, 2, 3, 3), 19, 15),
                                      (Float32, 2, 32, (2,), 8, 5))
    Pc, ec = fit_central(dc)
    println("# $T central fit: weighted error ", Float64(ec))
    println("erfinv_central(::$T), √π/2: ", hilo(T, SQRTPI_2))
    println("erfinv_central(::$T), P: ", show_tuple(T, Pc))
    C, eC = fit_table(T, N, lens)
    println("# $T table fit: error ", Float64(eC), " ulp")
    println("erfcinv_taylor(::$T), c3, …: ", show_tuple(T, C))
    Pl, el = fit_log(dlog)
    println("# $T log fit: error ", Float64(el))
    println("erfcinv_tail_log1p(::$T): ", show_tuple(T, Pl))
    Pt, Qt, et = fit_tail(T, dtail)
    println("# $T tail fit: error ", Float64(et), " ulp")
    println("erfcinv_tail_h(::$T): ", show_tuple(T, Pt), " / ", show_tuple(T, Qt))
end
