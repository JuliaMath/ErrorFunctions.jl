# Generates the rational-function coefficients used by `_erfinv` and `_erfcinv` in
# src/erfinv.jl. See that file for the forms being approximated.
#
# From the package root, run
#
#     julia --project=gen -e 'using Pkg; Pkg.instantiate()'
#     julia --project=gen gen/erfinv.jl
#

using ErrorFunctions: erfinv, erfcinv
using LinearAlgebra: qr

setprecision(BigFloat, 256)

# Weighted rational approximation P/Q of f on [lo, hi], with degrees n and d. The
# linearized least-squares problem is solved by Sanathanan–Koerner iteration and then
# reweighted (Lawson) toward the minimax approximation, minimizing max |w·(f - P/Q)| on a
# grid of Chebyshev points. The basis is Chebyshev polynomials on [lo, hi]. Returns the
# monomial coefficients of P and Q, normalized so that Q(0) = 1, and the largest weighted
# error on the grid.
function ratfit(f, w, lo, hi, n, d; sk = 30, lawson = 400)
    lo, hi = big(lo), big(hi)
    M = 40 * (n + d + 2)
    us = [cospi(big(2i - 1) / (2M)) for i in 1:M]
    xs = @. (hi - lo) / 2 * us + (hi + lo) / 2
    fs = f.(xs)
    ws = w.(xs)
    T = [chebT(u, max(n, d)) for u in us]
    λ = fill(big(1) / M, M)
    Qprev = ones(BigFloat, M)
    best, besterr = nothing, big(Inf)
    for it in 1:(sk + lawson)
        A = zeros(BigFloat, M, n + d + 1)
        b = zeros(BigFloat, M)
        for i in 1:M
            s = sqrt(λ[i]) * ws[i] / Qprev[i]
            A[i, 1:n+1] .= s .* T[i][1:n+1]
            A[i, n+2:end] .= -s * fs[i] .* T[i][2:d+1]
            b[i] = s * fs[i]
        end
        c = qr(A) \ b
        p, q = c[1:n+1], [big(1); c[n+2:end]]
        P = [sum(p .* T[i][1:n+1]) for i in 1:M]
        Q = [sum(q .* T[i][1:d+1]) for i in 1:M]
        err = @. ws * (fs - P / Q)
        if it <= sk
            Qprev = Q
        else
            e = maximum(abs, err)
            e < besterr && ((best, besterr) = ((p, q), e))
            λ .*= abs.(err)
            λ ./= sum(λ)
        end
    end
    p, q = best
    # x = α u + β maps [-1, 1] to [lo, hi]
    α, β = (hi - lo) / 2, (hi + lo) / 2
    P, Q = cheb2mono(p, 1 / α, -β / α), cheb2mono(q, 1 / α, -β / α)
    return P ./ Q[1], Q ./ Q[1], besterr
end

function chebT(u, n)
    T = [one(u), u]
    for k in 3:n+1
        push!(T, 2u * T[k-1] - T[k-2])
    end
    return T[1:n+1]
end

# Monomial coefficients in v of Σ c[k+1] T_k(a v + b)
function cheb2mono(c, a, b)
    n = length(c)
    T = [zeros(BigFloat, n) for _ in 1:n]
    T[1][1] = 1
    n > 1 && (T[2][2] = 1)
    for k in 3:n
        T[k][2:end] .= 2 .* T[k-1][1:end-1]
        T[k] .-= T[k-2]
    end
    mu = sum(c[k] .* T[k] for k in 1:n)
    m = zeros(BigFloat, n)
    for i in 0:n-1, j in 0:i
        m[j+1] += mu[i+1] * binomial(big(i), big(j)) * a^j * b^(i - j)
    end
    return m
end

# Monomial coefficients in w of p(σ - w), given those of p
function reflect(c, σ)
    m = zeros(BigFloat, length(c))
    for i in eachindex(c), j in 1:i
        m[j] += c[i] * binomial(big(i - 1), big(j - 1)) * big(σ)^(i - j) * (-1)^(j - 1)
    end
    return m
end

hilo(::Type{T}, x) where {T} = (hi = T(x); (hi, T(x - hi)))
show_tuple(T, c) = "(" * join(repr.(T.(c)), ", ") * ")"

const SQRTPI_2 = sqrt(big(π)) / 2

# erfinv(a)/a as a function of s = a²
g(s) = (a = sqrt(s); erfinv(a) / a)

# |a| ≤ 3/4: g(s) = √π/2 + s·R(s), R rational in w = 1 - s
function fit_central(T, n, d)
    R(s) = s < big"1e-60" ? SQRTPI_2 * big(π) / 12 : (g(s) - SQRTPI_2) / s
    P, Q, e = ratfit(R, s -> (s + big"1e-30") / g(s + big"1e-60"), 0, 0.5625, n, d)
    return reflect(P, 1), reflect(Q, 1), e
end

# 3/4 ≤ a ≤ 15/16: g(s) = g(3/4) + τ·R(τ), τ = s - 3/4, R rational in w = 1/4 - τ = 1 - s
function fit_mid(T, n, d)
    g0 = g(big(0.75))
    R(τ) = abs(τ) < big"1e-60" ? (g(big(0.75) + big"1e-40") - g0) / big"1e-40" :
                                 (g(big(0.75) + τ) - g0) / τ
    w(τ) = (abs(τ) + big"1e-30") / g(big(0.75) + τ)
    P, Q, e = ratfit(R, w, -0.1875, 0.12890625, n, d)
    return reflect(P, 0.25), reflect(Q, 0.25), g0, e
end

# z < 1/16, with L = -log(z) and t = 1/√L: f(t) = erfcinv(z)/√L
tofz(z) = 1 / sqrt(-log(big(z)))
f(t) = erfcinv(exp(-1 / t^2)) * t

# zlo ≤ z < 1/16: f(t) = f(t0) + (t - t0)·R(t), t0 near the middle of the interval
function fit_tail_upper(T, n, d, zlo)
    t0 = big(T((tofz(zlo) + tofz(1 / 16)) / 2))
    c = f(t0)
    R(t) = abs(t - t0) < big"1e-50" ? (f(t0 + big"1e-30") - c) / big"1e-30" :
                                      (f(t) - c) / (t - t0)
    P, Q, e = ratfit(R, t -> abs(t - t0) / f(t) + big"1e-40", tofz(zlo), tofz(1 / 16), n, d)
    return P, Q, t0, c, e
end

# zmin ≤ z < zhi: f(t) = 1 + R(t)
fit_tail_lower(T, n, d, zmin, zhi) =
    ratfit(t -> f(t) - 1, t -> 1 / f(t), tofz(zmin), tofz(zhi), n, d)

# log(2) = hi + lo, with hi short enough that k·hi is exact for every exponent k of T
function ln2_split(T)
    kbits = ndigits(-exponent(nextfloat(zero(T))); base = 2)
    scale = big(2)^(precision(T) - kbits)
    hi = T(round(log(big(2)) * scale) / scale)
    return hi, T(log(big(2)) - hi)
end

# Degrees of the central, mid, upper-tail and lower-tail fits; the Float32 upper tail
# covers all z < 1/16.
for (T, degs, zsplit) in ((Float64, (6, 7, 7, 7), 1e-20),
                          (Float32, (3, 4, 4, 0), nextfloat(0.0f0)))
    Pc, Qc, ec = fit_central(T, degs[1], degs[1])
    Pm, Qm, g0, em = fit_mid(T, degs[2], degs[2])
    Pu, Qu, t0, c, eu = fit_tail_upper(T, degs[3], degs[3], zsplit)
    println("# $T weighted fit errors: ", join(Float64.((ec, em, eu)), ", "))
    println("erfinv_sqrtpi_2(::Type{$T}) = ", hilo(T, SQRTPI_2))
    println("erfinv_central_num(::Type{$T}) = ", show_tuple(T, Pc))
    println("erfinv_central_den(::Type{$T}) = ", show_tuple(T, Qc))
    println("erfinv_mid_g0(::Type{$T}) = ", hilo(T, g0))
    println("erfinv_mid_num(::Type{$T}) = ", show_tuple(T, Pm))
    println("erfinv_mid_den(::Type{$T}) = ", show_tuple(T, Qm))
    println("erfcinv_ln2(::Type{$T}) = ", ln2_split(T))
    println("erfcinv_tail_t0(::Type{$T}) = ", repr(T(t0)))
    println("erfcinv_tail_c(::Type{$T}) = ", hilo(T, c))
    println("erfcinv_tail_upper_num(::Type{$T}) = ", show_tuple(T, Pu))
    println("erfcinv_tail_upper_den(::Type{$T}) = ", show_tuple(T, Qu))
    if degs[4] > 0
        Pl, Ql, el = fit_tail_lower(T, degs[4], degs[4], nextfloat(zero(T)), zsplit)
        println("# $T lower-tail weighted fit error: ", Float64(el))
        println("erfcinv_tail_lower_num(::Type{$T}) = ", show_tuple(T, Pl))
        println("erfcinv_tail_lower_den(::Type{$T}) = ", show_tuple(T, Ql))
    end
end
