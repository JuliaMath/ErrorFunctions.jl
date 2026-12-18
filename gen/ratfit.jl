# Rational minimax fitting in BigFloat, shared by the coefficient generators.

using LinearAlgebra: qr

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
