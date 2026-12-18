# Generates the coefficients used by the Float32 method of `_erfc` for 1/2 ≤ |x| < 10.06 in
# src/erfc.jl. See that file for the forms being approximated.
#
# From the package root, run
#
#     julia --project=gen -e 'using Pkg; Pkg.instantiate()'
#     julia --project=gen gen/erfc.jl
#

using ErrorFunctions: erfcx

include("ratfit.jl")

setprecision(BigFloat, 256)

show_tuple(T, c) = "(" * join(repr.(T.(c)), ", ") * ")"

# Polynomial approximation of f on [lo, hi] with absolute error minimized after rounding
# the coefficients to T: c0 is kept exact (it is stored as a sum of two T's), and c1 … cn
# are rounded one at a time, refitting the higher coefficients after each rounding.
function fit_rounded(::Type{T}, f, lo, hi, n) where {T}
    c = ratfit(f, x -> 1, lo, hi, n, 0; sk = 1, lawson = 300)[1]
    fixed = BigFloat[c[1]]
    for j in 1:n
        rem(x) = (f(x) - evalpoly(x, Tuple(fixed))) / x^j
        cj = ratfit(rem, x -> abs(x)^j, lo, hi, n - j, 0; sk = 1, lawson = 300)[1]
        push!(fixed, big(T(cj[1])))
    end
    grid = range(big(lo), big(hi), 20001)
    err = maximum(x -> abs(f(x) - evalpoly(x, Tuple(fixed))), grid)
    return fixed, err
end

# (1 + 2a)·erfcx(a) - 1 as a function of q = (a - K)/(a + K)
function p_of_q(K)
    return q -> (a = K * (1 + q) / (1 - q); (1 + 2a) * erfcx(a) - 1)
end

# (expm1(r) - r - r²/2)/r³
Q3(r) = abs(r) < big"1e-40" ? big(1) / 6 + r / 24 : (expm1(r) - r - r^2 / 2) / r^3

for (T, K, amax, n, m) in ((Float32, big(5) / 2, big(10.06), 9, 4),)
    qlo, qhi = (big(1) / 2 - K) / (big(1) / 2 + K), (amax - K) / (amax + K)
    c, ep = fit_rounded(T, p_of_q(K), qlo, qhi, n)
    c0 = T(c[1])
    # weighted by r³/expm1(r): the error relative to expm1(r)
    ce, _, ee = ratfit(Q3, r -> r^3 / expm1(r + big"1e-70"), -0.36, 0.36, m, 0; sk = 1,
                       lawson = 300)
    println("# $T fit errors: p ", Float64(ep), ", expm1 (relative) ", Float64(ee))
    println("erfc_ln2(::Type{$T}) = ", (T(log(big(2))), T(log(big(2)) - T(log(big(2))))))
    println("erfc_expm1_poly(::Type{$T}) = ", show_tuple(T, ce))
    println("erfc_p0(::Type{$T}) = ", (c0, T(c[1] - c0)))
    println("erfc_p_poly(::Type{$T}) = ", show_tuple(T, c[2:end]))
end
