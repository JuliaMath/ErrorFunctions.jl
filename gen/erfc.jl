# Generates the coefficients used by `_erfc_tail` in src/erfc.jl and by the Float32 methods in
# src/exp_utils.jl. See those files for the forms being approximated.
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

# (x√π erfcx(x) - 1)/s as a function of s = 1/x²
G(s) = (x = 1 / sqrt(s); (x * sqrt(big(π)) * erfcx(x) - 1) / s)

for (T, xmin, xmax, n) in ((Float64, 6, big(27.3), 9), (Float32, 4, big(10.06), 4))
    # weighted by s: the error relative to erfc(x)
    c, _, e = ratfit(G, identity, 1 / xmax^2, 1 / big(xmin)^2, n, 0; sk = 1, lawson = 100)
    println("# $T erfc tail: fit error ", Float64(e * big(2)^precision(T)), " * 2^-$(precision(T))")
    println("erfc_tail_poly(::Type{$T}) = ", show_tuple(T, c))
    h = T(1 / sqrt(big(π)))
    println("erfc_invsqrtpi(::Type{$T}) = ", (h, T(1 / sqrt(big(π)) - h)))
end

# (expm1(r) - r - r²/2)/r³
Q3(r) = abs(r) < big"1e-40" ? big(1) / 6 + r / 24 : (expm1(r) - r - r^2 / 2) / r^3

# weighted by r³/expm1(r): the error relative to expm1(r)
c, _, e = ratfit(Q3, r -> r^3 / expm1(r + big"1e-70"), -0.36, 0.36, 4, 0; sk = 1, lawson = 300)
println("# Float32 expm1: relative fit error ", Float64(e))
println("exp_ln2(::Type{Float32}) = ", (Float32(log(big(2))), Float32(log(big(2)) - Float32(log(big(2))))))
println("exp_expm1_poly(::Type{Float32}) = ", show_tuple(Float32, c))
