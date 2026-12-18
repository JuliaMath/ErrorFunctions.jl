# Generates the Algorithm 916 constants used by the complex methods in src/faddeeva.jl:
# a, a², 2a/π, π/a, exp(-π²/a²) and the table exp(-a²n²). See that file for their use.
#
# From the package root, run
#
#     julia --project=gen -e 'using Pkg; Pkg.instantiate()'
#     julia --project=gen gen/faddeeva.jl
#

setprecision(BigFloat, 256)

# a = π/√(-log(ϵ/2) + 7), rounded to 46 significant bits so that a·n is exact for n < 128
a0 = big(π) / sqrt(-log(big(eps(Float64)) / 2) + 7)
a = round(Float64(a0) * 2.0^45) / 2.0^45
ab = big(a)

println("const W_A = ", repr(a))
println("const W_A2 = ", repr(Float64(ab^2)))
println("const W_C = ", repr(Float64(2ab / big(π))))
println("const W_PIA = ", repr(Float64(big(π) / ab)))
println("const W_EXPMPIA2 = ", repr(Float64(exp(-(big(π) / ab)^2))))

# exp(-a²n²) for n = 1, 2, … until it drops below 1e-300, followed by zero
table = Float64[]
for n in 1:200
    v = Float64(exp(-ab^2 * n^2))
    v < 1e-300 && break
    push!(table, v)
end
print("const W_EXPA2N2 = (")
line = "\n    "
for v in table
    item = repr(v) * ", "
    if length(line) + length(item) > 93
        print(rstrip(line))
        global line = "\n    "
    end
    global line *= item
end
println(line, "0.0)")
