# Generates the weights exp(-t²)/π of the trapezoidal and midpoint rules used by the complex
# methods in src/faddeeva.jl. See that file for their use.
#
# From the package root, run
#
#     julia --project=gen -e 'using Pkg; Pkg.instantiate()'
#     julia --project=gen gen/faddeeva.jl
#

setprecision(BigFloat, 256)

function print_tuple(name, values)
    print("const ", name, " = (")
    line = "\n    "
    for v in values
        item = repr(Float64(v)) * ", "
        if length(line) + length(item) > 93
            print(rstrip(line))
            line = "\n    "
        end
        line *= item
    end
    println(rstrip(line, [' ', ',']), ")")
end

weight(t) = exp(-big(t)^2) / big(π)

nodes = 0:12
# The node t = 0 of the trapezoidal rule on (-∞, ∞) is halved, as the sums are over t ≥ 0.
print_tuple("W_TRAP", [weight(k / 2) / (k == 0 ? 2 : 1) for k in nodes])
print_tuple("W_MID", [weight(k / 2 + 1 / 4) for k in nodes])
