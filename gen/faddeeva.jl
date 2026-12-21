# Generates constants used by the complex methods in src/faddeeva.jl: the weights exp(-t²)/π
# of the trapezoidal and midpoint rules, and the Float32 polynomials for sin and cos. See
# that file for their use.
#
# From the package root, run
#
#     julia --project=gen -e 'using Pkg; Pkg.instantiate()'
#     julia --project=gen gen/faddeeva.jl
#

setprecision(BigFloat, 256)

function print_tuple(name, values)
    print(name, " = (")
    line = "\n    "
    for v in values
        item = repr(v) * ", "
        if length(line) + length(item) > 93
            print(rstrip(line))
            line = "\n    "
        end
        line *= item
    end
    println(rstrip(line, [' ', ',']), ")")
end

# The node t = 0 of the trapezoidal rule on (-∞, ∞) is halved, as the sums are over t ≥ 0.
weight(t) = exp(-big(t)^2) / big(π) / (t == 0 ? 2 : 1)

for (T, n, tmax) in ((Float64, 13, Inf), (Float32, 16, 5.3))
    for (name, t0) in (("w_trap", 0.0), ("w_mid", 0.25))
        ts = t0 .+ (0:n-1) ./ 2
        print_tuple("$name(::Type{$T})", [t > tmax ? zero(T) : T(weight(t)) for t in ts])
    end
end

# Interpolate g(r²) by a polynomial of degree n-1 at the Chebyshev nodes for |r| ≤ π/4
function fit(g, n)
    zmax = (big(π) / 4)^2
    zs = [zmax * (1 + cos((2k - 1) * big(π) / 2n)) / 2 for k in 1:n]
    return [z^j for z in zs, j in 0:n-1] \ g.(zs)
end

# sin(r) = r + r³·p(r²) and cos(r) = 1 - r²/2 + r⁴·q(r²)
print_tuple("sin_poly", Float32.(fit(z -> (sin(sqrt(z)) / sqrt(z) - 1) / z, 3)))
print_tuple("cos_poly", Float32.(fit(z -> (cos(sqrt(z)) - 1 + z / 2) / z^2, 3)))
