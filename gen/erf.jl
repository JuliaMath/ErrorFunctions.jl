# Generates the coefficients used by the Float32 and Float64 methods of `_erf`, and of `_erfc`
# for x < 6 (Float64) or x < 4 (Float32). See src/erf.jl for the forms being approximated.
#
# From the package root, run
#
#     julia --project=gen -e 'using Pkg; Pkg.instantiate()'
#     julia -t 4 --project=gen gen/erf.jl
#

using ErrorFunctions: erf, erfc

include("ratfit.jl")

setprecision(BigFloat, 256)

# Fit erf(r + d) - erf(r) ≈ S d (1 - t + Σ c t^k u^m), with t = r d, u = d² and
# S = 2/√π exp(-r²), over the grid points r = i/64 in [1/2, xmax] and |d| ≤ 1/128. The powers
# of t that multiply u^m are 0:lens[m+1]-1. The leading 1 - t is kept exact. Lawson reweighting
# minimizes the largest error, which is absolute for erf and relative for erfc. It is given in
# units of 2^-precision(T), which is 1 ulp of erf and at most 1 ulp of erfc.
function fit(::Type{T}, f, lens, xmax; lawson = 200) where {T}
    terms = [(k, m - 1) for m in eachindex(lens) for k in 0:lens[m]-1 if k + 2(m - 1) >= 2]
    rs = big.(32:2:64xmax) ./ 64
    ds = [cospi(big(2j - 1) / 28) / 128 for j in 1:14]
    pts = [(r, d) for r in rs for d in ds]
    unit = [(f === erf ? 1 : erfc(r + d)) / big(2)^precision(T) for (r, d) in pts]
    scale = [2 / sqrt(big(π)) * exp(-r^2) * d for (r, d) in pts] ./ unit
    A = [s * (r * d)^k * d^2m for ((r, d), s) in zip(pts, scale), (k, m) in terms]
    b = [erf(r + d) - erf(r) for (r, d) in pts] ./ unit .- [s * (1 - r * d) for ((r, d), s) in zip(pts, scale)]
    λ = ones(BigFloat, length(b))
    best, besterr = nothing, Inf
    for _ in 1:lawson
        w = sqrt.(λ)
        c = T.(qr(w .* A) \ (w .* b))
        err = abs.(A * c - b)
        e = Float64(maximum(err))
        e < besterr && ((best, besterr) = (c, e))
        λ .*= err
        λ ./= maximum(λ)
    end
    return terms, best, besterr
end

for (T, n) in ((Float64, 8), (Float32, 4))
    # |x| < 1/2: erf(x) = x + x P(x²)
    P, _, e = ratfit(y -> erf(sqrt(y)) / sqrt(y) - 1, y -> 1, 0, 0.25, n, 0; sk = 1)
    println("# $T, |x| < 1/2: fit error ", Float64(e * big(2)^precision(T)), " * 2^-$(precision(T)) before rounding")
    println("P: (", join(repr.(T.(P)), ", "), ")")
end

jobs = ((Float64, erf, (6, 4, 2), 6), (Float64, erfc, (9, 6, 3, 1), 6),
        (Float32, erf, (3, 1), 4), (Float32, erfc, (4, 2), 4))
fits = fetch.([Threads.@spawn(fit(job...)) for job in jobs])
for ((T, f, lens, _), (terms, c, e)) in zip(jobs, fits)
    println("# $f(::$T): fit error ", e, " * 2^-$(precision(T))")
    for m in 0:length(lens)-1
        println("u^$m: ", join(["$(repr(ci)) t^$k" for (ci, (k, mm)) in zip(c, terms) if mm == m], ", "))
    end
end
