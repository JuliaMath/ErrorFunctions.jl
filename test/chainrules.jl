@testset "ChainRules" begin
    for x in (1.0, -1.0, 0.0, 0.5, 10.0, -17.1)
        test_scalar(erf, x)
        test_scalar(erfc, x)
        test_scalar(erfcx, x)
        test_scalar(logerfc, x)
        test_scalar(logerfcx, x)
        test_scalar(erfi, x)
        test_scalar(dawson, x)
        if 0 < x < 1
            test_scalar(erfinv, x)
            test_scalar(erfcinv, x)
        end
    end
    for z in (1.0 + 0.5im, -0.3 + 2.0im, 3.0 - 1.0im, 0.2 - 0.1im)
        for f in (erf, erfc, erfcx, erfi, dawson, faddeeva)
            test_scalar(f, z)
        end
    end
    # Accuracy against the same rules in BigFloat, including large |x|, where the derivatives
    # of erfcx, logerfc, logerfcx and dawson are small next to the terms of the ODEs that
    # define them. At 1024 bits the cancellation there costs nothing.
    deriv(f, x...) = Base.tail(ChainRulesCore.rrule(f, x...)[2](one(x[1])))
    xs = (-3.0, -0.5, 0.1, 0.5, 2.0, 3.9, 4.1, 7.0, 30.0, 1e3, 1e8, 1e15)
    cases = (erf => xs, erfc => xs, erfi => xs, logerfc => xs, erfcx => xs, logerfcx => xs,
        dawson => xs, erfinv => (-0.99, -0.5, 0.0, 0.1, 0.5, 0.9, 0.999),
        erfcinv => (1e-30, 1e-5, 0.1, 0.5, 1.0, 1.5, 1.9),
        erf => [(x, y) for x in (1.5, 2.5, 10.5) for y in (1.5, 2.5, 10.5)])
    setprecision(BigFloat, 1024) do
        for (f, ps) in cases, T in (Float16, Float32, Float64), p in ps
            x = T.(p)
            isfinite(f(x...)) || continue
            r = T.(deriv(f, big.(x)...))
            d = @inferred deriv(f, x...)
            @test all(di -> di isa T, d)
            @test all(@. !isfinite(r) | (abs(d - r) <= 100 * eps(r)))
        end
    end
    for T in (Float32, Float64)
        @test @inferred(deriv(faddeeva, Complex{T}(0.5, 0.25)))[1] isa Complex{T}
    end
    @test deriv(logerfc, 4_000_000_000)[1] ≈ deriv(logerfc, 4.0e9)[1]
    @test deriv(erf, 4_000_000_000)[1] == 0
end
