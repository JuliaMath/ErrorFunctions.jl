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
    # Accuracy against BigFloat, including large |x|, where the derivatives of erfcx, logerfc,
    # logerfcx and dawson are small next to the terms of the ODEs that define them
    deriv(f, x) = ChainRulesCore.rrule(f, x)[2](one(x))[2]
    xs = (-3.0, -0.5, 0.1, 0.5, 2.0, 3.9, 4.1, 7.0, 30.0, 1e3, 1e8, 1e15)
    refs = (
        (erf, 16, x -> 2exp(-x^2) / sqrt(big(π)), xs),
        (erfc, 16, x -> -2exp(-x^2) / sqrt(big(π)), xs),
        (erfi, 16, x -> 2exp(x^2) / sqrt(big(π)), xs),
        (logerfc, 4, x -> -2 / (sqrt(big(π)) * erfcx(x)), xs),
        (erfcx, 4, x -> 2x * erfcx(x) - 2 / sqrt(big(π)), xs),
        (logerfcx, 8, x -> 2x - 2 / (sqrt(big(π)) * erfcx(x)), xs),
        (dawson, 64, x -> 1 - 2x * dawson(x), xs),
        (erfinv, 8, x -> sqrt(big(π)) * exp(erfinv(x)^2) / 2,
            (-0.99, -0.5, 0.0, 0.1, 0.5, 0.9, 0.999)),
        (erfcinv, 80, x -> -sqrt(big(π)) * exp(erfcinv(x)^2) / 2,
            (1e-30, 1e-5, 0.1, 0.5, 1.0, 1.5, 1.9)),
    )
    setprecision(BigFloat, 1024) do
        for (f, tol, ref, pts) in refs, T in (Float16, Float32, Float64)
            for x in T.(pts)
                r = T(ref(big(x)))
                isfinite(r) || continue
                d = @inferred deriv(f, x)
                @test d isa T
                @test abs(d - r) <= tol * eps(r)
            end
        end
    end
    for T in (Float32, Float64)
        @test @inferred(deriv(faddeeva, Complex{T}(0.5, 0.25))) isa Complex{T}
    end
    @test deriv(logerfc, 4_000_000_000) ≈ deriv(logerfc, 4.0e9)
    @test deriv(erf, 4_000_000_000) == 0
    for x in (1.5, 2.5, 10.5), y in (1.5, 2.5, 10.5)
        test_frule(erf, x, y)
        test_rrule(erf, x, y)
    end
end
