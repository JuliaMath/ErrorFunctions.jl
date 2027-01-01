@testset "ChainRules" begin
    for z in (1.0 + 0.5im, -0.3 + 2.0im, 3.0 - 1.0im, 0.2 - 0.1im, big(1.0 + 0.5im))
        for f in (erf, erfc, erfcx, erfi, dawson, faddeeva)
            test_scalar(f, z)
        end
    end
    # The rules are checked against finite differences in BigFloat, which resolve them even at
    # large |x|, where the derivatives of erfcx, logerfc, logerfcx and dawson are small next
    # to the terms of the ODEs that define them. The Float16, Float32 and Float64 rules are
    # then checked against the BigFloat ones.
    deriv(f, x...) = Base.tail(ChainRulesCore.rrule(f, x...)[2](one(x[1])))
    xs = (-17.1, -3.0, -1.0, -0.5, 0.0, 0.1, 0.5, 1.0, 2.0, 3.9, 4.1, 7.0, 10.0, 30.0, 1e3,
        1e8, 1e15)
    cases = (erf => xs, erfc => xs, erfi => xs, logerfc => xs, erfcx => xs, logerfcx => xs,
        dawson => xs, erfinv => (-0.99, -0.5, 0.0, 0.1, 0.5, 0.9, 0.999),
        erfcinv => (1e-30, 1e-5, 0.1, 0.5, 1.0, 1.5, 1.9),
        erf => [(x, y) for x in (1.5, 2.5, 10.5) for y in (1.5, 2.5, 10.5)],
        logerf => [
            (-0.4, 0.3), (-1.5, 1.2), (-10.5, -2.5), (-2.5, -1.5),
            (-0.4 - 1e-12, -0.4), (-1e-13, 1e-13), (0.4, 0.4 + 1e-12),
            (0.5 - 1e-13, 0.5 + 1e-13), (0.2, 0.6), (0.2, 2.5), (1.5, 2.5),
            (1.5, 1.501), (10.5, 11.5), (10.5, 10.5001), (30.0, 31.0), (1e8, 2e8),
        ])
    setprecision(BigFloat, 1024) do
        for (f, ps) in cases, p in ps
            isfinite(f(Float64.(p)...)) || continue
            test_frule(f, big.(p)...)
            test_rrule(f, big.(p)...)
            for T in (Float16, Float32, Float64)
                x = T.(p)
                x isa Tuple{T,T} && f === logerf && x[1] == x[2] && continue
                isfinite(f(x...)) || continue
                r = T.(deriv(f, big.(x)...))
                d = @inferred deriv(f, x...)
                @test all(di -> di isa T, d)
                @test all(@. !isfinite(r) | (abs(d - r) <= 100 * eps(r)))
            end
        end
    end
    # Adjacent floats where erf(b) == erf(a), subnormal interval near 0, and a + b > floatmax
    setprecision(BigFloat, 1024) do
        for (a, b) in (
            (0.49000000000000005, 0.4900000000000001),
            (0.0, 6e-309),
            (8.95e307, 9.05e307),
            (1.68f38, 1.73f38),
        )
            T = typeof(a)
            ra, rb = T.(deriv(logerf, big(a), big(b)))
            da, db = @inferred deriv(logerf, a, b)
            @test isfinite(da) && isfinite(db)
            @test abs(da - ra) <= 8 * eps(ra)
            @test abs(db - rb) <= 8 * eps(rb)
        end
    end
    @test deriv(logerf, 2f38, 3f38) === (-Inf32, 0f0)
    @test_throws DomainError deriv(logerf, 2.0, 1.0)
    @test_throws DomainError deriv(logerf, 28.5, 28.0)

    # Far-tail logerfcx where erfcx'(x) underflows (Float32/Float64) or cancels (BigFloat)
    @test only(deriv(logerfcx, 1f25)) ≈ -1f-25 rtol = 2 * eps(Float32)
    @test only(deriv(logerfcx, 1e200)) ≈ -1e-200 rtol = 2 * eps(Float64)
    setprecision(BigFloat, 256) do
        @test only(deriv(logerfcx, big(1e200))) ≈ -inv(big(1e200)) rtol = 2 * eps(BigFloat)
    end

    # exp(erfcinv(x)^2) would have errors of hundreds of eps here, and dividing before /2
    # would prematurely overflow in the top binade
    for x in (Float16(3.0e-6), 1f-30, 1e-300, 1.5e-310, 1.1e-310, prevfloat(2f0, 3), prevfloat(2.0, 3))
        r = oftype(x, only(deriv(erfcinv, big(x))))
        d = only(deriv(erfcinv, x))
        @test isfinite(d)
        @test abs(d - r) <= 8 * eps(r)
    end
    for x in (0f0, 0.0, 2f0, 2.0)
        @test only(deriv(erfcinv, x)) === oftype(x, -Inf)
    end
    # exp(erfinv(x)^2) would likewise magnify the error of erfinv near ±1
    for x in (prevfloat(1f0, 3), prevfloat(1.0, 3), nextfloat(-1f0, 3), nextfloat(-1.0, 3))
        r = oftype(x, only(deriv(erfinv, big(x))))
        @test abs(only(deriv(erfinv, x)) - r) <= 8 * eps(r)
    end
    for x in (-1f0, -1.0, 1f0, 1.0)
        @test only(deriv(erfinv, x)) === oftype(x, Inf)
    end
    # Infinite and equal endpoints, including BigFloat where z * Ω would hit Inf * 0 = NaN
    for T in (Float32, Float64, BigFloat)
        @test only(deriv(erfcx, T(Inf))) == 0
        @test only(deriv(dawson, T(Inf))) == 0
        @test only(deriv(dawson, T(-Inf))) == 0
        @test only(deriv(logerfcx, T(Inf))) == 0
        @test only(deriv(faddeeva, Complex(zero(T), T(Inf)))) == 0
        @test only(deriv(faddeeva, Complex(T(Inf), zero(T)))) == 0
        @test deriv(logerf, T(1), T(Inf)) == (only(deriv(logerfc, T(1))), zero(T))
        @test deriv(logerf, T(-Inf), T(-1)) == (zero(T), -only(deriv(logerfc, T(1))))
        @test deriv(logerf, T(0), T(0)) == (T(-Inf), T(Inf))
        @test deriv(logerf, T(1), T(1)) == (T(-Inf), T(Inf))
        @test all(isnan, deriv(logerf, T(Inf), T(Inf)))
        @test all(isnan, deriv(logerf, T(-Inf), T(-Inf)))
    end
    for T in (Float32, Float64)
        @test @inferred(deriv(faddeeva, Complex{T}(0.5, 0.25)))[1] isa Complex{T}
    end
    @test deriv(logerfc, 4_000_000_000)[1] ≈ deriv(logerfc, 4.0e9)[1]
    @test deriv(erf, 4_000_000_000)[1] == 0
end
