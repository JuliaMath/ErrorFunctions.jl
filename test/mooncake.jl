@testset "Mooncake" begin
    @test Base.get_extension(ErrorFunctions, :ErrorFunctionsMooncakeExt) !== nothing
    rng = Xoshiro(12345)
    cr_deriv(f, x...) = Base.tail(ChainRulesCore.rrule(f, x...)[2](one(float(x[1]))))
    mode = isdefined(Mooncake, Symbol("@from_chainrules")) ? nothing : Mooncake.ReverseMode

    unary_cases = (
        (erf, 0.3), (erf, 1.2), (erf, 1.2f0),
        (erfc, 0.2), (erfc, 1.2), (erfc, 7.0),
        (erfcx, 1.2), (erfcx, -1.2),
        (erfi, 0.3), (erfi, 1.2),
        (dawson, 0.3), (dawson, 1.5),
        (faddeeva, 0.8),
        (erfinv, 0.6), (erfinv, 0.96),
        (erfcinv, 0.01), (erfcinv, 0.3),
        (logerfc, -1.2), (logerfc, 0.2), (logerfc, 2.5),
        (logerfcx, -1.2), (logerfcx, 0.2), (logerfcx, 2.5),
    )
    for (f, x) in unary_cases
        Mooncake.TestUtils.test_rule(rng, f, x; is_primitive = true, mode)
        if f !== faddeeva
            cache = Mooncake.prepare_gradient_cache(f, x)
            _, (_, g) = Mooncake.value_and_gradient!!(cache, f, x)
            @test g ≈ only(cr_deriv(f, x)) rtol = 4 * eps(typeof(x))
        end
    end

    # Exhaustive check of extreme tail/clamp points against ChainRules
    for (f, x) in ((erf, 4.1f0), (erfc, -4.1f0), (erfcinv, 1e-25), (erfcx, 30.0))
        cache = Mooncake.prepare_gradient_cache(f, x)
        _, (_, g) = Mooncake.value_and_gradient!!(cache, f, x)
        @test g ≈ only(cr_deriv(f, x)) rtol = 4 * eps(typeof(x))
    end

    # Complex inputs, including real/imaginary axis fast-paths
    for f in (erf, erfc, erfcx, erfi, dawson, faddeeva),
        z0 in (0.8 + 0.5im, 1.2 + 0.0im, 0.0 + 1.2im)
        Mooncake.TestUtils.test_rule(rng, f, z0; is_primitive = true, mode)
        g(z) = real(f(z)) + 2 * imag(f(z))
        ref = ChainRulesCore.rrule(f, z0)[2](1.0 + 2.0im)[2]
        cache = Mooncake.prepare_gradient_cache(g, z0)
        _, (_, gz) = Mooncake.value_and_gradient!!(cache, g, z0)
        @test gz ≈ ref rtol = 1e-12
    end

    # Binary erf and logerf
    for (f, a, b) in (
        (erf, -0.3, 1.1), (erf, 1.5, 2.5),
        (logerf, -0.3, 0.4), (logerf, -1.2, 1.5), (logerf, 1.5, 2.5), (logerf, 20.0, 21.0),
    )
        Mooncake.TestUtils.test_rule(rng, f, a, b; is_primitive = true, mode)
        ra, rb = cr_deriv(f, a, b)
        cache = Mooncake.prepare_gradient_cache(f, a, b)
        _, (_, ga, gb) = Mooncake.value_and_gradient!!(cache, f, a, b)
        @test ga ≈ ra rtol = 1e-12
        @test gb ≈ rb rtol = 1e-12
    end

    @static if isdefined(Mooncake, :Nfwd)
        using Mooncake.Nfwd: NDual, ndual_partials, ndual_value
        for (f, x) in (
            (erf, 1.2), (erfc, 0.2), (erfcx, 2.5), (erfi, 1.1), (dawson, 1.5),
            (erfinv, 0.8), (erfcinv, 0.05), (logerfc, -1.2), (logerfcx, -1.2),
        )
            d = f(NDual{Float64,2}(x, (1.0, 0.0)))
            @test ndual_value(d) === f(x)
            @test ndual_partials(d)[1] === ForwardDiff.derivative(f, x)
            @test ndual_partials(d)[2] == 0.0
        end
        # Strong zero at domain boundary
        d_inf = erfinv(NDual{Float64,2}(1.0, (0.0, 1.0)))
        @test ndual_partials(d_inf)[1] == 0.0 && isinf(ndual_partials(d_inf)[2])

        # Complex and faddeeva(::NDual)
        wf = faddeeva(NDual{Float64,2}(0.8, (1.0, 0.0)))
        @test Complex(ndual_value(real(wf)), ndual_value(imag(wf))) === faddeeva(0.8)
        @test ndual_partials(real(wf))[1] ≈ ForwardDiff.derivative(t -> real(faddeeva(t)), 0.8)
        @test ndual_partials(imag(wf))[1] ≈ ForwardDiff.derivative(t -> imag(faddeeva(t)), 0.8)
        for f in (erf, erfc, erfcx, erfi, dawson, faddeeva)
            zc = Complex(NDual{Float64,2}(1.2, (1.0, 0.0)), NDual{Float64,2}(0.0, (0.0, 1.0)))
            wc = f(zc)
            _, dw = ChainRulesCore.frule((ChainRulesCore.NoTangent(), 1.0 + 0.0im), f, 1.2 + 0.0im)
            @test Complex(ndual_partials(real(wc))[1], ndual_partials(imag(wc))[1]) ≈ dw
            @test Complex(ndual_partials(real(wc))[2], ndual_partials(imag(wc))[2]) ≈ im * dw
        end

        # Binary NDual combinations and Hessians
        for (f, a, b) in ((erf, -0.3, 1.1), (logerf, -1.2, 1.5))
            da = NDual{Float64,2}(a, (1.0, 0.0))
            db = NDual{Float64,2}(b, (0.0, 1.0))
            rab = f(da, db)
            ra, rb = cr_deriv(f, a, b)
            @test ndual_partials(rab)[1] ≈ ra && ndual_partials(rab)[2] ≈ rb
            @test ndual_partials(f(da, b))[1] ≈ ra
            @test ndual_partials(f(a, db))[2] ≈ rb
            da32 = NDual{Float32,2}(Float32(a), (1f0, 0f0))
            @test f(da32, db) isa NDual{Float64,2}
            @test_throws DimensionMismatch f(NDual{Float64,1}(a, (1.0,)), db)
        end
        if isdefined(Mooncake, :prepare_hessian_cache)
            hfun(v) = erf(v[1]) + logerfc(v[2]) + logerf(v[1], v[2] + 3.0)
            v0 = [-0.4, 1.2]
            hcache = Mooncake.prepare_hessian_cache(hfun, v0)
            val, grad, hess = Mooncake.value_gradient_and_hessian!!(hcache, hfun, v0)
            @test val ≈ hfun(v0)
            @test grad ≈ ForwardDiff.gradient(hfun, v0) rtol = 1e-11
            @test hess ≈ ForwardDiff.hessian(hfun, v0) rtol = 1e-11
        end
    end
end
