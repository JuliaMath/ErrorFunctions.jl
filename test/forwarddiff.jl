@testset "ForwardDiff" begin
    @test Base.get_extension(ErrorFunctions, :ErrorFunctionsForwardDiffExt) !== nothing
    cr_deriv(f, x...) = Base.tail(ChainRulesCore.rrule(f, x...)[2](one(float(x[1]))))

    xs = (-17.1, -3.0, -1.0, -0.5, 0.0, 0.1, 0.5, 1.0, 2.0, 4.1, 7.0, 30.0)
    unary_cases = (
        erf => xs,
        erfc => xs,
        erfcx => xs,
        erfi => (-3.0, -0.5, 0.0, 0.3, 1.2, 4.0),
        dawson => xs,
        erfinv => (-0.99, -0.5, 0.0, 0.2, 0.6, 0.96),
        erfcinv => (1e-20, 0.01, 0.3, 1.0, 1.7, 1.99),
        logerfc => xs,
        logerfcx => xs,
    )

    for (f, pts) in unary_cases, x0 in pts
        for T in (Float16, Float32, Float64)
            x = T(x0)
            isfinite(f(x)) || continue
            d = @inferred ForwardDiff.derivative(f, x)
            @test d isa T
            @test d === only(cr_deriv(f, x))
        end
        xb = big(x0)
        isfinite(f(xb)) || continue
        db = ForwardDiff.derivative(f, xb)
        @test db isa BigFloat
        @test isequal(db, only(cr_deriv(f, xb)))
    end

    # 0-partial Duals (N = 0)
    d0 = ForwardDiff.Dual(0.6)
    d0_hi = ForwardDiff.Dual(1.2)
    for f in (erf, erfc, erfcx, erfi, dawson, erfinv, erfcinv, logerfc, logerfcx)
        @test @inferred(f(d0)) === ForwardDiff.Dual(f(0.6))
    end
    for f in (erf, erfc, erfcx, erfi, dawson, faddeeva)
        @test @inferred(f(Complex(d0, d0))) === Complex(ForwardDiff.Dual(real(f(0.6 + 0.6im))),
                                                        ForwardDiff.Dual(imag(f(0.6 + 0.6im))))
    end
    @test @inferred(erf(d0, d0_hi)) === ForwardDiff.Dual(erf(0.6, 1.2))
    @test @inferred(logerf(d0, d0_hi)) === ForwardDiff.Dual(logerf(0.6, 1.2))

    # Integer input promotion and 2nd-order derivatives (including far-tail erfcx/dawson/logerfcx)
    @test ForwardDiff.derivative(erf, 1) === ForwardDiff.derivative(erf, 1.0)
    setprecision(BigFloat, 512) do
        for (f, x) in (
            (erf, 1.2), (erfc, 1.2), (erfcx, 2.5), (erfcx, 1e8), (erfi, 1.1),
            (dawson, 1.5), (dawson, 1e8), (dawson, -1e8), (erfinv, 0.6), (erfinv, 0.8),
            (erfcinv, 0.05), (erfcinv, prevfloat(1.0)), (erfcinv, 1.0), (erfcinv, nextfloat(1.0)),
            (logerfc, -1.2), (logerfc, 2.5), (logerfcx, -1.2), (logerfcx, 2.5),
            (logerfcx, 1e8), (logerfcx, 1e10),
        )
            xb = big(x)
            h = max(abs(xb), one(xb)) * big(2.0)^(-128)
            ref2 = Float64((f(xb + h) - 2 * f(xb) + f(xb - h)) / h^2)
            d2 = ForwardDiff.derivative(t -> ForwardDiff.derivative(f, t), x)
            @test isapprox(d2, ref2; rtol = 1e-10)
            cr2 = ForwardDiff.derivative(t -> only(cr_deriv(f, t)), x)
            @test isapprox(cr2, ref2; rtol = 1e-10)
        end
        for T in (Float16, Float32)
            @test @inferred(ForwardDiff.derivative(t -> ForwardDiff.derivative(erfcx, t), T(8))) isa T
            @test @inferred(ForwardDiff.derivative(t -> ForwardDiff.derivative(dawson, t), T(8))) isa T
        end
        @test ForwardDiff.derivative(t -> ForwardDiff.derivative(erfcx, t), big(2.5)) isa BigFloat
        @test ForwardDiff.derivative(t -> ForwardDiff.derivative(dawson, t), big(2.5)) isa BigFloat
    end

    # The inner partial vanishes at the origin, but its outer derivative is one.
    H = ForwardDiff.hessian(v -> erf(v[1] * v[2]), [0.0, 0.0])
    @test H ≈ (2 / sqrt(π)) * [0 1; 1 0]

    # Strong zero: a zero partial multiplied by an infinite derivative remains zero
    for (f, x) in ((erfinv, 1.0), (erfinv, -1.0), (erfcinv, 0.0), (erfcinv, 2.0))
        dz = ForwardDiff.Dual(x, 0.0, 1.0)
        y = f(dz)
        @test ForwardDiff.partials(y, 1) == 0.0
        @test isinf(ForwardDiff.partials(y, 2))
        # The second variable is absent, so its derivative stays zero under nesting.
        H = ForwardDiff.hessian(v -> f(v[1]), [x, 0.0])
        @test iszero(H[2, 2])
    end

    # Real and complex arguments for holomorphic functions, including faddeeva(::Dual)
    z16 = Complex{Float16}(0.5, 0.5)
    d16 = ForwardDiff.derivative(t -> erf(z16 + t), Float16(0))
    @test d16 isa Complex{Float16}
    @test d16 ≈ 2 / sqrt(π) * exp(-ComplexF64(z16)^2) rtol = 2 * eps(Float16)
    @test ForwardDiff.derivative(x -> real(faddeeva(x)), 0.8) ≈
          real(only(ChainRulesCore.rrule(faddeeva, 0.8)[2](1.0 + 0.0im)[2:end]))
    @test ForwardDiff.derivative(x -> imag(faddeeva(x)), 0.8) ≈
          real(only(ChainRulesCore.rrule(faddeeva, 0.8)[2](0.0 + 1.0im)[2:end]))
    for f in (erf, erfc, erfcx, erfi, dawson, faddeeva),
        z0 in (0.8 + 0.5im, 1.2 + 0.0im, 0.0 + 1.2im, -0.3 + 2.0im)
        _, dw = ChainRulesCore.frule((ChainRulesCore.NoTangent(), 1.0 + 0.0im), f, z0)
        gx = ForwardDiff.derivative(t -> f(z0 + t), 0.0)
        gy = ForwardDiff.derivative(t -> f(z0 + im * t), 0.0)
        @test gx ≈ dw rtol = 1e-13
        @test gy ≈ im * dw rtol = 1e-13
        H = ForwardDiff.hessian(v -> real(f(Complex(v[1], v[2]))), [real(z0), imag(z0)])
        @test isapprox(H[1, 1], -H[2, 2]; atol = 1e-10, rtol = 1e-10)
        @test isapprox(H[1, 2], H[2, 1]; atol = 1e-10, rtol = 1e-10)
    end

    # The ODEs cancel in the algebraic tails. On the lower diagonal the
    # exponential term in faddeeva and dawson (and erfcx on the left) matters.
    setprecision(BigFloat, 256) do
        h = big(2.0)^(-64)
        for f in (faddeeva, erfcx, dawson), T in (Float32, Float64),
            z in (12.0 - 1im, 1e4 + 0im, 1e6 + 1im, -12.0 - 12im, -1e9 - 1e9im,
                  complex(1f4, -prevfloat(1f4)), 1e6 - 999999.99998im)
            zt = Complex{T}(z)
            zb = big(zt)
            fp, fm = f(zb + h), f(zb - h)
            ref = (fp - fm) / (2h)
            ref2 = (fp - 2 * f(zb) + fm) / h^2
            df(t) = ForwardDiff.derivative(u -> f(zt + u), t)
            d = df(zero(T))
            @test d isa Complex{T}
            @test d ≈ ref rtol = 12 * eps(T)
            @test ForwardDiff.derivative(df, zero(T)) ≈ ref2 rtol = 32 * eps(T)
        end
    end
    @test real(ForwardDiff.derivative(faddeeva, 10.0)) ≈ -20 * exp(-100)
    @test ForwardDiff.derivative(faddeeva, 1e9) ≈ -im / (sqrt(π) * 1e18) rtol = 4 * eps()
    H = ForwardDiff.hessian(v -> real(faddeeva(complex(v[1], v[2]))), [1e9, 0.0])
    @test H[1, 2] ≈ H[2, 1] ≈ -2 / (sqrt(π) * 1e27)

    # Binary erf and logerf: same tag, one plain argument, nested tags, close-pair Hessians,
    # domain error, and unordered tags
    for (f, pairs) in (
        erf => ((-0.3, 1.1), (1.5, 2.5), (-2.5, -1.5)),
        logerf => ((-0.4, 0.3), (-1.2, 1.5), (0.2, 2.5), (1.5, 2.5), (20.0, 21.0)),
    )
        for (a, b) in pairs, T in (Float32, Float64)
            at, bt = T(a), T(b)
            ra, rb = cr_deriv(f, at, bt)
            g = ForwardDiff.gradient(v -> f(v[1], v[2]), [at, bt])
            @test g[1] ≈ ra rtol = 4 * eps(T)
            @test g[2] ≈ rb rtol = 4 * eps(T)
            @test ForwardDiff.derivative(u -> f(u, bt), at) === ra
            @test ForwardDiff.derivative(v -> f(at, v), bt) === rb
            # Nested tags in both nesting orders
            ab = ForwardDiff.derivative(u -> ForwardDiff.derivative(v -> f(u, v), bt), at)
            ba = ForwardDiff.derivative(v -> ForwardDiff.derivative(u -> f(u, v), at), bt)
            H = ForwardDiff.hessian(v -> f(v[1], v[2]), [at, bt])
            @test isapprox(ab, H[1, 2]; atol = 100 * eps(T), rtol = 100 * eps(T))
            @test isapprox(ba, H[2, 1]; atol = 100 * eps(T), rtol = 100 * eps(T))
        end
    end
    setprecision(BigFloat, 512) do
        h = big(2.0)^(-128)
        for (a, b) in ((0.4, 0.4 + 1e-8), (10.5, 10.5 + 1e-8))
            ab, bb = big(a), big(b)
            ref12 = Float64((logerf(ab + h, bb + h) - logerf(ab + h, bb - h) -
                             logerf(ab - h, bb + h) + logerf(ab - h, bb - h)) / (4 * h^2))
            H = ForwardDiff.hessian(v -> logerf(v[1], v[2]), [a, b])
            @test isapprox(H[1, 2], ref12; rtol = 1e-10)
            @test isapprox(H[2, 1], ref12; rtol = 1e-10)
        end
    end
    @test_throws DomainError ForwardDiff.gradient(v -> logerf(v[1], v[2]), [28.5, 28.0])
    dA = ForwardDiff.Dual{:TagA}(0.2, 1.0)
    dB = ForwardDiff.Dual{:TagB}(0.8, 1.0)
    @test_throws ForwardDiff.DualMismatchError erf(dA, dB)
    @test_throws ForwardDiff.DualMismatchError logerf(dA, dB)
end
