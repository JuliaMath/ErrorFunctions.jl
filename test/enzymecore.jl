@testset "EnzymeCore" begin
    @test Base.get_extension(ErrorFunctions, :ErrorFunctionsEnzymeCoreExt) !== nothing

    for f in (erf, erfc, erfcx, erfi, dawson), T in (Float16, Float32, Float64, ComplexF32, ComplexF64)
        @test EnzymeRules.has_frule_from_sig(Tuple{typeof(f),T})
        @test EnzymeRules.has_rrule_from_sig(Tuple{typeof(f),T})
    end
    for T in (ComplexF32, ComplexF64)
        @test EnzymeRules.has_frule_from_sig(Tuple{typeof(faddeeva),T})
        @test EnzymeRules.has_rrule_from_sig(Tuple{typeof(faddeeva),T})
    end
    for f in (erfinv, erfcinv, logerfc, logerfcx), T in (Float16, Float32, Float64)
        @test EnzymeRules.has_frule_from_sig(Tuple{typeof(f),T})
        @test EnzymeRules.has_rrule_from_sig(Tuple{typeof(f),T})
    end
    for f in (erf, logerf), T in (Float16, Float32, Float64)
        @test EnzymeRules.has_frule_from_sig(Tuple{typeof(f),T,T})
        @test EnzymeRules.has_rrule_from_sig(Tuple{typeof(f),T,T})
    end

    if TEST_ENZYME
        @testset "Enzyme autodiff" begin
            cr_deriv(f, x...) = Base.tail(ChainRulesCore.rrule(f, x...)[2](one(float(x[1]))))

            # Points chosen to exercise table reduction (erf/erfc/erfinv/erfcinv),
            # tail clamping (4.1f0), bit-level tails (0.96, 0.01, 7.0) and negative logerfc.
            unary_cases = (
                (erf, 0.3), (erf, 1.2), (erf, 4.1f0),
                (erfc, 0.2), (erfc, 1.2), (erfc, 7.0), (erfc, -4.1f0),
                (erfcx, 1.2), (erfcx, -1.2), (erfcx, 30.0),
                (erfi, 0.3), (erfi, 1.2),
                (dawson, 0.3), (dawson, 1.5), (dawson, 10.0),
                (erfinv, 0.1), (erfinv, 0.6), (erfinv, 0.96),
                (erfcinv, 0.01), (erfcinv, 0.3), (erfcinv, 1.7),
                (logerfc, -1.2), (logerfc, 0.2), (logerfc, 2.5),
                (logerfcx, -1.2), (logerfcx, 0.2), (logerfcx, 2.5),
            )
            for (f, x) in unary_cases
                ref = only(cr_deriv(f, x))
                rev = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Active(x))[1][1]
                fwd = Enzyme.autodiff(Enzyme.Forward, f, Enzyme.Duplicated(x, one(x)))[1]
                @test rev ≈ ref rtol = 4 * eps(typeof(x))
                @test fwd ≈ ref rtol = 4 * eps(typeof(x))
            end

            # Reverse over ForwardDiff must differentiate the partials of the Dual.
            for f in (erf, erfcx, logerfc, erfinv, u -> logerf(u, 2.0),
                      u -> real(faddeeva(complex(u, 0.5))))
                df(x) = ForwardDiff.derivative(f, x)
                rev = Enzyme.autodiff(Enzyme.Reverse, df, Enzyme.Active, Enzyme.Active(0.7))[1][1]
                @test rev ≈ ForwardDiff.derivative(df, 0.7) rtol = 1e-12
            end
            at_origin(y) = ForwardDiff.derivative(t -> erf(y * t), 0.0)
            @test Enzyme.autodiff(Enzyme.Reverse, at_origin, Enzyme.Active, Enzyme.Active(0.0))[1][1] ≈
                  2 / sqrt(π)

            # Forward over reverse at the symmetry point of erfcinv.
            dinv(x) = Enzyme.autodiff(Enzyme.Reverse, erfcinv, Enzyme.Active, Enzyme.Active(x))[1][1]
            @test iszero(Enzyme.autodiff(Enzyme.Forward, dinv, Enzyme.Duplicated(1.0, 1.0))[1])

            # faddeeva on real input
            for g in (x -> real(faddeeva(x)), x -> imag(faddeeva(x)))
                ref = ForwardDiff.derivative(g, 0.8)
                rev = Enzyme.autodiff(Enzyme.Reverse, g, Enzyme.Active, Enzyme.Active(0.8))[1][1]
                fwd = Enzyme.autodiff(Enzyme.Forward, g, Enzyme.Duplicated(0.8, 1.0))[1]
                @test rev ≈ ref rtol = 1e-13
                @test fwd ≈ ref rtol = 1e-13
            end

            # Complex inputs, including real/imaginary axis fast-paths
            for f in (erf, erfc, erfcx, erfi, dawson, faddeeva),
                z0 in (0.8 + 0.5im, 1.2 + 0.0im, 0.0 + 1.2im)
                g(z) = real(f(z)) + 2 * imag(f(z))
                ref = ChainRulesCore.rrule(f, z0)[2](1.0 + 2.0im)[2]
                rev = Enzyme.autodiff(Enzyme.Reverse, g, Enzyme.Active, Enzyme.Active(z0))[1][1]
                fwd_re = Enzyme.autodiff(Enzyme.Forward, f, Enzyme.Duplicated(z0, 1.0 + 0.0im))[1]
                fwd_im = Enzyme.autodiff(Enzyme.Forward, f, Enzyme.Duplicated(z0, 0.0 + 1.0im))[1]
                @test rev ≈ ref rtol = 1e-12
                @test real(fwd_re) + 2 * imag(fwd_re) ≈ real(ref) rtol = 1e-12
                @test real(fwd_im) + 2 * imag(fwd_im) ≈ imag(ref) rtol = 1e-12
            end

            # Binary erf and logerf (both active and one Const)
            for (f, a, b) in (
                (erf, -0.3, 1.1), (erf, 1.5, 2.5),
                (logerf, -0.3, 1.1), (logerf, -1.2, 1.5), (logerf, 1.5, 2.5), (logerf, 20.0, 21.0),
            )
                ra, rb = cr_deriv(f, a, b)
                ga, gb = Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Active(a), Enzyme.Active(b))[1]
                @test ga ≈ ra rtol = 1e-12
                @test gb ≈ rb rtol = 1e-12
                @test Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Active(a), Enzyme.Const(b))[1] isa Tuple{Float64,Nothing}
                @test Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Active(a), Enzyme.Const(b))[1][1] ≈ ra rtol = 1e-12
                @test Enzyme.autodiff(Enzyme.Reverse, f, Enzyme.Active, Enzyme.Const(a), Enzyme.Active(b))[1][2] ≈ rb rtol = 1e-12
                @test Enzyme.autodiff(Enzyme.Forward, f, Enzyme.Duplicated(a, 1.0), Enzyme.Const(b))[1] ≈ ra rtol = 1e-12
                @test Enzyme.autodiff(Enzyme.Forward, f, Enzyme.Const(a), Enzyme.Duplicated(b, 1.0))[1] ≈ rb rtol = 1e-12
            end
            @test_throws DomainError Enzyme.autodiff(
                Enzyme.Reverse, logerf, Enzyme.Active, Enzyme.Active(2.0), Enzyme.Active(1.0)
            )
            @test_throws DomainError Enzyme.autodiff(
                Enzyme.Reverse, logerf, Enzyme.Active, Enzyme.Active(28.5), Enzyme.Active(28.0)
            )
        end
    end
end
