@testset "reference values" begin
    @testset "real argument" begin
        for T in (Float16, Float32, Float64)
            @test @inferred(erf(T(1))) isa T
            @test erf(T(0.25))   ≈ T(0.27632639016823696) rtol=2*eps(T)
            @test erf(T(0.75))   ≈ T(0.7111556336535151) rtol=2*eps(T)
            @test erf(T(1))   ≈ T(0.84270079294971486934) rtol=2*eps(T)
            @test erf(T(1.5))   ≈ T(0.9661051464753108) rtol=2*eps(T)
            @test erf(T(2.5))   ≈ T(0.9995930479825551) rtol=2*eps(T)
            @test erf(T(3.5))   ≈ T(0.9999992569016276) rtol=2*eps(T)
            @test erf(T(4.5))   ≈ T(0.9999999998033839) rtol=2*eps(T)
            @test erf(T(6))   ≈ T(1.0) rtol=2*eps(T)

            @test erf(T(-0.25))   ≈ T(-0.27632639016823696) rtol=2*eps(T)
            @test erf(T(-0.75))   ≈ T(-0.7111556336535151) rtol=2*eps(T)
            @test erf(T(-1))   ≈ T(-0.84270079294971486934) rtol=2*eps(T)
            @test erf(T(-1.5))   ≈ T(-0.9661051464753108) rtol=2*eps(T)
            @test erf(T(-2.5))   ≈ T(-0.9995930479825551) rtol=2*eps(T)
            @test erf(T(-3.5))   ≈ T(-0.9999992569016276) rtol=2*eps(T)
            @test erf(T(-4.5))   ≈ T(-0.9999999998033839) rtol=2*eps(T)
            @test erf(T(-6))   ≈ T(-1.0) rtol=2*eps(T)

            @test isnan(erf(T(NaN)))

            @test @inferred(erfc(T(1))) isa T
            @test erfc(T(0.25))   ≈ T(0.7236736098317631) rtol=2*eps(T)
            @test erfc(T(0.75))   ≈ T(0.28884436634648486) rtol=2*eps(T)
            @test erfc(T(1.0))   ≈ T(0.15729920705028513) rtol=2*eps(T)
            @test erfc(T(2.0))   ≈ T(0.004677734981047266) rtol=2*eps(T)
            @test erfc(T(3.0))   ≈ T(2.209049699858544e-5) rtol=2*eps(T)
            @test erfc(T(4.0))   ≈ T(1.541725790028002e-8) rtol=2*eps(T)
            @test erfc(T(5.0))   ≈ T(1.537459794428035e-12) rtol=2*eps(T)
            @test erfc(T(6.0))   ≈ T(2.1519736712498913e-17) rtol=2*eps(T)
            @test erfc(T(Inf))   ≈ T(0.0) rtol=2*eps(T)

            @test erfc(T(-0.25))   ≈ T(1.276326390168237) rtol=2*eps(T)
            @test erfc(T(-0.75))   ≈ T(1.7111556336535152) rtol=2*eps(T)
            @test erfc(T(-1.0))   ≈ T(1.8427007929497148) rtol=2*eps(T)
            @test erfc(T(-1.5))   ≈ T(1.9661051464753108) rtol=2*eps(T)
            @test erfc(T(-2.5))   ≈ T(1.999593047982555) rtol=2*eps(T)
            @test erfc(T(-3.5))   ≈ T(1.9999992569016276) rtol=2*eps(T)
            @test erfc(T(-4.5))   ≈ T(1.999999999803384) rtol=2*eps(T)
            @test erfc(T(-6.0))   ≈ T(2) rtol=2*eps(T)

            @test isnan(erfc(T(NaN)))

            @test @inferred(erfcx(T(1))) isa T
            @test erfcx(T(1)) ≈ T(0.42758357615580700442) rtol=2*eps(T)

            @test @inferred(erfi(T(1))) isa T
            @test erfi(T(1)) ≈ T(1.6504257587975428760) rtol=2*eps(T)

            @test @inferred(dawson(T(1))) isa T
            @test dawson(T(1)) ≈ T(0.53807950691276841914) rtol=2*eps(T)

            @test @inferred(logerfc(T(1))) isa T
            @test logerfc(T(-100)) ≈ T(0.6931471805599453) rtol=2*eps(T)
            @test logerfc(T(1000)) ≈ T(-1.0000074801207219e6) rtol=2*eps(T)
            @test logerfc(T(10000)) ≈ T(log(erfc(BigFloat(10000, precision=100)))) rtol=2*eps(T)

            @test @inferred(logerfcx(T(1))) isa T
            @test logerfcx(T(1)) ≈ T(-0.849605509933248248576017509499) rtol=2eps(T)
            @test logerfcx(T(-1)) ≈ T(1.61123231767807049464268192445) rtol=2eps(T)
            @test logerfcx(T(-100)) ≈ T(10000.6931471805599453094172321) rtol=2eps(T)
            @test logerfcx(T(100)) ≈ T(-5.17758512266433257046678208395) rtol=2eps(T)
            @test logerfcx(T(-1000)) ≈ T(1.00000069314718055994530941723e6) rtol=2eps(T)
            @test logerfcx(T(1000)) ≈ T(-7.48012072190621214066734919080) rtol=2eps(T)

            @test @inferred(erfinv(T(1))) isa T
            @test erfinv(T(0.84270079294971486934)) ≈ 1 rtol=2*eps(T)

            @test @inferred(erfcinv(T(1))) isa T
            @test erfcinv(T(0.15729920705028513066)) ≈ 1 rtol=2*eps(T)
        end

        @test logerfc(1000) ≈ -1.0000074801207219e6 rtol=2*eps(Float32)
        @test logerfc(4_000_000_000) ≈ logerfc(4.0e9) rtol=2*eps()
        @test logerfcx(-4_000_000_000) ≈ logerfcx(-4.0e9) rtol=2*eps()
        @test erfinv(Integer(0)) == 0 == erfinv(0//1)
        @test erfcinv(Integer(1)) == 0 == erfcinv(1//1)
    end

    @testset "BigFloat arguments" begin
        @test erf(BigFloat(1))  ≈ 0.84270079294971486934 rtol=2*eps()

        @test erfc(BigFloat(1)) ≈ 0.15729920705028513066 rtol=2*eps()

        @test erfcx(BigFloat(1))        ≈ 0.42758357615580700442    rtol=2*eps()
        @test erfcx(BigFloat(2e9))      ≈ 2.820947917738782e-10     rtol=2*eps()
        @test erfcx(BigFloat(1.8))      ≈ erfcx(1.8)                rtol=4*eps()
        @test erfcx(BigFloat(1.8e8))    ≈ erfcx(1.8e8)              rtol=4*eps()
        @test erfcx(BigFloat(1.8e88))   ≈ erfcx(1.8e88)             rtol=4*eps()
        @test isnan(erfcx(BigFloat(NaN)))
        @test erfcx(BigFloat(Inf)) == 0
        @test erfcx(BigFloat(-Inf)) == Inf

        # accuracy at full working precision on both sides of the switch to the continued fraction,
        # including inputs whose square is inexact; reference: exp(x^2) times MPFR's erfc at 2048 bits,
        # with x small enough that exp(x^2) fits MPFR's exponent range on all platforms
        for p in (64, 256, 1000), s in (-5.5, 0, 0.3, 3.1, 15.7, 16.4, 31.6, 33.0, 300)
            setprecision(BigFloat, p) do
                x = BigFloat(s) * (1 + BigFloat(π)/97)
                ref = setprecision(BigFloat, 2048) do
                    exp(x^2) * ErrorFunctions._mpfr_erfc(x)
                end
                @test erfcx(x) ≈ ref rtol=eps(BigFloat)
            end
        end

        # issues #363, #583: no overflow with the MPFR exponent range used when `long` is 32 bits;
        # reference values are exp(x^2)*erfc(x) computed at 2048 bits with a 64-bit `long`
        let emin = Base.MPFR.get_emin(), emax = Base.MPFR.get_emax()
            xs = big.([27000, 27282, 27500, 32768])
            refs = [
                big"2.0895910487436851190962441350692837435035204639386583657814095192737412056400088370053056640484839857e-5",
                big"2.0679920209982892675176169426598779796080888413198455239834977037701622702684590076938728744623094733e-5",
                big"2.0515984842717759316730701109464863158861240425821978022592057211242131964902495893703221407930065967e-5",
                big"1.7217699685212250962970925651941876580317199957750364324250844143205014985547241350424918402890273905e-5",
            ]
            vals = try
                Base.MPFR.set_emin!(1 - 2^30)
                Base.MPFR.set_emax!(2^30 - 1)
                erfcx.(xs)
            finally
                Base.MPFR.set_emin!(emin)
                Base.MPFR.set_emax!(emax)
            end
            @test vals ≈ refs rtol=eps(BigFloat)
        end

        @test erfi(BigFloat(1)) ≈ 1.6504257587975428760 rtol=2*eps()
        @test dawson(BigFloat(1)) ≈ 0.53807950691276841914 rtol=2*eps()
        # On both sides of the switch from the power series to the continued fraction. The
        # references are power series that share no code with the package.
        for p in (64, 256, 1000), s in (-5.5, 1e-30, 0.3, 3.1, 7.2, 8.4, 15.7, 16.4, 31.6, 33.0)
            setprecision(BigFloat, p) do
                x = BigFloat(s) * (1 + BigFloat(π)/97)
                ref = setprecision(() -> dawson_series(x), BigFloat, 2048)
                @test dawson(x) ≈ ref rtol=eps(BigFloat)
                ref = setprecision(() -> erfi_series(x), BigFloat, 2048)
                @test erfi(x) ≈ ref rtol=eps(BigFloat)
            end
        end
        @test dawson(big(1e10)) ≈ 5.00000000000000000025e-11 rtol=2*eps()
        @test dawson(nextfloat(big(0.0))) == nextfloat(big(0.0))    # x² underflows
        @test isnan(dawson(BigFloat(NaN)))
        @test isnan(erfi(BigFloat(NaN)))
        @test dawson(BigFloat(Inf)) == 0
        @test erfi(BigFloat(-Inf)) == -Inf

        @test logerfc(BigFloat(1000, precision=100)) ≈ -1.0000074801207219e6 rtol=2*eps(Float64)
        @test isnan(logerfc(BigFloat(NaN)))
        for x in (big"1e-40", big"-1e-40")   # two terms of the Taylor series
            y = -2x / sqrt(big(π)) - 2x^2 / big(π)
            @test logerfc(x) ≈ y rtol=4*eps(BigFloat)
            @test logerfcx(x) ≈ y + x^2 rtol=4*eps(BigFloat)
        end

        for y in (big"1e-1000", big"1e-60", big"0.1", big"0.5", big"1.0", 1+big"1e-50", big"1.2", 2-big"1e-50")
            @test erfc(erfcinv(y)) ≈ y
        end
        for y in (big"1e-1000", big"1e-60", big"0.1", big"0.5", 1-big"1e-50")
            @test erf(erfinv(y)) ≈ y
            @test erf(erfinv(-y)) ≈ -y
        end
        @test erfcinv(big(0)) == -erfcinv(big(2)) == erfinv(big(1)) == -erfinv(big(-1)) == Inf
        for x in (1+big"1e-3", -1-big"1e-3")
            @test_throws DomainError erfinv(x)
            @test_throws DomainError erfcinv(1-x)
        end
    end

    @testset "Other float types" begin
        struct NotAFloat <: AbstractFloat end

        @test_throws MethodError erf(NotAFloat())
        @test_throws MethodError erfc(NotAFloat())
        @test_throws MethodError erfcx(NotAFloat())
        @test_throws MethodError erfi(NotAFloat())
        @test_throws MethodError dawson(NotAFloat())
        @test_throws MethodError erfinv(NotAFloat())
        @test_throws MethodError erfcinv(NotAFloat())
    end

    @testset "inverse" begin
        for elty in [Float32,Float64]
            for x in exp10.(range(-200, stop=-0.01, length=50))
                @test isapprox(erf(erfinv(x)), x, atol=1e-12*x)
                @test isapprox(erf(erfinv(-x)), -x, atol=1e-12*x)
                @test isapprox(erfc(erfcinv(2*x)), 2*x, atol=1e-12*x)
                if x > 1e-20
                    xf = Float32(x)
                    @test isapprox(erf(erfinv(xf)), xf, atol=1e-5*xf)
                    @test isapprox(erf(erfinv(-xf)), -xf, atol=1e-5*xf)
                    @test isapprox(erfc(erfcinv(2xf)), 2xf, atol=1e-5*xf)
                end
            end
            @test erfinv(one(elty))  == Inf
            @test erfinv(-one(elty)) == -Inf
            @test_throws DomainError erfinv(convert(elty,2.0))

            @test erfcinv(zero(elty)) == Inf
            @test_throws DomainError erfcinv(-one(elty))
        end

        @test erfinv(one(Int))  == erfinv(1.0)
        @test erfcinv(one(Int)) == erfcinv(1.0)

        @test isnan(erfinv(NaN))
        @test isnan(erfcinv(NaN))
        @test isequal(erfinv(-0.0), -0.0)
        @test erfinv(nextfloat(0.0)) === nextfloat(0.0)
        @test erfcinv(-0.0) === Inf
        @test erfcinv(2.0) === -Inf
        @test erfcinv(1.0) === 0.0
        @test 26 < erfcinv(nextfloat(0.0)) < 28
        for y in (prevfloat(0.0), nextfloat(2.0), Inf, -Inf)
            @test_throws "`y` must be in the interval [0, 2]" erfcinv(y)
        end
    end

    @testset "Float16 inverse" begin
        # Count representable steps rather than use a relative tolerance near zero.
        ulpdist(x::Float16, y::Float16) = x == y ? 0 :
            abs(Int(reinterpret(UInt16, x)) - Int(reinterpret(UInt16, y)))
        values = reinterpret.(Float16, 0x0000:0xffff)
        xs = filter(x -> abs(x) <= 1, values)
        ys = filter(y -> 0 <= y <= 2, values)
        @test maximum(x -> ulpdist(erfinv(x), Float16(erfinv(Float64(x)))), xs) <= 1
        @test all(x -> isequal(erfinv(-x), -erfinv(x)), xs)
        @test maximum(y -> ulpdist(erfcinv(y), Float16(erfcinv(Float64(y)))), ys) <= 1

        @test isequal(erfinv(Float16(0)), Float16(0))
        @test isequal(erfinv(-Float16(0)), -Float16(0))
        @test isequal(erfcinv(Float16(1)), Float16(0))
        @test isequal(erfcinv(-Float16(0)), Inf16)
        @test isnan(erfinv(Float16(NaN)))
        @test isnan(erfcinv(Float16(NaN)))
        for x in (nextfloat(Float16(1)), -nextfloat(Float16(1)))
            @test_throws DomainError erfinv(x)
        end
        for y in (-nextfloat(Float16(0)), nextfloat(Float16(2)))
            @test_throws DomainError erfcinv(y)
        end
    end

    @testset "two args version" begin
        @test erf(10, 11) ≈ 2.08848758232167861905709161e-45
        @test erf(11, 10) ≈ -2.08848758232167861905709161e-45
        @test erf(-11, -10) ≈ 2.08848758232167861905709161e-45
        @test erf(-1, 1) ≈ 1.68540158589942973868244127017
        @test erf(1e-30, 2e-30) ≈ 1.12837916709551257389615890312e-30
        @test isnan(erf(NaN, 0))
        @test isnan(erf(0, NaN))
        @test isnan(erf(NaN, NaN))

        @test logerf(-5, 35) ≈ 0.693147180559176579520017808560
        @test logerf(30, 35) ≈ -903.974117110643878079600243618
        @test logerf(-35, -30) ≈ -903.974117110643878079600243618
        @test logerf(10, Inf) ≈ -102.879889024844888574804787140
        @test logerf(-Inf, Inf) ≈ 0.693147180559945309417232121458
        @test logerf(Inf, Inf) == -Inf
        @test logerf(-Inf, -Inf) == -Inf
        @test logerf(-Inf, Inf) ≈ log(2)
        @test logerf(-1e-6, 1e-6) ≈ -13.0015811397694169056785314498
        @test isnan(logerf(NaN, 0))
        @test isnan(logerf(0, NaN))
        @test isnan(logerf(NaN, NaN))
        @test logerf(-1e-30, 1e-30) ≈ -68.2636233716261799887769930733
        @test logerf(1e-30, 2e-30) ≈ -68.9567705521861252981942251947
        @test logerf(-2e-30, -1e-30) ≈ -68.9567705521861252981942251947
        @test_throws DomainError logerf(2, 1)
    end
end
