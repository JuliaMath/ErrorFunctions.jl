const CFUNS = (erf, erfc, erfcx, erfi, dawson, faddeeva)

@testset "complex reference values" begin
    # f(1+2i), to 20 digits; they agree with the references of complex_reference.jl
    vals = Dict(erf => -0.53664356577856503399 - 5.0491437034470346695im,
                erfc => 1.5366435657785650340 + 5.0491437034470346695im,
                erfcx => 0.14023958136627794370 - 0.22221344017989910261im,
                erfi => -0.011259006028815025076 + 1.0036063427256517509im,
                dawson => -13.388927316482919244 - 11.828715103889593303im,
                faddeeva => 0.21849261527489066692 + 0.09299780939260188228im)
    for T in (Float16, Float32, Float64), f in CFUNS
        z = Complex{T}(1, 2)
        @test @inferred(f(z)) isa Complex{T}
        @test f(z) ≈ vals[f] rtol = 2 * eps(T)
    end
    @test faddeeva(1.0) isa ComplexF64
    @test faddeeva(1.0f0) isa ComplexF32
    @test faddeeva(1) == faddeeva(1.0 + 0im)
    @test faddeeva(1.0) ≈ complex(exp(-1.0), 2 / sqrt(π) * dawson(1.0)) rtol = 2 * eps()
    # Near the lower diagonal both the phase and the difference of squares
    # can have large rounding errors even when exp(-z²) is of order one.
    for z in (1f9 - 1f9im, complex(1f4, -prevfloat(1f4)), complex(1e10 + 1, -1e10 - 1))
        @test faddeeva(z) ≈ w_big(z, 160) rtol = 8 * eps(real(typeof(z)))
    end
    @test faddeeva(missing) === missing
end

@testset "complex symmetries" begin
    rng = Xoshiro(1)
    for _ in 1:200
        z = complex(randn(rng), randn(rng)) * exp2(4 * randn(rng))
        for f in (erf, erfi, dawson)
            @test f(-z) == -f(z)
        end
        for f in (erf, erfc, erfcx, erfi, dawson)
            @test f(conj(z)) == conj(f(z))
        end
        @test faddeeva(-conj(z)) == conj(faddeeva(z))
        @test faddeeva(z) == erfcx(-im * z)
    end
end

@testset "complex special values" begin
    vals = (0.0, -0.0, 1e-300, -1e-300, 1.0, -1.0, 30.0, -30.0, 1e300, -1e300,
            Inf, -Inf, NaN)
    for f in CFUNS, x in vals, y in vals
        @test f(complex(x, y)) isa ComplexF64
    end
    for z in (0.0 + 0.0im, -0.0 + 0.0im, 0.0 - 0.0im, -0.0 - 0.0im)
        @test isequal(erf(z), z)
        @test isequal(erfi(z), z)
        @test isequal(dawson(z), z)
        @test erfc(z) == 1
        @test erfcx(z) == 1
        @test faddeeva(z) == 1
    end
    @test faddeeva(complex(Inf, 0.0)) == 0
    @test faddeeva(complex(0.0, Inf)) == 0
    @test faddeeva(complex(1.0, Inf)) == 0
    @test faddeeva(complex(-Inf, -1.0)) == 0
    @test erf(complex(Inf, 1.0)) == 1
    @test erf(complex(-Inf, 1.0)) == -1
    @test erfc(complex(Inf, 1.0)) == 0
    @test erfc(complex(-Inf, 1.0)) == 2
    @test dawson(complex(Inf, 1.0)) == 0
    @test all(isnan, reim(erf(complex(NaN, 1.0))))
    @test all(isnan, reim(faddeeva(complex(1.0, NaN))))
    # finite results next to overflowing exp(-z²), and finite components of results whose
    # other component overflows
    @test isfinite(erf(complex(23.478864454059085, -35.54987472900062)))
    @test isfinite(erfi(complex(28.581630726984724, 10.326627210609995)))
    @test isfinite(imag(erfi(complex(26.93519314273081, 5.0104695284060895e-14))))
    @test isfinite(real(erf(complex(1e-300, 30.0))))
    # √π/2·exp(-z²) is finite here, but exp(-z²) is not
    for z in (complex(0.15945314849467346, 26.64857017444165), complex(0.0, 26.643),
              complex(0.21804777f0, 9.432931f0), complex(0.0f0, 9.423f0))
        ref = oftype(z, ref_complex(dawson, z))
        @test all(reim(dawson(z)) .≈ reim(ref))
    end
end

# Normwise error in units of eps(T), relative to max(|ref|, floatmin(T)); 0 if both
# overflow.
function normwise(fz::Complex{T}, ref::Complex) where {T}
    nr = abs(ref)
    isinf(T(nr)) && return isinf(abs(fz)) ? 0.0 : Inf
    return Float64(abs(fz - ref) / max(nr, floatmin(T))) / eps(T)
end

# f'(z), given w = f(z)
function derivative(f, z::Complex{T}, w::Complex{T}) where {T}
    k = 2 / sqrt(T(π))
    return f === erf ? k * exp(-z^2) :
           f === erfc ? -k * exp(-z^2) :
           f === erfcx ? 2z * w - k :
           f === erfi ? k * exp(z^2) :
           f === dawson ? 1 - 2z * w :
           im * k - 2z * w
end

# Condition number |z f'(z)/f(z)|
function condition(f, z::Complex, ref::Complex{T}) where {T}
    setprecision(BigFloat, 256) do
        zt = Complex{T}(z)
        Float64(abs(zt * derivative(f, zt, ref) / ref))
    end
end

# Normwise error relative to the limit (3 + κ) eps for a backward stable algorithm: κ allows
# for a change of z by eps·|z|, and 3 for rounding errors in the result.
stability(f, z, ref) = normwise(f(z), ref) / (3 + condition(f, z, ref))

# Zeros of f, up to the rounding of z
function complex_zeros(f, rng, ::Type{T}, n) where {T}
    zs = Complex{T}[]
    while length(zs) < n
        z = complex(10rand(rng) - 5, 10rand(rng) - 5)
        for _ in 1:12                                        # Newton's method
            w = f(z)
            z -= w / derivative(f, z, w)
        end
        # A small f(z) is not enough: erfc also decays towards +∞
        w = f(z)
        isfinite(z) && 0.01 < abs(z) < 7 && abs(w / derivative(f, z, w)) < 1e-8 &&
            push!(zs, z)
    end
    return zs
end

function complex_samples(rng, n)
    zs = ComplexF64[]
    for _ in 1:n
        k = rand(rng, 1:6)
        u = 12 * (2rand(rng) - 1)                            # along an axis
        v = copysign(exp10(-20 + 20rand(rng)), randn(rng))   # close to it
        z = k <= 2 ? exp10(-6 + 7.6 * rand(rng)) * cis(2π * rand(rng)) :
            k == 3 ? complex(u, 12 * (2rand(rng) - 1)) :
            k == 4 ? complex(u, v) :
            k == 5 ? complex(v, u) :
                     complex(40 * (2rand(rng) - 1), 40 * (2rand(rng) - 1))
        push!(zs, z)
    end
    return zs
end

# Before Julia 1.11, `setprecision(f, BigFloat, p)` sets a global precision, so the
# references are computed on one task.
function complex_refs(zs)
    refs = Matrix{Complex{BigFloat}}(undef, length(zs), length(CFUNS))
    ntasks = VERSION >= v"1.11" ? max(1, Threads.nthreads() - 1) : 1
    chunks = Iterators.partition(eachindex(zs), cld(length(zs), ntasks))
    tasks = map(chunks) do c
        Threads.@spawn for i in c, (j, f) in enumerate(CFUNS)
            refs[i, j] = ref_complex(f, zs[i])
        end
    end
    foreach(wait, tasks)
    return refs
end

@testset "complex accuracy" begin
    # Backward stability, over the plane and at the zeros of f
    rng = Xoshiro(20261218)
    n = EXHAUSTIVE ? 20_000 : 600
    for T in (Float64, Float32)
        zs = Complex{T}.(complex_samples(rng, n))
        refs = complex_refs(zs)
        for (j, f) in enumerate(CFUNS)
            @test maximum(i -> stability(f, zs[i], refs[i, j]), eachindex(zs)) <= 1
        end
    end
    for f in CFUNS
        zs = complex_zeros(f, rng, Float64, n ÷ 4)
        @test maximum(z -> stability(f, z, ref_complex(f, z)), zs) <= 1
        # The ComplexF64 results are accurate enough as references for ComplexF32
        zs = [complex_zeros(f, rng, Float32, 1000);
              [ComplexF32(a * (2rand(rng) - 1), a * (2rand(rng) - 1))
               for a in (2.5, 7) for _ in 1:10^5]]
        @test maximum(z -> stability(f, z, f(ComplexF64(z))), zs) <= 1
    end
    # The trapezoidal sum and its pole correction partly cancel here
    z = complex(0.03081213544972119, 0.8758249173110998)
    @test normwise(erfc(z), ref_complex(erfc, z)) <= 2
    # Float32 kernels for sin and cos, absolute error
    @test all(range(-1000.0f0, 1000.0f0, length = 10^5)) do x
        maximum(abs, ErrorFunctions._sincos(x) .- sincos(Float64(x))) <= eps(Float32)
    end
    @test all(range(-1.0f0, 1.0f0, length = 10^5)) do x
        maximum(abs, ErrorFunctions._sincospi(x) .- sincospi(Float64(x))) <= eps(Float32)
    end
    # Near the axes, the smaller component is accurate too, which stability does not imply.
    # (Near the imaginary axis, Re erfc(z) = 1 - Re erf(z) can cancel, so erfc is omitted.)
    near_real = [complex(copysign(exp10(-3 + 4.5rand(rng)), randn(rng)),
                         exp10(-25 + 24rand(rng))) for _ in 1:n÷2]
    near_imag = [complex(exp10(-25 + 24.7rand(rng)),
                         copysign(exp10(-1 + 2rand(rng)), randn(rng))) for _ in 1:n÷2]
    # Float32 results overflow or underflow for |z| > 9
    f32(zs) = ComplexF32.(filter(z -> abs(z) < 9, zs))
    real_fs = (erf, erfc, erfcx, erfi, faddeeva)
    # The limit is higher for near_imag, which has points next to zeros of one component
    for (zs, fs, limit) in ((near_real, real_fs, 10), (near_imag, (erf,), 15),
                            (f32(near_real), real_fs, 10), (f32(near_imag), (erf,), 15))
        refs = complex_refs(zs)
        for f in fs
            j = findfirst(==(f), CFUNS)
            m = maximum(eachindex(zs)) do i
                fz = f(zs[i])
                max(ulps(real(fz), real(refs[i, j])), ulps(imag(fz), imag(refs[i, j])))
            end
            @test m <= limit
        end
    end
    # Where the power series and the trapezoidal sums meet, the terms of both cancel. Float32
    # shows the same errors as Float64, and allows many samples.
    for (f, a, b) in ((faddeeva, 0.4, 1.4), (erfcx, 0.2, 0.7), (erfi, 1.1, 1.55))
        m = maximum(1:10^5) do _
            z = ComplexF32(copysign(a + (b - a) * rand(rng), randn(rng)),
                           exp10(-12 + 10rand(rng)))
            fz, ref = f(z), f(ComplexF64(z))
            max(ulps(real(fz), real(ref)), ulps(imag(fz), imag(ref)))
        end
        @test m <= 10
    end
    # Where these are nearly a real or imaginary multiple of exp(-z²), one component is tiny
    # for 2xy close to a multiple of π/2. It is accurate only if the phase 2xy is.
    for (f, s) in ((faddeeva, -1), (dawson, 1))
        zs = [complex(x, s * k * π / 4x) for x in range(0.6, 3, length = 40) for k in 1:12]
        filter!(z -> 8 < imag(z)^2 - real(z)^2 < 24, zs)
        m = maximum(zs) do z
            fz, ref = f(z), ref_complex(f, z)
            max(ulps(real(fz), real(ref)), ulps(imag(fz), imag(ref)))
        end
        @test m <= 15
    end
    # Im dawson(x + iy) ≈ y·(1 - 2x·dawson(x)) has a zero at |x| ≈ 0.924. Around it, the
    # error is bounded relative to y instead.
    zs = [near_real; [complex(copysign(0.3 + 2.7rand(rng), randn(rng)),
                              copysign(exp10(-25 + 24rand(rng)), randn(rng))) for _ in 1:n]]
    for zs in (zs, f32(zs))
        errs = map(zs) do z
            ref = ref_complex(dawson, z)
            fz = dawson(z)
            e = 0.8 < abs(real(z)) < 1.1 ?
                Float64(abs(imag(fz) - imag(ref)) / abs(imag(z))) / eps(real(typeof(z))) :
                ulps(imag(fz), imag(ref))
            max(ulps(real(fz), real(ref)), e)
        end
        @test maximum(errs) <= 15
    end
end

@testset "complex BigFloat special values" begin
    vals = (0.0, -0.0, 1e-300, -1e-300, 1.0, -1.0, 30.0, -30.0, 1e300, -1e300,
            Inf, -Inf, NaN)
    for f in CFUNS, x in vals, y in vals
        @test @inferred(f(Complex{BigFloat}(x, y))) isa Complex{BigFloat}
    end
    for x in (0.0, -0.0), y in (0.0, -0.0)
        z = Complex{BigFloat}(x, y)
        @test isequal(erf(z), z)
        @test isequal(erfi(z), z)
        @test isequal(dawson(z), z)
        @test erfc(z) == erfcx(z) == faddeeva(z) == 1
    end
    @test erf(Complex{BigFloat}(Inf, 1)) == 1
    @test erfc(Complex{BigFloat}(-Inf, 1)) == 2
    @test faddeeva(Complex{BigFloat}(1, Inf)) == 0
    @test all(isnan, reim(faddeeva(Complex{BigFloat}(1, NaN))))
    # On the axes, the results agree with the real methods
    x = big"1.7"
    @test erf(complex(x)) == erf(x)
    @test erfc(complex(x)) == erfc(x)
    @test erfcx(complex(x)) == erfcx(x)
    @test erfi(complex(x)) == erfi(x)
    @test dawson(complex(x)) == dawson(x)
    # exp(y²) overflows; the zero real part is kept
    @test isequal(dawson(complex(big"0.0", big"1e300")), complex(big"0.0", big"Inf"))
end

@testset "complex BigFloat symmetries" begin
    rng = Xoshiro(1)
    for _ in 1:50
        z = big(complex(randn(rng), randn(rng)) * exp2(4 * randn(rng)))
        for f in (erf, erfi, dawson)
            @test f(-z) == -f(z)
        end
        for f in (erf, erfc, erfcx, erfi, dawson)
            @test f(conj(z)) == conj(f(z))
        end
        @test faddeeva(-conj(z)) == conj(faddeeva(z))
    end
end

@testset "complex BigFloat accuracy at $p bits" for p in (64, 256, 1000)
    rng = Xoshiro(p)
    n = EXHAUSTIVE ? 2000 : 100
    setprecision(BigFloat, p) do
        zs = big.(complex_samples(rng, n))
        for f in CFUNS
            @test maximum(z -> normwise(f(z), ref_complex(f, z, p + 64)), zs) <= 1
        end
        # Next to a zero of f, the result is as accurate as the rounding of z allows
        for f in CFUNS
            for z in complex_zeros(f, rng, Float64, 5)
                zb = big(z)
                for _ in 1:6                                 # Newton's method
                    w = f(zb)
                    zb -= w / derivative(f, zb, w)
                end
                @test abs(f(zb)) < 1e4 * eps(BigFloat)
                @test stability(f, zb, ref_complex(f, zb, 2p + 128)) <= 1
            end
        end
    end
end

@testset "complex BigFloat large arguments" begin
    # w(z) = 2exp(-z²) - w(-z), with exp(-z²) = cis(2x²) for z = x - ix
    for x in (big"1e6" / 3, big"1e18" / 3)
        ref = setprecision(() -> 2 * cis(2 * x^2) - w_asymptotic(complex(-x, x)),
                           BigFloat, 4000)
        @test normwise(faddeeva(complex(x, -x)), ref) <= 2
    end
    # exp(-z²) underflows
    x = big(2.0)^400
    @test faddeeva(complex(x, big"1.0")) ≈ im / (sqrt(big(π)) * x) rtol = 4eps(BigFloat)
    @test erf(complex(x, big"1.0")) == 1
    @test erfc(complex(x, big"1.0")) == 0
end
