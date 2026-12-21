include("complex_reference.jl")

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
end

# Normwise error in units of eps(T), relative to max(|ref|, floatmin(T)); 0 if both
# overflow.
function normwise(fz::Complex{T}, ref::Complex{BigFloat}) where {T}
    nr = abs(ref)
    isinf(T(nr)) && return isinf(abs(fz)) ? 0.0 : Inf
    return Float64(abs(Complex{BigFloat}(fz) - ref) / max(nr, floatmin(T))) / eps(T)
end

# Condition number |z f'(z)/f(z)|
function condition(f, z::Complex, ref::Complex{BigFloat})
    setprecision(BigFloat, 256) do
        zb = Complex{BigFloat}(z)
        k = 2 / sqrt(BigFloat(π))
        d = f === erf ? k * exp(-zb^2) :
            f === erfc ? -k * exp(-zb^2) :
            f === erfcx ? 2zb * ref - k :
            f === erfi ? k * exp(zb^2) :
            f === dawson ? 1 - 2zb * ref :
            2im / sqrt(BigFloat(π)) - 2zb * ref
        Float64(abs(zb * d / ref))
    end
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
    # Normwise relative error, allowing for the amplification of rounding errors by the
    # condition number of f near its zeros and where e^{±z²} and w cancel.
    rng = Xoshiro(20261218)
    n = EXHAUSTIVE ? 20_000 : 600
    for T in (Float64, Float32)
        zs = Complex{T}.(complex_samples(rng, n))
        refs = complex_refs(zs)
        for (j, f) in enumerate(CFUNS)
            worst = maximum(eachindex(zs)) do i
                normwise(f(zs[i]), refs[i, j]) / (5 + condition(f, zs[i], refs[i, j]) / 8)
            end
            @test worst <= 1
        end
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
    # Componentwise error near the axes, in ulps of each component. (Near the imaginary
    # axis, Re erfc(z) = 1 - Re erf(z) can cancel, so erfc is omitted there.)
    near_real = [complex(copysign(exp10(-3 + 4.5rand(rng)), randn(rng)),
                         exp10(-25 + 24rand(rng))) for _ in 1:n÷2]
    near_imag = [complex(exp10(-25 + 24.7rand(rng)),
                         copysign(exp10(-1 + 2rand(rng)), randn(rng))) for _ in 1:n÷2]
    # Float32 results overflow or underflow for |z| > 9
    f32(zs) = ComplexF32.(filter(z -> abs(z) < 9, zs))
    real_fs = (erf, erfc, erfcx, erfi, faddeeva)
    for (zs, fs) in ((near_real, real_fs), (near_imag, (erf,)),
                     (f32(near_real), real_fs), (f32(near_imag), (erf,)))
        refs = complex_refs(zs)
        for f in fs
            j = findfirst(==(f), CFUNS)
            m = maximum(eachindex(zs)) do i
                fz = f(zs[i])
                max(ulps(real(fz), real(refs[i, j])), ulps(imag(fz), imag(refs[i, j])))
            end
            @test m <= 15
        end
    end
    # Componentwise error where the power series and the trapezoidal sums meet. Both cancel
    # there, equally so for Float32 and Float64, and Float32 allows many samples.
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
