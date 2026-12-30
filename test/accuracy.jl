# Error bounds, in units of the last place (ulp) of the correctly rounded result.
#
# Float32 inputs are scanned over their bit patterns: every pattern when the environment
# variable ERRORFUNCTIONS_EXHAUSTIVE is "true", otherwise every 4099th. The bounds are the
# maxima of the exhaustive scan, rounded up. References are the Float64 results of OpenLibm
# and OpenSpecFun, and for the inverses the Float64 methods of this package (tested against
# BigFloat below); their errors are negligible at Float32 precision.
#
# Float64 inputs are sampled and compared with BigFloat; the bounds have some margin over
# the largest error seen in 10^6 samples.

using OpenLibm_jll: libopenlibm
using OpenSpecFun_jll: libopenspecfun

ref_erf(x::Float64) = ccall((:erf, libopenlibm), Float64, (Float64,), x)
ref_erfc(x::Float64) = ccall((:erfc, libopenlibm), Float64, (Float64,), x)
ref_erfcx(x::Float64) = ccall((:Faddeeva_erfcx_re, libopenspecfun), Float64, (Float64,), x)
ref_erfi(x::Float64) = ccall((:Faddeeva_erfi_re, libopenspecfun), Float64, (Float64,), x)
ref_dawson(x::Float64) = ccall((:Faddeeva_Dawson_re, libopenspecfun), Float64, (Float64,), x)
ref_logerfc(x::Float64) = x < 0.5 ? log1p(-ref_erf(x)) : log(ref_erfcx(x)) - x^2
ref_logerfcx(x::Float64) = x < 0.5 ? x^2 + log1p(-ref_erf(x)) : log(ref_erfcx(x))

const EXHAUSTIVE = get(ENV, "ERRORFUNCTIONS_EXHAUSTIVE", "false") == "true"

# Error of `y` in ulps of the correctly rounded value of `ref`, in the precision of `y`.
function ulps(y::AbstractFloat, ref::Real)
    T = typeof(y)
    isnan(ref) && return isnan(y) ? 0.0 : Inf
    r = T(ref)
    isinf(r) && return y == r ? 0.0 : Inf
    return Float64(abs(big(y) - big(ref)) / eps(r))
end

# Largest error of `f` over the Float32 bit patterns `lo:step:hi`, and the input where it occurs.
function scan(f, ref, lo::UInt32, hi::UInt32; step)
    r = Int64(lo):Int64(step):Int64(hi)
    chunks = Iterators.partition(r, cld(length(r), max(1, Threads.nthreads() - 1)))
    tasks = map(chunks) do c
        Threads.@spawn begin
            m, at = 0.0, 0f0
            for b in c
                x = reinterpret(Float32, UInt32(b))
                e = ulps(f(x), ref(Float64(x)))
                if !(e <= m)
                    m, at = e, x
                end
            end
            (m, at)
        end
    end
    res = fetch.(tasks)
    return res[argmax(first.(res))]
end

@testset "Float32 accuracy" begin
    step = EXHAUSTIVE ? 1 : 4099
    pos = (0x00000000, 0x7f800000)    # +0.0 through +Inf
    neg = (0x80000000, 0xff800000)    # -0.0 through -Inf
    for (f, ref, bpos, bneg) in ((erf, ref_erf, 0.75, 0.75),
                                 (erfc, ref_erfc, 0.76, 0.76),
                                 (erfcx, ref_erfcx, 1.55, 1.95),
                                 (erfi, ref_erfi, 0.85, 0.85),
                                 (dawson, ref_dawson, 0.8, 0.8),
                                 (logerfc, ref_logerfc, 2.62, 1.65),
                                 (logerfcx, ref_logerfcx, 4.4, 1.6))
        @testset "$f" begin
            mpos, xpos = scan(f, ref, pos...; step)
            mneg, xneg = scan(f, ref, neg...; step)
            @test mpos <= bpos
            @test mneg <= bneg
            mpos <= bpos && mneg <= bneg ||
                @info "$f(::Float32): largest errors" mpos xpos mneg xneg
        end
    end
    one32, two32 = reinterpret(UInt32, 1.0f0), reinterpret(UInt32, 2.0f0)
    for (f, lo, hi, bound) in ((erfinv, 0x00000000, one32, 1.18),
                               (erfinv, 0x80000000, 0x80000000 | one32, 1.18),
                               (erfcinv, 0x00000000, two32, 1.24))
        @testset "$f" begin
            m, x = scan(f, f, lo, hi; step)
            @test m <= bound
            m <= bound || @info "$f(::Float32): largest error" m x
        end
    end
end

@testset "Float16 accuracy" begin
    xs = filter(!isnan, reinterpret.(Float16, 0x0000:0xffff))
    for (f, ref) in ((erf, ref_erf), (erfc, ref_erfc), (erfcx, ref_erfcx), (erfi, ref_erfi),
                     (dawson, ref_dawson))
        @test maximum(x -> ulps(f(x), ref(Float64(x))), xs) <= 1
    end
end

@testset "Float64 accuracy" begin
    rng = Xoshiro(20261217)
    n = EXHAUSTIVE ? 10^6 : 2 * 10^4
    xs = [[30 * (2rand(rng) - 1) for _ in 1:n];
          [copysign(exp2(-60 * rand(rng)), randn(rng)) for _ in 1:n ÷ 5]]
    bigref(f) = x -> setprecision(() -> f(big(x)), BigFloat, 160)
    for (f, bpos, bneg) in ((erf, 0.85, 0.85), (erfc, 0.95, 0.8), (erfcx, 1.5, 2.0),
                            (erfi, 0.85, 0.85), (dawson, 0.8, 0.8),
                            (logerfc, 2.7, 1.8), (logerfcx, 4.2, 1.8))
        @testset "$f" begin
            fref = bigref(f)
            @test maximum(x -> ulps(f(x), fref(x)), filter(>=(0), xs)) <= bpos
            @test maximum(x -> ulps(f(x), fref(x)), filter(<(0), xs)) <= bneg
        end
    end
    # Inverses: uniform arguments, plus arguments spread logarithmically toward the poles
    # (through the subnormal range for erfcinv)
    ys = [[2rand(rng) - 1 for _ in 1:n];
          [copysign(1 - exp2(-53 * rand(rng)), randn(rng)) for _ in 1:n ÷ 5]]
    zs = [[2rand(rng) for _ in 1:n];
          [exp2(-1074 * rand(rng)) for _ in 1:n ÷ 5];
          [2 - exp2(-53 * rand(rng)) for _ in 1:n ÷ 5]]
    for (f, args, bound) in ((erfinv, ys, 1.3), (erfcinv, zs, 1.3))
        @testset "$f" begin
            fref = bigref(f)
            @test maximum(y -> ulps(f(y), fref(y)), args) <= bound
        end
    end
end

@testset "special values" begin
    for T in (Float16, Float32, Float64)
        @test isnan(erf(T(NaN)))
        @test isnan(erfc(T(NaN)))
        @test isnan(erfcx(T(NaN)))
        @test erf(T(Inf)) === one(T)
        @test erf(T(-Inf)) === -one(T)
        @test erfc(T(Inf)) === zero(T)
        @test erfc(T(-Inf)) === T(2)
        @test erfcx(T(Inf)) === zero(T)
        @test erfcx(T(-Inf)) === T(Inf)
        @test erf(zero(T)) === zero(T)
        @test erf(-zero(T)) === -zero(T)
        @test erfc(zero(T)) === one(T)
        @test erfcx(zero(T)) === one(T)
        @test erfcx(-zero(T)) === one(T)
        # erfcx(x) ~ 1/(x√π), without intermediate overflow or underflow
        for x in (sqrt(floatmax(T)), floatmax(T))     # the second result is subnormal
            @test ulps(erfcx(x), inv(big(x) * sqrt(big(π)))) <= 1
        end
        # 2exp(x²) overflows
        @test erfcx(-sqrt(floatmax(T))) === T(Inf)

        @test isnan(erfi(T(NaN)))
        @test isnan(dawson(T(NaN)))
        @test erfi(T(Inf)) === T(Inf)
        @test erfi(T(-Inf)) === T(-Inf)
        @test dawson(T(Inf)) === zero(T)
        @test dawson(T(-Inf)) === -zero(T)
        for z in (zero(T), -zero(T), nextfloat(zero(T)), -nextfloat(zero(T)))
            @test erfi(z) === z
            @test dawson(z) === z
        end
        # dawson(x) ~ 1/(2x), without intermediate overflow; the second result is subnormal
        for x in (sqrt(floatmax(T)), floatmax(T))
            @test ulps(dawson(x), inv(2 * big(x))) <= 1
            @test dawson(-x) === -dawson(x)
        end
        # erfi(x) ~ exp(x²)/(x√π) overflows between these arguments
        xo = T == Float16 ? (T(3.59), T(3.592)) : T == Float32 ? (9.56f0, 9.57f0) : (26.71, 26.72)
        @test isfinite(erfi(xo[1])) && erfi(xo[2]) === T(Inf) && erfi(-xo[2]) === T(-Inf)
    end
end

@testset "BigFloat inverses" begin
    # Error of x in ulps, from the residual divided by the derivative. Near y = 1 and 2 the
    # residual is formed from erfc of the side where it does not cancel.
    function inverse_ulps(f, y::BigFloat, x::BigFloat)
        p = precision(BigFloat)
        dx = setprecision(BigFloat, p + 64) do
            xb = BigFloat(x)
            r = f === erfinv ?
                (abs(y) > 0.5 ? erfc(abs(xb)) - (1 - abs(y)) : erf(xb) - y) :
                (y < 1 ? erfc(xb) - y : (2 - y) - erfc(-xb))
            abs(r) * exp(xb^2) * sqrt(big(π)) / 2
        end
        return Float64(dx / (iszero(x) ? eps(BigFloat) : eps(x)))
    end
    for p in (64, 128, 256, 1000)
        setprecision(BigFloat, p) do
            for y in (big"1e-1000", big"1e-60", 1e-10, 0.1, 0.5, 0.85, 1.0, 1.5, 1.9, 2 - exp2(big(2 - p)))
                @test inverse_ulps(erfcinv, BigFloat(y), erfcinv(BigFloat(y))) <= 0.5
            end
            for y in (big"1e-60", 0.25, 0.5, 0.75, 1 - exp2(big(1 - p)), -0.6)
                @test inverse_ulps(erfinv, BigFloat(y), erfinv(BigFloat(y))) <= 0.5
            end
        end
    end
    # Inputs for which a Newton iteration at the working precision alone, with no guard
    # bits, alternates between two points and never meets its stopping test
    setprecision(BigFloat, 128) do
        ys = Float32.(range(0, 2; length=201))[2:end-1]
        @test all(y -> inverse_ulps(erfcinv, big(y), erfcinv(big(y))) <= 0.5, ys)
        ys = Float32.(range(-1, 1; length=201))[2:end-1]
        @test all(y -> inverse_ulps(erfinv, big(y), erfinv(big(y))) <= 0.5, ys)
    end
end

# Around the points where the method changes, x² = p/12 for erfc and erfcx and
# x² = 0.8p + 16 for dawson, and for larger x
@testset "BigFloat large arguments at $p bits" for p in (64, 256, 1000)
    mpfr_erfc = ErrorFunctions._mpfr_erfc
    rng = Xoshiro(20261227)
    setprecision(BigFloat, p) do
        for c in (0.08, 0.09, 0.2, 0.5, 0.75, 0.9, 1.1, 2, 10), _ in 1:10
            x = BigFloat(sqrt((c + 0.1rand(rng)) * p + 16 * (c > 0.7)))
            refc, refx, refd = setprecision(BigFloat, p + 100) do
                c = mpfr_erfc(x)
                c, exp(x^2) * c, dawson_series(x)
            end
            @test abs(erfc(x) - refc) <= 0.501 * eps(BigFloat(refc))
            @test abs(erfcx(x) - refx) <= 0.501 * eps(BigFloat(refx))
            @test abs(dawson(x) - refd) <= 0.501 * eps(BigFloat(refd))
        end
    end
end

@testset "BigFloat rounding modes" begin
    x = big"9.3"
    for f in (erf, erfc)
        lo, near, hi = map((RoundDown, RoundNearest, RoundUp)) do r
            setrounding(() -> f(x), BigFloat, r)
        end
        @test hi == nextfloat(lo)
        @test near in (lo, hi)
    end
end
