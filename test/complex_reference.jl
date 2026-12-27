# High-precision references for the functions of complex argument.
#
# Everything derives from the Faddeeva function w(z) = exp(-z²)·erfc(-iz). For |z| < 30,
# erfc(-iz) = 1 - erf(-iz) uses the power series of erf (DLMF 7.6.1). The terms reach
# about exp(|z|²) and exp(-z²) about exp(|z|²) too, so the working precision carries
# 2|z|²·log2(e) extra bits to cover both cancellations. For |z| ≥ 30 and Im z ≥ 0,
# w(z) uses the asymptotic series (i/(√π z))·Σ (2k-1)!!/(2z²)^k (DLMF 7.12.1), truncated
# once its terms fall below 2^-(p+8) or stop decreasing; the error of the latter is of
# order exp(-|z|²) ≤ 2^-1298, far below the smallest |Re w| or |Im w| that a Float64
# result can resolve. For Im z < 0, w(z) = 2exp(-z²) - w(-z).

const BIG_R = 30

function erf_series(z::Complex{BigFloat})
    z2 = z * z
    t = s = z
    ϵ = eps(BigFloat)
    n = 0
    while true
        n += 1
        t *= -z2 / n
        u = t / (2n + 1)
        s += u
        n > abs2(z) && abs(u) <= ϵ * abs(s) && break
    end
    return 2 / sqrt(BigFloat(π)) * s
end

# For real x, without cancellation as all terms have the same sign
erfi_series(x::BigFloat) = imag(erf_series(im * x))
dawson_series(x::BigFloat) = sqrt(BigFloat(π)) / 2 * exp(-x^2) * erfi_series(x)

function w_asymptotic(z::Complex{BigFloat})
    v = 1 / (2 * z * z)
    t = s = one(z)
    ϵ = eps(BigFloat) / 256
    k = 0
    # The terms decrease while 2k - 1 < 2|z|²; stopping at the smallest one leaves an error
    # of order exp(-|z|²) when the working precision asks for more.
    while 2k + 1 < 2 * abs2(z)
        k += 1
        t *= (2k - 1) * v
        s += t
        abs(t) <= ϵ * abs(s) && break
    end
    return im * s / (sqrt(BigFloat(π)) * z)
end

# w(z) with relative error below 2^-p, for z given exactly (as a Complex{Float64} or
# narrower).
function w_big(z::Complex, p::Integer)
    r2 = abs2(ComplexF64(z))
    if r2 < BIG_R^2
        P = p + 64 + ceil(Int, 2 * r2 * log2(ℯ))
        return setprecision(BigFloat, P) do
            zb = Complex{BigFloat}(z)
            exp(-zb * zb) * (1 - erf_series(-im * zb))
        end
    end
    return setprecision(BigFloat, p + 64) do
        zb = Complex{BigFloat}(z)
        imag(zb) >= 0 ? w_asymptotic(zb) : 2 * exp(-zb * zb) - w_asymptotic(-zb)
    end
end

# References with relative error below 2^-p, each formed from w at enough extra precision
# to cover the cancellations in the formula. `z` is exact in Float64.
function ref_complex(f, z::Complex, p::Integer = 160)
    r2 = abs2(ComplexF64(z))
    if f === erf && r2 < BIG_R^2
        P = p + 64 + ceil(Int, 2 * r2 * log2(ℯ))
        return setprecision(() -> erf_series(Complex{BigFloat}(z)), BigFloat, P)
    end
    g = ceil(Int, 2 * r2 * log2(ℯ)) + 64       # exp(±z²) and cancellation against 1
    setprecision(BigFloat, p + g) do
        zb = Complex{BigFloat}(z)
        if f === faddeeva
            w_big(z, p + g)
        elseif f === erfcx
            w_big(im * z, p + g)
        elseif f === erfc
            exp(-zb * zb) * w_big(im * z, p + g)
        elseif f === erf
            1 - exp(-zb * zb) * w_big(im * z, p + g)
        elseif f === erfi
            -im * (1 - exp(zb * zb) * w_big(-z, p + g))       # erfi(z) = -i·erf(iz)
        elseif f === dawson
            im * sqrt(BigFloat(π)) / 2 * (exp(-zb * zb) - w_big(z, p + g))
        else
            error("no reference for $f")
        end
    end
end
