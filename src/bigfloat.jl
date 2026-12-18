for (f, mpfrf) in ((:_erf, :mpfr_erf), (:_erfc, :mpfr_erfc))
    @eval function $f(x::BigFloat)
        z = BigFloat()
        ccall(($(QuoteNode(mpfrf)), Base.MPFR.libmpfr), Int32,
              (Ref{BigFloat}, Ref{BigFloat}, Int32), z, x, ROUNDING_MODE[])
        return z
    end
end

# MPFR has no erfcx; small x uses exp(x^2)*erfc(x) and large x the asymptotic series
# DLMF 7.12.1.
function _erfcx(x::BigFloat)
    isnan(x) && return BigFloat(NaN)
    isinf(x) && return x > 0 ? BigFloat(0) : BigFloat(Inf)
    p = precision(BigFloat)
    # The asymptotic series reaches precision `p` once x^2 exceeds about (p + 2)*log(2).
    # Switching to it at x^2 = p + 16 keeps exp(x^2) far from MPFR's exponent limits,
    # including the ±2^30 range used when `long` is 32 bits.
    if x <= sqrt(p + 16)
        # The relative rounding error in x^2 is multiplied by x^2 in exp(x^2);
        # guard bits cover that loss. For x < -2^64, exp(x^2) overflows anyway.
        guard = 8 + 2 * (iszero(x) ? 0 : clamp(exponent(x), 0, 64))
        y = setprecision(BigFloat, p + guard) do
            exp(x^2) * erfc(x)
        end
        return BigFloat(y; precision = p)
    else
        # The terms decrease while 2k+1 < 2x^2, and the smallest one is about
        # sqrt(2)*exp(-x^2) < 2^-(p+1) since x^2 > p + 16.
        ϵ = eps(BigFloat)/4
        v = 1/(2*x*x)
        k = 1
        s = w = -k*v
        while abs(w) > ϵ
            k += 2
            w *= -k*v
            s += w
        end
        return (1+s)/(x*sqrtπ)
    end
end
