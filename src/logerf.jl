@doc raw"""
    logerfc(x)

Compute the natural logarithm of the complementary error function of ``x``, that is

```math
\operatorname{logerfc}(x) = \ln(\operatorname{erfc}(x))
\quad \text{for} \quad x \in \mathbb{R} \, .
```

This is the accurate version of ``\ln(\operatorname{erfc}(x))`` for large ``x`` and for ``x``
near 0.

External links: [Wikipedia](https://en.wikipedia.org/wiki/Error_function).

See also: [`erfcx(x)`](@ref erfcx).

# Extended help

## Implementation
``\ln(1 - \operatorname{erf}(x))`` for ``x < 1/2``, otherwise
``\ln(\operatorname{erfcx}(x)) - x^2``.
"""
function logerfc(x::Real)
    # near 0, erfc(x) and erfcx(x) are too close to 1 to take their logarithm
    if x < oftype(float(x), 0.5)
        return log1p(-erf(x))
    else
        return muladd(-x, x, log(erfcx(x)))
    end
end

@doc raw"""
    logerfcx(x)

Compute the natural logarithm of the scaled complementary error function of ``x``, that is

```math
\operatorname{logerfcx}(x) = \ln(\operatorname{erfcx}(x))
\quad \text{for} \quad x \in \mathbb{R} \, .
```

This is the accurate version of ``\ln(\operatorname{erfcx}(x))`` for large and negative ``x``,
and for ``x`` near 0.

External links: [Wikipedia](https://en.wikipedia.org/wiki/Error_function).

See also: [`erfcx(x)`](@ref erfcx).

# Extended help

## Implementation
``x^2 + \ln(1 - \operatorname{erf}(x))`` for ``x < 1/2``, otherwise
``\ln(\operatorname{erfcx}(x))``.
"""
function logerfcx(x::Real)
    if x < oftype(float(x), 0.5)  # see `logerfc`
        return muladd(x, x, log1p(-erf(x)))
    else
        return log(erfcx(x))
    end
end

@doc raw"""
    logerf(x, y)

Compute the natural logarithm of two-argument error function. This is an accurate version of
`log(erf(x, y))`, which works for large `x`, `y`.

External links: [Wikipedia](https://en.wikipedia.org/wiki/Error_function).

See also: [`erf(x,y)`](@ref erf).
"""
function logerf(a::Real, b::Real)
    if _le_invsqrt2(a) && _le_invsqrt2(b)
        return log(erf(a, b))
    elseif b > a > 0
        return logerfc(a) + log1mexp(logerfc(b) - logerfc(a))
    elseif a < b < 0
        return logerfc(-b) + log1mexp(logerfc(-a) - logerfc(-b))
    else
        return log(erf(a, b))
    end
end

# log(1 - exp(x)) for x ≤ 0 (Mächler 2012, "Accurately computing log(1 - exp(-|a|))")
log1mexp(x::Real) = x < oftype(float(x), loghalf) ? log1p(-exp(x)) : log(-expm1(x))
