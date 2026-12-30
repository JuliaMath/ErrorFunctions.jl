module ErrorFunctionsChainRulesCoreExt

using ErrorFunctions: erf, erfc, erfcx, erfi, dawson, faddeeva, erfinv, erfcinv, logerfc,
    logerfcx, _erfcx_deriv, _dawson_deriv
using IrrationalConstants: invsqrtπ, sqrtπ
import ChainRulesCore

ChainRulesCore.@scalar_rule(erf(x), 2 * _exp_x2(float(x), -1) * invsqrtπ)
ChainRulesCore.@scalar_rule(erf(x, y),
    (-2 * _exp_x2(float(x), -1) * invsqrtπ, 2 * _exp_x2(float(y), -1) * invsqrtπ))
ChainRulesCore.@scalar_rule(erfc(x), -2 * _exp_x2(float(x), -1) * invsqrtπ)
ChainRulesCore.@scalar_rule(logerfc(x), -2 * (invsqrtπ / erfcx(x)))
ChainRulesCore.@scalar_rule(erfcinv(x), _erfcinv_deriv(x, Ω))
ChainRulesCore.@scalar_rule(erfcx(x), _erfcx_deriv(float(x), Ω))
ChainRulesCore.@scalar_rule(logerfcx(x), _logerfcx_deriv(x, Ω))
ChainRulesCore.@scalar_rule(erfinv(x), sqrtπ * (exp(Ω^2) / 2))
ChainRulesCore.@scalar_rule(erfi(x), 2 * _exp_x2(float(x), 1) * invsqrtπ)
ChainRulesCore.@scalar_rule(dawson(x), _dawson_deriv(float(x), Ω))
ChainRulesCore.@scalar_rule(faddeeva(z), 2 * (im * oftype(real(Ω), invsqrtπ) - z * Ω))

# exp(s·x²) for s = ±1. The rounding error of x² is magnified by x² in exp, so x² is split
# into hi + lo exactly and exp(s·lo) ≈ 1 + s·lo.
_exp_x2(x::Number, s) = exp(s * x^2)

function _exp_x2(x::AbstractFloat, s)
    hi = x * x
    isfinite(hi) || return exp(s * hi)
    lo = fma(x, x, -hi)
    return exp(s * hi) * (1 + s * lo)
end

# -√π/2·exp(Ω²). exp would magnify the error of Ω by 2Ω², so this uses exp(Ω²) = erfcx(|Ω|)/z
# with z = erfc(|Ω|), which is x or 2 - x.
function _erfcinv_deriv(x::Real, Ω)
    z = min(x, 2 - x)
    iszero(z) && return oftype(Ω, -Inf)
    return -(sqrtπ * (erfcx(abs(Ω)) / z) / 2)
end

# logerfcx'(x) = 2x - 2/(√π·erfcx(x)) cancels for large x > 0, where erfcx'(x)/erfcx(x) is
# used instead
function _logerfcx_deriv(x::Real, Ω)
    x < zero(x) && return 2 * muladd(-exp(-Ω), invsqrtπ, x)
    E = erfcx(x)
    return _erfcx_deriv(float(x), E) / E
end

# erfcx'(x) is subnormal in Float16 for large x, so the quotient is formed in Float32
_logerfcx_deriv(x::Float16, Ω::Float16) = Float16(_logerfcx_deriv(Float32(x), Float32(Ω)))

end # module
