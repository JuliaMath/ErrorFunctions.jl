module ErrorFunctionsChainRulesCoreExt

using ErrorFunctions: erf, erfc, erfcx, erfi, dawson, faddeeva, erfinv, erfcinv, logerfc,
    logerfcx, _erfcx_deriv, _dawson_deriv
using IrrationalConstants: invsqrtπ, sqrtπ
import ChainRulesCore

ChainRulesCore.@scalar_rule(erf(x), 2 * exp(-float(x)^2) * invsqrtπ)
ChainRulesCore.@scalar_rule(erf(x, y),
    (-2 * exp(-float(x)^2) * invsqrtπ, 2 * exp(-float(y)^2) * invsqrtπ))
ChainRulesCore.@scalar_rule(erfc(x), -2 * exp(-float(x)^2) * invsqrtπ)
ChainRulesCore.@scalar_rule(logerfc(x), -2 * (invsqrtπ / erfcx(x)))
ChainRulesCore.@scalar_rule(erfcinv(x), - (sqrtπ * (exp(Ω^2) / 2)))
ChainRulesCore.@scalar_rule(erfcx(x), _erfcx_deriv(float(x), Ω))
ChainRulesCore.@scalar_rule(logerfcx(x), _logerfcx_deriv(x, Ω))
ChainRulesCore.@scalar_rule(erfinv(x), sqrtπ * (exp(Ω^2) / 2))
ChainRulesCore.@scalar_rule(erfi(x), 2 * exp(float(x)^2) * invsqrtπ)
ChainRulesCore.@scalar_rule(dawson(x), _dawson_deriv(float(x), Ω))
ChainRulesCore.@scalar_rule(faddeeva(z), 2 * (im * oftype(real(Ω), invsqrtπ) - z * Ω))

# logerfcx'(x) = 2x - 2/(√π·erfcx(x)) cancels for large x > 0, where erfcx'(x)/erfcx(x) is
# used instead
function _logerfcx_deriv(x::Real, Ω)
    x < zero(x) && return 2 * (x - exp(-Ω) * invsqrtπ)
    E = erfcx(x)
    return _erfcx_deriv(float(x), E) / E
end

# erfcx'(x) is subnormal in Float16 for large x, so the quotient is formed in Float32
_logerfcx_deriv(x::Float16, Ω::Float16) = Float16(_logerfcx_deriv(Float32(x), Float32(Ω)))

end # module
