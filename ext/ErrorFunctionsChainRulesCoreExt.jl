module ErrorFunctionsChainRulesCoreExt

using ErrorFunctions: erf, erfc, erfcx, erfi, dawson, faddeeva, erfinv, erfcinv, logerfc,
    logerfcx, logerf, _deriv1, _deriv2
import ChainRulesCore

ChainRulesCore.@scalar_rule(erf(x), _deriv1(erf, x))
ChainRulesCore.@scalar_rule(erf(x::Real, y::Real), @setup(d = _deriv2(erf, x, y)), (d[1], d[2]))
ChainRulesCore.@scalar_rule(erfc(x), _deriv1(erfc, x))
ChainRulesCore.@scalar_rule(erfcx(x), _deriv1(erfcx, x, Ω))
ChainRulesCore.@scalar_rule(erfi(x), _deriv1(erfi, x))
ChainRulesCore.@scalar_rule(dawson(x), _deriv1(dawson, x, Ω))
ChainRulesCore.@scalar_rule(faddeeva(z), _deriv1(faddeeva, z, Ω))
ChainRulesCore.@scalar_rule(erfinv(x), _deriv1(erfinv, x, Ω))
ChainRulesCore.@scalar_rule(erfcinv(x), _deriv1(erfcinv, x, Ω))
ChainRulesCore.@scalar_rule(logerfc(x), _deriv1(logerfc, x))
ChainRulesCore.@scalar_rule(logerfcx(x), _deriv1(logerfcx, x, Ω))
ChainRulesCore.@scalar_rule(logerf(x::Real, y::Real), @setup(d = _deriv2(logerf, x, y)), (d[1], d[2]))

end # module
