module ErrorFunctionsEnzymeCoreExt

using EnzymeCore: EnzymeRules
using ErrorFunctions: erf, erfc, erfcx, erfi, dawson, faddeeva, erfinv, erfcinv, logerfc,
    logerfcx, logerf, _deriv1, _deriv2

EnzymeRules.@easy_rule(erf(x::Number), (_deriv1(erf, x),))
EnzymeRules.@easy_rule(erf(x::Real, y::Real), @setup(d = _deriv2(erf, x, y)), (d[1], d[2]))
EnzymeRules.@easy_rule(erfc(x::Number), (_deriv1(erfc, x),))
EnzymeRules.@easy_rule(erfcx(x::Number), (_deriv1(erfcx, x, Ω),))
EnzymeRules.@easy_rule(erfi(x::Number), (_deriv1(erfi, x),))
EnzymeRules.@easy_rule(dawson(x::Number), (_deriv1(dawson, x, Ω),))
EnzymeRules.@easy_rule(faddeeva(z::Complex), (_deriv1(faddeeva, z, Ω),))
EnzymeRules.@easy_rule(erfinv(x::Real), (_deriv1(erfinv, x, Ω),))
EnzymeRules.@easy_rule(erfcinv(x::Real), (_deriv1(erfcinv, x, Ω),))
EnzymeRules.@easy_rule(logerfc(x::Real), (_deriv1(logerfc, x),))
EnzymeRules.@easy_rule(logerfcx(x::Real), (_deriv1(logerfcx, x, Ω),))
EnzymeRules.@easy_rule(logerf(x::Real, y::Real), @setup(d = _deriv2(logerf, x, y)), (d[1], d[2]))

end # module
