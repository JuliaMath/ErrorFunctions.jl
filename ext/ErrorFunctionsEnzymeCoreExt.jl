module ErrorFunctionsEnzymeCoreExt

using Base: IEEEFloat
using EnzymeCore: EnzymeRules
using ErrorFunctions: erf, erfc, erfcx, erfi, dawson, faddeeva, erfinv, erfcinv, logerfc,
    logerfcx, logerf, _deriv1, _deriv2

# Enzyme must differentiate through the Dual methods to propagate their partials.
const FloatOrComplex = Union{IEEEFloat,Complex{<:IEEEFloat}}

EnzymeRules.@easy_rule(erf(x::FloatOrComplex), (_deriv1(erf, x),))
EnzymeRules.@easy_rule(erf(x::IEEEFloat, y::IEEEFloat), (_deriv1(erfc, x), _deriv1(erf, y)))
EnzymeRules.@easy_rule(erfc(x::FloatOrComplex), (_deriv1(erfc, x),))
EnzymeRules.@easy_rule(erfcx(x::FloatOrComplex), (_deriv1(erfcx, x, Ω),))
EnzymeRules.@easy_rule(erfi(x::FloatOrComplex), (_deriv1(erfi, x),))
EnzymeRules.@easy_rule(dawson(x::FloatOrComplex), (_deriv1(dawson, x, Ω),))
EnzymeRules.@easy_rule(faddeeva(z::Complex{<:IEEEFloat}), (_deriv1(faddeeva, z, Ω),))
EnzymeRules.@easy_rule(erfinv(x::IEEEFloat), (_deriv1(erfinv, x, Ω),))
EnzymeRules.@easy_rule(erfcinv(x::IEEEFloat), (_deriv1(erfcinv, x, Ω),))
EnzymeRules.@easy_rule(logerfc(x::IEEEFloat), (_deriv1(logerfc, x),))
EnzymeRules.@easy_rule(logerfcx(x::IEEEFloat), (_deriv1(logerfcx, x, Ω),))
EnzymeRules.@easy_rule(logerf(x::IEEEFloat, y::IEEEFloat), @setup(d = _deriv2(logerf, x, y)), (d[1], d[2]))

end # module
