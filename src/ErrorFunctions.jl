module ErrorFunctions

using IrrationalConstants: invsqrt2, loghalf, sqrtπ
using Base.MPFR: ROUNDING_MODE

export erf, erfc, erfcx, erfi, dawson, faddeeva, erfinv, erfcinv, logerfc, logerfcx, logerf

include("erf.jl")
include("erfc.jl")
include("erfcx.jl")
include("dawson.jl")
include("faddeeva.jl")
include("erfinv.jl")
include("logerf.jl")
include("bigfloat.jl")

for f in (:erf, :erfc, :erfcx, :erfi, :dawson, :faddeeva, :erfinv, :erfcinv, :logerfc,
          :logerfcx)
    @eval $f(::Missing) = missing
end

end # module
