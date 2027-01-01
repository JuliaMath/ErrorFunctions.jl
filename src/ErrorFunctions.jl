module ErrorFunctions

using IrrationalConstants: invsqrt2, invsqrtπ, loghalf, logtwo, sqrtπ
using Base.Rounding: rounding_raw

export erf, erfc, erfcx, erfi, dawson, faddeeva, erfinv, erfcinv, logerfc, logerfcx, logerf

# Polynomials with constant coefficient tuples are evaluated as `@inline(evalpoly(x, p))`,
# which keeps the coefficients as immediates in GPU kernels. Otherwise a tuple can become a
# global passed by pointer through an address-space cast, which the Khronos SPIR-V/LLVM
# translator (one of GPUCompiler's two SPIR-V backends) rejects.

include("exp_utils.jl")
include("bigfloat.jl")
include("erf.jl")
include("erfc.jl")
include("erfcx.jl")
include("dawson.jl")
include("faddeeva.jl")
include("erfinv.jl")
include("logerf.jl")
include("derivs.jl")

for f in (:erf, :erfc, :erfcx, :erfi, :dawson, :faddeeva, :erfinv, :erfcinv, :logerfc,
          :logerfcx)
    @eval $f(::Missing) = missing
end

end # module
