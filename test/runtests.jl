using ErrorFunctions
using ChainRulesCore: ChainRulesCore
using ChainRulesTestUtils: test_frule, test_rrule, test_scalar
using Random: Xoshiro
using Test

using Aqua: Aqua
using ExplicitImports: ExplicitImports

include("complex_reference.jl")

@testset "ErrorFunctions" begin
    include("reference.jl")
    include("accuracy.jl")
    include("complex.jl")
    include("chainrules.jl")
    include("qa.jl")
end
