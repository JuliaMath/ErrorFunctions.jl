using ErrorFunctions
using ChainRulesCore: ChainRulesCore
using ChainRulesTestUtils: test_frule, test_rrule, test_scalar
using EnzymeCore: EnzymeCore, EnzymeRules
using ForwardDiff: ForwardDiff
using Random: Xoshiro
using Test

const TEST_ENZYME = Base.find_package("Enzyme") !== nothing
const TEST_MOONCAKE = Base.find_package("Mooncake") !== nothing
TEST_ENZYME && @eval import Enzyme
TEST_MOONCAKE && @eval import Mooncake

using Aqua: Aqua
using ExplicitImports: ExplicitImports

include("complex_reference.jl")

@testset "ErrorFunctions" begin
    include("reference.jl")
    include("accuracy.jl")
    include("complex.jl")
    include("chainrules.jl")
    include("forwarddiff.jl")
    include("enzymecore.jl")
    TEST_MOONCAKE && include("mooncake.jl")
    include("qa.jl")
end
