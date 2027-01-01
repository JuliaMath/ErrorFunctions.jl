@testset "Aqua" begin
    Aqua.test_all(ErrorFunctions)
    @test isempty(Test.detect_ambiguities(ErrorFunctions))
end

@testset "ExplicitImports" begin
    @test ExplicitImports.check_no_implicit_imports(ErrorFunctions) === nothing
    @test ExplicitImports.check_all_explicit_imports_via_owners(ErrorFunctions) === nothing
    @test ExplicitImports.check_all_explicit_imports_are_public(
        ErrorFunctions;
        ignore = (
            :rounding_raw,
            :_dawson_deriv,
            :_deriv1,
            :_deriv2,
            :_deriv2_x,
            :_deriv2_y,
            :_erfcx_deriv,
            :_expmsq,
            :Dual,
            :Partials,
            :EnzymeRules,
            :BitInteger,
            :IEEEFloat,
            :DefaultCtx,
            :FloatOrComplex,
        ),
    ) === nothing
    @test ExplicitImports.check_no_stale_explicit_imports(ErrorFunctions) === nothing
    @test ExplicitImports.check_all_qualified_accesses_via_owners(ErrorFunctions) === nothing
    @test ExplicitImports.check_all_qualified_accesses_are_public(
        ErrorFunctions;
        ignore = (
            :MPFR,
            :libmpfr,
            :front,
            :value,
            :partials,
            :≺,
            Symbol("@easy_rule"),
            Symbol("@from_chainrules"),
            :Nfwd,
        ),
    ) === nothing
    @test ExplicitImports.check_no_self_qualified_accesses(ErrorFunctions) === nothing
end
