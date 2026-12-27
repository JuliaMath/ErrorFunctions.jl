@testset "Aqua" begin
    Aqua.test_all(ErrorFunctions)
end

@testset "ExplicitImports" begin
    @test ExplicitImports.check_no_implicit_imports(ErrorFunctions) === nothing
    @test ExplicitImports.check_all_explicit_imports_via_owners(ErrorFunctions) === nothing
    @test ExplicitImports.check_all_explicit_imports_are_public(
        ErrorFunctions; ignore = (:rounding_raw, :_erfcx_deriv, :_dawson_deriv)) === nothing
    @test ExplicitImports.check_no_stale_explicit_imports(ErrorFunctions) === nothing
    @test ExplicitImports.check_all_qualified_accesses_via_owners(ErrorFunctions) === nothing
    @test ExplicitImports.check_all_qualified_accesses_are_public(
        ErrorFunctions; ignore = (:MPFR, :MPFRRoundNearest, :libmpfr, :front)) === nothing
    @test ExplicitImports.check_no_self_qualified_accesses(ErrorFunctions) === nothing
end
