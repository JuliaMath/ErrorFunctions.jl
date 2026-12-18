@testset "ChainRules" begin
    for x in (1.0, -1.0, 0.0, 0.5, 10.0, -17.1)
        test_scalar(erf, x)
        test_scalar(erfc, x)
        test_scalar(erfcx, x)
        test_scalar(logerfc, x)
        test_scalar(logerfcx, x)
        test_scalar(erfi, x)
        test_scalar(dawson, x)
        if 0 < x < 1
            test_scalar(erfinv, x)
            test_scalar(erfcinv, x)
        end
    end
    for z in (1.0 + 0.5im, -0.3 + 2.0im, 3.0 - 1.0im, 0.2 - 0.1im)
        for f in (erf, erfc, erfcx, erfi, dawson, faddeeva)
            test_scalar(f, z)
        end
    end
    for x in (1.5, 2.5, 10.5), y in (1.5, 2.5, 10.5)
        test_frule(erf, x, y)
        test_rrule(erf, x, y)
    end
end
