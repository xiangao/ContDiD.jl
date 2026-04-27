using Test
using ContDiD
using DataFrames: nrow, names

@testset "ContDiD.jl" begin

    @testset "simulate_contdid_data" begin
        df = simulate_contdid_data(n = 500, num_time_periods = 4, seed = 1)
        @test nrow(df) == 500 * 4
        @test names(df) == ["id", "time_period", "Y", "G", "D"]
        @test all(df.D[df.G .== 0] .== 0.0)
    end

    @testset "cont_did basic" begin
        df = simulate_contdid_data(
            n = 1000,
            num_time_periods = 4,
            dose_linear_effect = 1.0,
            seed = 42,
        )
        res = cont_did(df; degree = 3, num_knots = 0)

        @test length(res.dvals) == 90
        @test length(res.att_d) == 90
        @test length(res.acrt_d) == 90
        @test length(res.gt_results) > 0

        # True ATT overall ≈ mean(D | treated), true ACRT = 1
        @test abs(res.acrt_overall - 1.0) < 0.15
    end

    @testset "bootstrap_se" begin
        df = simulate_contdid_data(n = 500, num_time_periods = 3, seed = 7)
        res  = cont_did(df; degree = 2, num_knots = 0)
        boot = bootstrap_se(res; biters = 200, seed = 1)

        @test length(boot.att_d_se)  == length(res.dvals)
        @test length(boot.acrt_d_se) == length(res.dvals)
        @test boot.att_crit_val  > 1.0
        @test boot.acrt_crit_val > 1.0
        @test all(boot.att_d_se  .≥ 0)
        @test all(boot.acrt_d_se .≥ 0)
    end

    @testset "never-treated control group" begin
        df  = simulate_contdid_data(n = 800, num_time_periods = 4, seed = 3)
        res = cont_did(df; control_group = :nevertreated)
        @test length(res.gt_results) > 0
    end

end
