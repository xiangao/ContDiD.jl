# # Case 1 & 2: Dose Aggregation
#
# This vignette mirrors Case 1 of the R `contdid` README.
# We estimate ATT(d) and ACRT(d) — the average treatment effect and the
# average causal response as functions of the continuous dose d.
#
# Reference: Callaway, Goodman-Bacon, Sant'Anna (2024)
# "Difference-in-Differences with a Continuous Treatment"
# https://arxiv.org/abs/2107.02637

using ContDiD
using DataFrames: nrow, ncol

# ## Part A — Null effects
#
# Simulate a balanced panel with staggered adoption where the continuous
# treatment has *no* effect on the outcome.  The true ATT(d) = 0 and
# ACRT(d) = 0 for all d.
#
# Settings mirror the R README: n=5000, 4 groups, 4 time periods.

println("=== Part A: Null effects ===\n")

df_null = simulate_contdid_data(
    n                     = 5000,
    num_time_periods      = 4,
    num_groups            = 4,
    dose_linear_effect    = 0.0,
    dose_quadratic_effect = 0.0,
    seed                  = 1234,
)

println("Data: $(nrow(df_null)) rows × $(ncol(df_null)) cols")
println("Groups (treatment timing): $(sort(unique(df_null.G)))")
println()

# Estimate using a cubic B-spline with 1 interior knot.
# `control_group = :notyettreated` uses not-yet-treated units as the
# comparison group (recommended for staggered designs).

res_null = cont_did(
    df_null;
    degree        = 3,
    num_knots     = 1,
    control_group = :notyettreated,
)

println("(g,t) cells estimated: $(length(res_null.gt_results))\n")

# Bootstrap standard errors and uniform confidence bands (1000 draws).
println("Running multiplier bootstrap (1000 draws) …")
boot_null = bootstrap_se(res_null; biters = 1000, seed = 42)

println()
print_summary(res_null, boot_null)

println()
println("Truth: ATT(d) = 0, ACRT(d) = 0 everywhere")
println("       overall ATT = 0, overall ACRT = 0")

# ## Part B — Linear effects
#
# Now simulate data where the true treatment effect is linear in the dose:
#   ATT(d) = d   →   ACRT(d) = dATT/dd = 1  (constant)
#
# The estimator should recover ATT(d) ≈ d and ACRT(d) ≈ 1.

println()
println("=== Part B: Linear dose effects ===\n")
println("True model:  ATT(d) = d  →  ACRT(d) = 1 everywhere\n")

df_linear = simulate_contdid_data(
    n                     = 5000,
    num_time_periods      = 4,
    num_groups            = 4,
    dose_linear_effect    = 1.0,
    dose_quadratic_effect = 0.0,
    seed                  = 1234,
)

res_linear = cont_did(
    df_linear;
    degree        = 3,
    num_knots     = 1,
    control_group = :notyettreated,
)

println("Running multiplier bootstrap (1000 draws) …")
boot_linear = bootstrap_se(res_linear; biters = 1000, seed = 42)

println()
print_summary(res_linear, boot_linear)

using Statistics: mean
println()
println("Truth:     overall ATT ≈ $(round(mean(range(0.01, 0.99; length=90)), digits=4))")
println("Estimated: overall ATT  = $(round(res_linear.att_overall, digits=4))")
println()
println("Truth:     overall ACRT = 1.0000")
println("Estimated: overall ACRT = $(round(res_linear.acrt_overall, digits=4))")

# ## Part C — Quadratic effects
#
# True model: ATT(d) = d²   →   ACRT(d) = 2d
# We use a higher-degree spline to capture the curvature.

println()
println("=== Part C: Quadratic dose effects ===\n")
println("True model:  ATT(d) = d²  →  ACRT(d) = 2d\n")

df_quad = simulate_contdid_data(
    n                     = 5000,
    num_time_periods      = 4,
    num_groups            = 4,
    dose_linear_effect    = 0.0,
    dose_quadratic_effect = 1.0,
    seed                  = 1234,
)

res_quad = cont_did(
    df_quad;
    degree        = 3,
    num_knots     = 2,       # extra knots help the cubic spline fit d²
    control_group = :notyettreated,
)

println("Running multiplier bootstrap (1000 draws) …")
boot_quad = bootstrap_se(res_quad; biters = 1000, seed = 42)

println()
print_summary(res_quad, boot_quad)

# True ACRT(d) = 2d, so at d=0.5 we expect ACRT ≈ 1.0
mid_idx = argmin(abs.(res_quad.dvals .- 0.5))
println()
println("At d = 0.5:")
println("  Truth:     ACRT(0.5) = $(2 * 0.5)")
println("  Estimated: ACRT(0.5) = $(round(res_quad.acrt_d[mid_idx], digits=4))")
