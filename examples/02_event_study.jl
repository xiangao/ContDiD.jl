# # Case 2: Event-Study Aggregations
#
# This vignette mirrors Case 2 of the R `contdid` README.
# We aggregate (g,t)-cell estimates by event time e = t − g (periods since
# first treatment) to produce:
#
# - **ATT event study**: E[ΔY | treated, e] averaged over doses
#   → should be ≈ 0 with null effects (parallel-trends check at each horizon)
#
# - **ACRT event study**: E[∂ATT/∂d | treated, e] averaged over doses
#   → the average marginal dose response at each horizon
#
# Reference: Callaway, Goodman-Bacon, Sant'Anna (2024)
# "Difference-in-Differences with a Continuous Treatment"
# https://arxiv.org/abs/2107.02637

using ContDiD
using Printf: @printf

# ## Part A — Null effects: pre-trends check and flat event study
#
# With no dose effect both the ATT and ACRT event studies should be flat at
# zero, which would not be the case if parallel trends failed.

println("=== Part A: Event study with null effects ===\n")

df_null = simulate_contdid_data(
    n                     = 5000,
    num_time_periods      = 4,
    num_groups            = 4,
    dose_linear_effect    = 0.0,
    dose_quadratic_effect = 0.0,
    seed                  = 1234,
)

# First, run cont_did to get (g,t)-level estimates.
res_null = cont_did(
    df_null;
    degree        = 3,
    num_knots     = 1,
    control_group = :notyettreated,
)

# Then aggregate by event time.
es_null = event_study(res_null)

println("Event times available: $(es_null.event_times)")
println("(e = 0 is the period treatment begins; e = 1, 2 are post-treatment)\n")

# Bootstrap SEs for the event-study estimates.
println("Running multiplier bootstrap (1000 draws) …")
boot_es_null = bootstrap_event_study(res_null; biters = 1000, seed = 42)

println()
print_event_study(es_null, boot_es_null)

println()
println("Truth: ATT event study = 0 at all e  (null effects)")
println("       ACRT event study = 0 at all e  (null effects)")

# ## Part B — ATT event study with linear dose effects
#
# True model: Y(d,t) = d·t + η_i + ε_it
# So ATT(d, e) = d·e  →  averaged over d ~ U(0,1): mean-dose × e ≈ 0.5·e
#
# The ATT event study at horizon e should be ≈ 0.5·e.

println()
println("=== Part B: ATT event study with linear effects ===\n")
println("True model: ATT(d, e) = d  (same at every horizon, linear in dose)")
println("  → mean-dose ATT ≈ 0.5 at every e\n")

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

es_linear = event_study(res_linear)

println("Running multiplier bootstrap (1000 draws) …")
boot_es_linear = bootstrap_event_study(res_linear; biters = 1000, seed = 42)

println()
print_event_study(es_linear, boot_es_linear)

using Statistics: mean
avg_dose = mean(res_linear.dvals)
println()
println("Truth: ATT event study ≈ $(round(avg_dose, digits=4)) at every e")
println("       (average dose × linear coefficient = $(round(avg_dose, digits=4)) × 1)")
println()
println("Truth: ACRT event study = 1.0000 at every e  (derivative of ATT(d)=d)")

# ## Part C — ACRT event study with quadratic effects
#
# True model: ATT(d) = d²  →  ACRT(d) = 2d
# Averaged over d ~ U(0,1): E[ACRT] = E[2d] = 1.0
#
# The ACRT event study should be ≈ 1.0 at every post-treatment horizon.

println()
println("=== Part C: ACRT event study with quadratic effects ===\n")
println("True model: ATT(d) = d²  →  ACRT(d) = 2d")
println("  → mean ACRT = E[2d] = 1.0 at every e\n")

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
    num_knots     = 2,
    control_group = :notyettreated,
)

es_quad = event_study(res_quad)

println("Running multiplier bootstrap (1000 draws) …")
boot_es_quad = bootstrap_event_study(res_quad; biters = 1000, seed = 42)

println()
print_event_study(es_quad, boot_es_quad)

println()
println("Truth: ACRT event study = 1.0000 at every e  (E[2d] with d ~ U(0,1))")

# ## Part D — Comparing control groups
#
# The R package supports two comparison groups:
# - `:notyettreated` (default): units treated later or never
# - `:nevertreated`: only units with G = 0
#
# With the simulated data, both should give similar results.

println()
println("=== Part D: Comparing control group choices ===\n")

res_nyt = cont_did(df_null; degree = 3, num_knots = 1, control_group = :notyettreated)
res_nt  = cont_did(df_null; degree = 3, num_knots = 1, control_group = :nevertreated)

es_nyt = event_study(res_nyt)
es_nt  = event_study(res_nt)

println("Event time │ notyettreated │ nevertreated")
println("───────────┼───────────────┼─────────────")
for (i, e) in enumerate(es_nyt.event_times)
    @printf("    e = %d   │   %8.4f    │  %8.4f\n",
            e, es_nyt.att_es[i], es_nt.att_es[i])
end

println()
println("Both control groups should give estimates close to zero (null effects).")
println("With limited never-treated units, :notyettreated has higher precision.")
