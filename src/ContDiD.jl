module ContDiD

using Random, Statistics, LinearAlgebra, DataFrames, StatsBase, Printf

export cont_did, bootstrap_se,
       event_study, bootstrap_event_study,
       simulate_contdid_data,
       print_summary, print_event_study

# ══════════════════════════════════════════════════════════════════════════════
# §1  B-Spline basis  (Cox–de Boor recursion)
# ══════════════════════════════════════════════════════════════════════════════

"""
    make_knot_vector(xmin, xmax, degree, interior_knots) → Vector{Float64}

Clamped knot vector: boundary knots repeated (degree+1) times.
"""
function make_knot_vector(xmin::Real, xmax::Real, degree::Int, interior_knots)
    Float64[fill(xmin, degree + 1); interior_knots; fill(xmax, degree + 1)]
end

"""
    bspline_basis(x, degree, tvec) → n × n_basis Matrix{Float64}

Full B-spline basis at each point in `x`.
"""
function bspline_basis(x::AbstractVector, degree::Int, tvec::AbstractVector{Float64})
    n, m    = length(x), length(tvec)
    n_basis = m - degree - 1
    B       = zeros(n, n_basis)

    for (j, xj) in enumerate(x)
        xc = clamp(Float64(xj), tvec[1], tvec[end])

        b = zeros(m - 1)
        for i in 1:(m - 1)
            b[i] = tvec[i] ≤ xc < tvec[i+1] ? 1.0 : 0.0
        end
        xc == tvec[end] && (b[end] = 1.0)

        for d in 1:degree
            b_new = zeros(m - d - 1)
            for i in 1:(m - d - 1)
                α1 = tvec[i+d]   - tvec[i]
                α2 = tvec[i+d+1] - tvec[i+1]
                t1 = α1 > 0 ? (xc - tvec[i])     / α1 * b[i]   : 0.0
                t2 = α2 > 0 ? (tvec[i+d+1] - xc) / α2 * b[i+1] : 0.0
                b_new[i] = t1 + t2
            end
            b = b_new
        end

        B[j, :] .= b
    end
    B
end

"""
    bspline_deriv(x, degree, tvec) → n × n_basis Matrix{Float64}

Derivative of the B-spline basis w.r.t. x.
"""
function bspline_deriv(x::AbstractVector, degree::Int, tvec::AbstractVector{Float64})
    degree == 0 && return zeros(length(x), length(tvec) - 1)

    B_low   = bspline_basis(x, degree - 1, tvec)
    n_basis = length(tvec) - degree - 1
    dB      = zeros(length(x), n_basis)

    for i in 1:n_basis
        d1 = tvec[i+degree]   - tvec[i]
        d2 = tvec[i+degree+1] - tvec[i+1]
        c1 = d1 > 0 ? degree / d1 : 0.0
        c2 = d2 > 0 ? degree / d2 : 0.0
        @. dB[:, i] = c1 * B_low[:, i] - c2 * B_low[:, i+1]
    end
    dB
end

# ══════════════════════════════════════════════════════════════════════════════
# §2  Knot placement
# ══════════════════════════════════════════════════════════════════════════════

"""
    choose_knots_quantile(x, num_knots) → Vector{Float64}

Interior knots at evenly-spaced quantiles of `x` (boundary quantiles excluded).
"""
function choose_knots_quantile(x::AbstractVector, num_knots::Int)
    num_knots == 0 && return Float64[]
    probs = range(0.0, 1.0; length = num_knots + 2)[2:end-1]
    [quantile(x, Float64(p)) for p in probs]
end

# ══════════════════════════════════════════════════════════════════════════════
# §3  Data simulation
# ══════════════════════════════════════════════════════════════════════════════

"""
    simulate_contdid_data(; n, num_time_periods, num_groups, pu,
                            dose_linear_effect, dose_quadratic_effect, seed)
                          → DataFrame

Balanced panel with staggered adoption and continuous dose D ~ U(0,1).

True potential outcome:
  Y(d, t) = δ₁·d + δ₂·d² + t + ηᵢ + εᵢₜ   (treated)
  Y(0, t) = t + ηᵢ + εᵢₜ                   (untreated)

Individual fixed effects ηᵢ ~ N(Gᵢ, 1) create group-correlated confounding
that is removed by differencing.
"""
function simulate_contdid_data(;
        n::Int                         = 5000,
        num_time_periods::Int          = 4,
        num_groups::Int                = num_time_periods,
        pu::Float64                    = 1.0 / num_groups,
        dose_linear_effect::Float64    = 0.0,
        dose_quadratic_effect::Float64 = 0.0,
        seed::Int                      = 1234)

    rng    = MersenneTwister(seed)
    groups = vcat(0, collect(2:num_time_periods))
    pg     = fill((1.0 - pu) / (num_groups - 1), num_groups - 1)
    probs  = vcat(pu, pg)

    G = sample(rng, groups, Weights(probs), n)
    D = rand(rng, n)
    η = Float64.(G) .+ randn(rng, n)

    Y = zeros(n, num_time_periods)
    for i in 1:n, t in 1:num_time_periods
        treated = (G[i] ≠ 0) && (G[i] ≤ t)
        ε = randn(rng)
        if treated
            Y[i, t] = dose_linear_effect * D[i] +
                       dose_quadratic_effect * D[i]^2 +
                       Float64(t) + η[i] + ε
        else
            Y[i, t] = Float64(t) + η[i] + ε
        end
    end

    df = DataFrame(
        id          = repeat(1:n,               inner = num_time_periods),
        time_period = repeat(1:num_time_periods, outer = n),
        Y           = vec(Y'),
        G           = repeat(G, inner = num_time_periods),
        D           = repeat(D, inner = num_time_periods),
    )
    df.D[df.G .== 0] .= 0.0
    df
end

# ══════════════════════════════════════════════════════════════════════════════
# §4  Core estimation for one (group g, time period t) cell
# ══════════════════════════════════════════════════════════════════════════════

function est_gt(dy_treated, dose_treated, ids_treated,
                dy_control, ids_control,
                dvals, degree, tvec)

    n_t = length(dy_treated)
    n_c = length(dy_control)

    # ── OLS fit on treated units ──────────────────────────────────────────────
    B_treat  = bspline_basis(dose_treated, degree, tvec)   # n_t × k
    BtB_inv  = inv(B_treat' * B_treat)
    β        = BtB_inv * (B_treat' * dy_treated)

    ctrl_mean = mean(dy_control)
    residuals = dy_treated .- B_treat * β
    ctrl_devs = dy_control .- ctrl_mean

    # B-spline derivative at observed treated doses (for event-study bootstrap)
    dB_treat = bspline_deriv(dose_treated, degree, tvec)   # n_t × k

    # ── Evaluate on dose grid ─────────────────────────────────────────────────
    B_grid  = bspline_basis(dvals, degree, tvec)
    dB_grid = bspline_deriv(dvals, degree, tvec)

    att_d  = B_grid  * β .- ctrl_mean
    acrt_d = dB_grid * β

    # ── Scalars: average over observed treated doses ──────────────────────────
    att_overall  = mean(B_treat  * β) - ctrl_mean
    acrt_overall = mean(dB_treat * β)

    # ── Pointwise analytical SEs (HC0 sandwich) ───────────────────────────────
    Σ_β       = BtB_inv * (B_treat' * Diagonal(residuals .^ 2) * B_treat) * BtB_inv
    var_ctrl  = var(dy_control) / n_c
    att_d_se  = [sqrt(max(0.0, dot(b, Σ_β * b) + var_ctrl)) for b in eachrow(B_grid)]
    acrt_d_se = [sqrt(max(0.0, dot(db, Σ_β * db)))          for db in eachrow(dB_grid)]

    (; att_d, acrt_d, att_overall, acrt_overall,
       att_d_se, acrt_d_se,
       β, n_treated = n_t, n_control = n_c,
       ids_treated, ids_control,
       residuals, ctrl_devs,
       BtB_inv, B_treat, dB_treat, B_grid, dB_grid)
end

# ══════════════════════════════════════════════════════════════════════════════
# §5  Main estimation function
# ══════════════════════════════════════════════════════════════════════════════

"""
    cont_did(df; yname, tname, idname, dname, gname,
               degree, num_knots, dvals, control_group, anticipation, alp)
             → NamedTuple

DiD with a continuous treatment in a staggered-adoption panel.

# Arguments
- `yname`         : outcome column (default `:Y`)
- `tname`         : time period column (default `:time_period`)
- `idname`        : unit id column (default `:id`)
- `dname`         : dose column (default `:D`)
- `gname`         : treatment group column — 0 = never treated (default `:G`)
- `degree`        : B-spline degree (default `3`)
- `num_knots`     : interior knots (default `0` = global polynomial)
- `dvals`         : dose evaluation grid (default: 1st–99th percentile, 90 points)
- `control_group` : `:notyettreated` (default) or `:nevertreated`
- `anticipation`  : anticipation periods (default `0`)
- `alp`           : significance level (default `0.05`)

# Returns
A `NamedTuple` with fields `dvals`, `att_d`, `acrt_d`, `att_d_se`, `acrt_d_se`,
`att_overall`, `acrt_overall`, `gt_results`, `weights`, `W`, `degree`,
`num_knots`, `knots`, `tvec`. Pass to `bootstrap_se` for uniform confidence
bands, or to `event_study` for event-study aggregation.
"""
function cont_did(df::DataFrame;
        yname::Symbol         = :Y,
        tname::Symbol         = :time_period,
        idname::Symbol        = :id,
        dname::Symbol         = :D,
        gname::Symbol         = :G,
        degree::Int           = 3,
        num_knots::Int        = 0,
        dvals                 = nothing,
        control_group::Symbol = :notyettreated,
        anticipation::Int     = 0,
        alp::Float64          = 0.05)

    treated_mask = df[!, gname] .!= 0
    all_doses    = df[treated_mask, dname]
    isempty(all_doses) && error("No treated units found")

    knots       = choose_knots_quantile(all_doses, num_knots)
    dmin, dmax  = extrema(all_doses)
    tvec        = make_knot_vector(dmin, dmax, degree, knots)

    if isnothing(dvals)
        dvals = Float64[quantile(all_doses, p) for p in range(0.01, 0.99; length = 90)]
    end
    dvals = clamp.(Float64.(dvals), dmin, dmax)

    groups      = sort(unique(df[treated_mask, gname]))
    tperiods    = sort(unique(df[!, tname]))
    tperiod_set = Set(tperiods)

    gt_results = NamedTuple[]

    for g in groups, tp in tperiods
        tp < g && continue
        base_period = g - anticipation - 1
        base_period ∈ tperiod_set || continue

        if control_group == :notyettreated
            comp_mask = (df[!, gname] .> tp) .| (df[!, gname] .== 0)
        else
            comp_mask = df[!, gname] .== 0
        end
        grp_mask = df[!, gname] .== g
        keep_ids = Set(vcat(df[grp_mask, idname], df[comp_mask, idname]))

        cell = df[in.(df[!, idname], Ref(keep_ids)) .&
                  in.(df[!, tname],  Ref((base_period, tp))), :]
        sort!(cell, [idname, tname])

        dy_treated, dose_treated, ids_treated = Float64[], Float64[], eltype(df[!, idname])[]
        dy_control,               ids_control = Float64[],            eltype(df[!, idname])[]

        for uid in unique(cell[!, idname])
            u = cell[cell[!, idname] .== uid, :]
            nrow(u) == 2 || continue

            pre_row  = findfirst(==(base_period), u[!, tname])
            post_row = findfirst(==(tp),          u[!, tname])
            (isnothing(pre_row) || isnothing(post_row)) && continue

            dy   = u[post_row, yname] - u[pre_row, yname]
            dose = u[post_row, gname] == g ? u[post_row, dname] : 0.0

            if u[post_row, gname] == g && dose > 0
                push!(dy_treated, dy); push!(dose_treated, dose); push!(ids_treated, uid)
            else
                push!(dy_control, dy);                            push!(ids_control, uid)
            end
        end

        (length(dy_treated) ≥ degree + 1 && !isempty(dy_control)) || continue

        r = est_gt(dy_treated, dose_treated, ids_treated,
                   dy_control, ids_control,
                   dvals, degree, tvec)
        push!(gt_results, merge(r, (; g, t = tp)))
    end

    isempty(gt_results) && error("No (g,t) pairs produced results — check your data")

    ws = Float64[r.n_treated for r in gt_results]
    W  = sum(ws)

    att_d        = sum(r.att_d      .* w for (r, w) in zip(gt_results, ws)) ./ W
    acrt_d       = sum(r.acrt_d     .* w for (r, w) in zip(gt_results, ws)) ./ W
    att_d_se     = sum(r.att_d_se   .* w for (r, w) in zip(gt_results, ws)) ./ W
    acrt_d_se    = sum(r.acrt_d_se  .* w for (r, w) in zip(gt_results, ws)) ./ W
    att_overall  = sum(r.att_overall  * w for (r, w) in zip(gt_results, ws))  / W
    acrt_overall = sum(r.acrt_overall * w for (r, w) in zip(gt_results, ws))  / W

    (; dvals, att_d, acrt_d, att_d_se, acrt_d_se, att_overall, acrt_overall,
       gt_results, weights = ws, W,
       degree, num_knots, knots, tvec)
end

# ══════════════════════════════════════════════════════════════════════════════
# §6  Multiplier bootstrap — dose curves
# ══════════════════════════════════════════════════════════════════════════════
#
# See §6 of the original script for a full derivation.
# Each unit's multiplier Vᵢ ~ N(0,1) is drawn once and reused across all
# (g,t) cells, preserving cross-cell dependence.

"""
    bootstrap_se(res; biters, seed, alp) → NamedTuple

Multiplier bootstrap standard errors and uniform confidence band critical values
for the ATT(d) and ACRT(d) curves produced by `cont_did`.

# Returns
- `att_d_se`      : pointwise bootstrap SEs for ATT(d)
- `acrt_d_se`     : pointwise bootstrap SEs for ACRT(d)
- `att_crit_val`  : sup-t critical value for ATT(d) uniform band
- `acrt_crit_val` : sup-t critical value for ACRT(d) uniform band
"""
function bootstrap_se(res; biters::Int = 1000, seed::Int = 1234, alp::Float64 = 0.05)
    D    = length(res.dvals)
    ws   = res.weights
    W    = res.W
    rng  = MersenneTwister(seed)

    all_ids   = sort(unique(vcat((vcat(r.ids_treated, r.ids_control) for r in res.gt_results)...)))
    n_units   = length(all_ids)
    id_to_idx = Dict(id => i for (i, id) in enumerate(all_ids))

    A_att  = [r.B_grid  * r.BtB_inv * r.B_treat' for r in res.gt_results]
    A_acrt = [r.dB_grid * r.BtB_inv * r.B_treat' for r in res.gt_results]

    idx_treated = [[id_to_idx[id] for id in r.ids_treated] for r in res.gt_results]
    idx_control = [[id_to_idx[id] for id in r.ids_control] for r in res.gt_results]

    bs_att_d  = zeros(biters, D)
    bs_acrt_d = zeros(biters, D)

    for b in 1:biters
        V = randn(rng, n_units)

        δ_att  = zeros(D)
        δ_acrt = zeros(D)

        for (k, r) in enumerate(res.gt_results)
            wgt = ws[k] / W
            V_t = V[idx_treated[k]]
            we  = V_t .* r.residuals
            δ_att  .+= wgt .* (A_att[k]  * we)
            δ_acrt .+= wgt .* (A_acrt[k] * we)
            V_c     = V[idx_control[k]]
            δ_att .-= wgt * mean(V_c .* r.ctrl_devs)
        end

        bs_att_d[b, :]  = res.att_d  .+ δ_att
        bs_acrt_d[b, :] = res.acrt_d .+ δ_acrt
    end

    att_d_se  = std(bs_att_d,  dims=1)[:]
    acrt_d_se = std(bs_acrt_d, dims=1)[:]

    eps_att  = bs_att_d  .- res.att_d'
    eps_acrt = bs_acrt_d .- res.acrt_d'

    se_att_safe  = max.(att_d_se,  1e-10)
    se_acrt_safe = max.(acrt_d_se, 1e-10)

    sup_att  = vec(maximum(abs.(eps_att)  ./ se_att_safe',  dims=2))
    sup_acrt = vec(maximum(abs.(eps_acrt) ./ se_acrt_safe', dims=2))

    att_crit_val  = quantile(sup_att,  1 - alp)
    acrt_crit_val = quantile(sup_acrt, 1 - alp)

    (; att_d_se, acrt_d_se, att_crit_val, acrt_crit_val)
end

# ══════════════════════════════════════════════════════════════════════════════
# §7  Event-study aggregation
# ══════════════════════════════════════════════════════════════════════════════
#
# Event time:  e = t − g  (periods since first treatment)
#
# At each event time e, average att_overall and acrt_overall across groups g,
# weighting by the number of treated units in each (g, g+e) cell.
#
# att_eventstudy(e)  = Σ_g  [n_{g,g+e} / N_e] · ATT_overall(g, g+e)
# acrt_eventstudy(e) = Σ_g  [n_{g,g+e} / N_e] · ACRT_overall(g, g+e)
#
# For inference we reuse the same multiplier V_i draws: the bootstrap
# perturbation to att_overall(g,t) is
#   Δatt_overall = mean_B · BtB_inv · B' · (V_t ⊙ ê)  −  mean(V_c ⊙ ctrl_devs)
# where mean_B = colmeans(B_treat).  dB analogously for acrt_overall.

"""
    event_study(res) → NamedTuple

Aggregate the `cont_did` results by event time e = t − g.

Returns `event_times`, `att_es`, `acrt_es` (point estimates) and `n_es`
(effective sample sizes at each event time).  For standard errors, pass the
result to `bootstrap_event_study`.
"""
function event_study(res)
    etimes = sort(unique(r.t - r.g for r in res.gt_results))

    att_es   = Float64[]
    acrt_es  = Float64[]
    n_es     = Float64[]

    for e in etimes
        cells = filter(r -> r.t - r.g == e, res.gt_results)
        ws    = [r.n_treated for r in cells]
        We    = sum(ws)
        push!(att_es,  sum(r.att_overall  * w for (r, w) in zip(cells, ws)) / We)
        push!(acrt_es, sum(r.acrt_overall * w for (r, w) in zip(cells, ws)) / We)
        push!(n_es, We)
    end

    (; event_times = etimes, att_es, acrt_es, n_es)
end

"""
    bootstrap_event_study(res; biters, seed, alp) → NamedTuple

Multiplier bootstrap standard errors for the event-study aggregations produced
by `event_study`.

# Returns
- `att_es_se`  : pointwise SEs for ATT event study
- `acrt_es_se` : pointwise SEs for ACRT event study
"""
function bootstrap_event_study(res; biters::Int = 1000, seed::Int = 1234, alp::Float64 = 0.05)
    es        = event_study(res)
    etimes    = es.event_times
    E         = length(etimes)
    etime_idx = Dict(e => i for (i, e) in enumerate(etimes))

    ws  = res.weights
    rng = MersenneTwister(seed)

    all_ids   = sort(unique(vcat((vcat(r.ids_treated, r.ids_control) for r in res.gt_results)...)))
    n_units   = length(all_ids)
    id_to_idx = Dict(id => i for (i, id) in enumerate(all_ids))

    # Per-cell row-mean vectors: colmeans(B_treat) and colmeans(dB_treat)
    # These project the OLS perturbation onto att_overall / acrt_overall
    mB  = [vec(mean(r.B_treat,  dims=1)) for r in res.gt_results]  # k-vectors
    mdB = [vec(mean(r.dB_treat, dims=1)) for r in res.gt_results]

    idx_treated = [[id_to_idx[id] for id in r.ids_treated] for r in res.gt_results]
    idx_control = [[id_to_idx[id] for id in r.ids_control] for r in res.gt_results]

    # Weights within each event time: n_k / N_e
    n_es_lookup = Dict(zip(etimes, es.n_es))
    cell_wgt = [(ws[k] / n_es_lookup[res.gt_results[k].t - res.gt_results[k].g])
                for k in eachindex(res.gt_results)]

    bs_att_es  = zeros(biters, E)
    bs_acrt_es = zeros(biters, E)

    for b in 1:biters
        V = randn(rng, n_units)

        δ_att  = zeros(E)
        δ_acrt = zeros(E)

        for (k, r) in enumerate(res.gt_results)
            ei  = etime_idx[r.t - r.g]
            wgt = cell_wgt[k]

            V_t = V[idx_treated[k]]
            we  = V_t .* r.residuals

            # Perturbation via precomputed dot-products: O(k·n_t) instead of O(k·D)
            δ_att[ei]  += wgt * (dot(mB[k],  r.BtB_inv * (r.B_treat' * we)) -
                                 mean(V[idx_control[k]] .* r.ctrl_devs))
            δ_acrt[ei] += wgt *  dot(mdB[k], r.BtB_inv * (r.B_treat' * we))
        end

        bs_att_es[b, :]  = es.att_es  .+ δ_att
        bs_acrt_es[b, :] = es.acrt_es .+ δ_acrt
    end

    att_es_se  = std(bs_att_es,  dims=1)[:]
    acrt_es_se = std(bs_acrt_es, dims=1)[:]

    (; att_es_se, acrt_es_se)
end

# ══════════════════════════════════════════════════════════════════════════════
# §8  Pretty printing
# ══════════════════════════════════════════════════════════════════════════════

"""
    print_summary(res, boot=nothing; alp=0.05)

Print ATT(d) and ACRT(d) at 10 quantiles of the dose grid, with SEs and CIs.
Pass `boot` (from `bootstrap_se`) for bootstrap SEs and uniform confidence
bands; omit for analytical HC0 SEs.
"""
function print_summary(res, boot = nothing; alp = 0.05)
    if isnothing(boot)
        att_se    = res.att_d_se
        acrt_se   = res.acrt_d_se
        crit_att  = crit_acrt = 1.96
        label     = "analytical HC0 SE"
    else
        att_se    = boot.att_d_se
        acrt_se   = boot.acrt_d_se
        crit_att  = boot.att_crit_val
        crit_acrt = boot.acrt_crit_val
        label     = "bootstrap SE"
    end

    println("=" ^ 62)
    println("Continuous DiD  ($label)")
    println("=" ^ 62)
    @printf("Overall ATT  = %8.4f\n", res.att_overall)
    @printf("Overall ACRT = %8.4f\n", res.acrt_overall)
    println()

    for (target, vals, se_vec, crit, name) in [
            ("ATT(d)",  res.att_d,  att_se,  crit_att,  "ATT"),
            ("ACRT(d)", res.acrt_d, acrt_se, crit_acrt, "ACRT")]
        println("$target at selected dose quantiles (crit = $(round(crit, digits=3))):")
        @printf("  %6s  %8s  %8s  %9s  %9s\n",
                "dose", name, "SE", "CI_lo", "CI_hi")
        println("  " * "-" ^ 52)
        idx = round.(Int, range(1, length(res.dvals); length = 10))
        for i in idx
            d  = res.dvals[i]
            v  = vals[i]
            se = se_vec[i]
            @printf("  %6.3f  %8.4f  %8.4f  %9.4f  %9.4f\n",
                    d, v, se, v - crit*se, v + crit*se)
        end
        println()
    end
    println("=" ^ 62)
end

"""
    print_event_study(es, boot=nothing; alp=0.05)

Print ATT and ACRT event-study results.  `es` comes from `event_study`;
`boot` (optional) from `bootstrap_event_study`.
"""
function print_event_study(es, boot = nothing; alp = 0.05)
    crit = 1.96
    att_se  = isnothing(boot) ? fill(NaN, length(es.event_times)) : boot.att_es_se
    acrt_se = isnothing(boot) ? fill(NaN, length(es.event_times)) : boot.acrt_es_se
    label   = isnothing(boot) ? "no SE" : "bootstrap SE"

    println("=" ^ 68)
    println("Event-Study Aggregation  ($label)")
    println("=" ^ 68)
    @printf("  %5s  %8s  %8s  %9s  %9s  │  %8s  %8s\n",
            "e", "ATT", "SE", "CI_lo", "CI_hi", "ACRT", "SE")
    println("  " * "-" ^ 66)
    for (i, e) in enumerate(es.event_times)
        a  = es.att_es[i];    as = att_se[i]
        ac = es.acrt_es[i];   acs = acrt_se[i]
        if isnan(as)
            @printf("  %5d  %8.4f  %8s  %9s  %9s  │  %8.4f  %8s\n",
                    e, a, "—", "—", "—", ac, "—")
        else
            @printf("  %5d  %8.4f  %8.4f  %9.4f  %9.4f  │  %8.4f  %8.4f\n",
                    e, a, as, a - crit*as, a + crit*as, ac, acs)
        end
    end
    println("=" ^ 68)
end

end # module ContDiD
