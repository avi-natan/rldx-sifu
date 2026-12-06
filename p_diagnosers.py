import copy
import math
import time
import random

import numpy as np
import gym

from h_consts import DETERMINISTIC, SEED_BLOCK, SIMULATION_OFFSET, MAX_STATES
from h_raw_state_comparators import comparators
from h_rl_models import models, load_trained_model
from h_state_refiners import refiners
from h_wrappers import wrappers, make_wrapped_env


def W(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    diagnosis_runtime_sec = 0.0

    ts0 = time.time()
    b = 0
    e = len(observations) - 1
    S = observations[0]
    for i in range(1, len(observations)):
        a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
        a = int(a)
        S, reward, done, trunc, info = simulator.step(a)
        if observations[i] is not None:
            if comparators[domain_name](observations[i], S):
                b = i
            else:
                e = i
                if debug_print:
                    print(f"i broke at {i}")
                break
    D = []
    for i in range(b + 1, e + 1):
        D.append(i)
    te0 = time.time()
    diagnosis_runtime_sec += te0 - ts0

    # finilizing the runtime in ms
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    output = {
        "diagnoses": D,
        "init_rt_sec": 0.0,
        "init_rt_ms": 0.0,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": diagnosis_runtime_sec,
        "totl_rt_ms": diagnosis_runtime_ms,
        "G_max_size":0
    }

    return output


def SN(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        A_j = []
        G[key_j] = [candidate_fault_modes[key_j], A_j, S_0]
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    # running the diagnosis loop
    ts1 = time.time()
    for i in range(1, len(observations)):
        irrelevant_keys = []
        for key_j in G.keys():
            a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
            a_gag_i_j = G[key_j][0](a_gag_i)
            simulator.set_state(G[key_j][2])
            S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
            G[key_j][1].append(int(a_gag_i_j))
            G[key_j][2] = S_gag_i_j
            if observations[i] is not None:
                if not comparators[domain_name](observations[i], S_gag_i_j):
                    irrelevant_keys.append(key_j)

        # remove the irrelevant fault modes
        for key in irrelevant_keys:
            G.pop(key)

        if debug_print:
            print(f'STEP {i}/{len(observations)}: KICKED {len(irrelevant_keys)} ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')

        if len(G) == 1:
            if debug_print:
                print(f"i broke at {i}")
            break
    te1 = time.time()
    diagnosis_runtime_sec += te1 - ts1

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": len(candidate_fault_modes)
    }

    return raw_output


def fm_and_state_in_set(key_raw, state, FG):
    for fkey in FG.keys():
        fkey_raw = fkey.split('_')[0]
        fstate = FG[fkey][2]
        if key_raw == fkey_raw and state == fstate:
            return True
    return False


def simulate_m_tries(simulator, comparator, curr_state, current_action, observed_next_state, num_of_tries ):
    num_of_hits = 0

    for _ in range(num_of_tries):
        simulator.reset()
        simulator.set_state(curr_state)
        sim_next_state, reward, done, trunc, info = simulator.step(current_action)
        simulated_state_equals_observed = comparator(sim_next_state, observed_next_state)

        if simulated_state_equals_observed:
            num_of_hits += 1

        # Important: some envs become "stuck" after terminal unless reset

        if trunc:
            print("Error Simulate m tries:"
                  "done:", done, "trunc:", trunc, "next:", sim_next_state)
            exit(7)

    return num_of_hits


def fault_identification_non_deterministic_FO(debug_print, render_mode,
                                           instance_seed, ml_model_name,
                                           domain_name, observations,
                                           candidate_fault_modes):

    NON_DETERMINISTIC_TRIES = 200
    # load trained model as policy
    policy = load_trained_model(domain_name, ml_model_name)


    # load the environment as simulator

    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)  # instance_seed IS the block base (slot 0)
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0
    fault_hits_for_step = {}
    healthy_fault_prob_for_step = {}

    for i in range(1, len(observations)):
        fault_hits_for_step[i] = {}

        healthy_action, _ = policy.predict(refiners[domain_name](observations[i-1]), deterministic=DETERMINISTIC)
        healthy_action = int(healthy_action)
        healthy_heats = simulate_m_tries(simulator=simulator,
                                         comparator=comparators[domain_name],
                                         curr_state=observations[i-1],
                                         current_action=healthy_action,
                                         observed_next_state=observations[i],
                                         num_of_tries=NON_DETERMINISTIC_TRIES)

        fault_hits_for_step[i]["healthy_fault_key"] = healthy_heats
        healthy_fault_prob_for_step[i] = healthy_heats / NON_DETERMINISTIC_TRIES
        for curr_fault_key in candidate_fault_modes:
            curr_faulty_action = candidate_fault_modes[curr_fault_key](healthy_action)
            faulty_action_hits = simulate_m_tries(simulator=simulator,
                                         comparator=comparators[domain_name],
                                         curr_state=observations[i-1],
                                         current_action=curr_faulty_action,
                                         observed_next_state=observations[i],
                                         num_of_tries=NON_DETERMINISTIC_TRIES)

            fault_hits_for_step[i][curr_fault_key] = faulty_action_hits

    # compute faults likelihood

    # Optimisitic approach

    """
    fault_prob_for_step = {}
    for i in range(1, len(observations)):
        prob_h = healthy_fault_prob_for_step[i]

        for curr_fault_key in candidate_fault_modes:
            fault_hits = fault_hits_for_step[i][curr_fault_key]
            fault_prob_for_step[i][curr_fault_key] = max(fault_hits / NON_DETERMINISTIC_TRIES, prob_h)
    
    """

    # Dynamic - try all intermittency rates
    fault_rates = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    fault_prob_for_step_and_rate = {r: {} for r in fault_rates}

    # step 1
    for fault_rate in fault_rates:
        for i in range(1, len(observations)):
            prob_h = healthy_fault_prob_for_step[i]

            if i not in fault_prob_for_step_and_rate[fault_rate]:
                fault_prob_for_step_and_rate[fault_rate][i] = {}

            for curr_fault_key in candidate_fault_modes:
                fault_hits = fault_hits_for_step[i][curr_fault_key]
                curr_fault_prob = fault_hits / NON_DETERMINISTIC_TRIES
                fault_prob_for_step_and_rate[fault_rate][i][curr_fault_key] = fault_rate*curr_fault_prob + (1.0-fault_rate)*prob_h

    log_prob_total_per_fault_and_rate = {f: {} for f in candidate_fault_modes}

    # step 2
    for f in candidate_fault_modes:
        for r in fault_rates:
            log_prob = 0.0
            for i in range(1, len(observations)):
                p = fault_prob_for_step_and_rate[r][i][f]
                # avoid log(0) issues
                p = max(p, 1e-12)
                log_prob += math.log(p)
            log_prob_total_per_fault_and_rate[f][r] = log_prob

    best_prob_per_fault = {}
    best_rate_per_fault = {}

    # step 3 (same logic, just naming)
    T = len(observations) - 1

    # --- healthy baseline log-likelihood ---
    healthy_logL = 0.0
    for i in range(1, len(observations)):
        p_h = max(healthy_fault_prob_for_step[i], 1e-12)
        healthy_logL += math.log(p_h)

    best_logL_per_fault = {}
    best_rate_per_fault = {}

    for f in candidate_fault_modes:
        best_rate = max(
            log_prob_total_per_fault_and_rate[f],
            key=lambda r: log_prob_total_per_fault_and_rate[f][r]
        )
        best_logL = log_prob_total_per_fault_and_rate[f][best_rate]
        best_rate_per_fault[f] = best_rate
        best_logL_per_fault[f] = best_logL

    # Sort faults by log-likelihood (descending)
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    T = len(observations) - 1

    # sorted_faults: List[Tuple[fault_key, logL]]
    sorted_faults_geo = [(fault, math.exp(logL / T)) for fault, logL in sorted_faults]

    print("Fault scores (higher is better):")
    print(f"Healthy (no fault) logL: {healthy_logL:.6f}, per_step_geo_p: {math.exp(healthy_logL / T):.6f}")

    extra_output = ""
    for fault, logL in sorted_faults:
        rate = best_rate_per_fault[fault]
        curr_output = (f"Fault: {fault}, logL: {logL:.6f}, "
                        f"Exp of LogL: {math.exp(logL):.6f}, "
                        f"Normalized LogL: {(logL / T):.6f}, "
                        f"Exp of Normalized LogL: {math.exp(logL / T):.6f}, "
                        f"Best Rate: {rate}")

        print(curr_output)
        extra_output += curr_output
        extra_output += "\n"

    output = {}
    output["sorted_faults"] = sorted_faults
    output["sorted_faults_with_exp_val"] = sorted_faults_geo
    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output
    return output

"""
def simulate_m_traces(starting_state, observed_next_state, trace_length,
                      num_of_tries, fault_mode, fault_rate,
                      domain_name, instance_seed,
                      simulator, model, comparator, debug_print):

    num_of_hits = 0

    for i in range(num_of_tries):
        trace_seed = instance_seed + i * MAX_STATES
        rng = random.Random(trace_seed)
        sim_next_state = execute_one_trace(starting_state, trace_length,
                      fault_mode, fault_rate,
                      domain_name, trace_seed, rng,
                      simulator, model, debug_print)


        simulated_state_equals_observed = comparator(sim_next_state, observed_next_state)

        if simulated_state_equals_observed:
            num_of_hits += 1

    return num_of_hits
"""

def execute_one_trace(starting_state,
                      trace_length,
                      fault_mode,
                      fault_rate,
                      domain_name,
                      instance_seed,
                      rng,
                      simulator,
                      model,
                      debug_print):

    initial_obs, _ = simulator.reset(seed=instance_seed)
    simulator.set_state(starting_state)
    done = False
    trunc = False
    exec_len = 1
    obs = starting_state

    while not done and not trunc and exec_len <= trace_length:

        healthy_action, _ = model.predict(refiners[domain_name](obs),
                                  deterministic=DETERMINISTIC)
        healthy_action = int(healthy_action)

        random_val = rng.random()
        if random_val < fault_rate:
            faulty_action = fault_mode(healthy_action)
        else:
            faulty_action = healthy_action

        obs, reward, done, trunc, info = simulator.step(faulty_action)
        exec_len += 1

    return obs

def simulate_m_traces_adaptive_monte_carlo(starting_state, observed_next_state, trace_length,
                      fault_mode, fault_rate,
                      domain_name, instance_seed,
                      simulator, model, comparator, debug_print,
                      min_tries=100,
                      max_tries=2000,
                      batch_size=50,
                      epsilon=0.02):

    curr_num_of_tries = 0
    num_of_hits = 0
    margin = None
    curr_sim_seed = instance_seed

    # Allocate the fault-firing RNG ONCE; reseed it per trace instead of building a new
    # Random object each iteration (rng.seed(x) gives the same state as Random(x), so this is
    # behaviour-identical, just without the per-trace allocation).
    rng = random.Random()

    while True:
        for i in range(batch_size):
            rng.seed(curr_sim_seed)
            sim_next_state = execute_one_trace(starting_state, trace_length,
                                               fault_mode, fault_rate,
                                               domain_name, curr_sim_seed, rng,
                                               simulator, model, debug_print)

            if comparator(sim_next_state, observed_next_state):
                num_of_hits += 1

            curr_sim_seed += MAX_STATES

        curr_num_of_tries += batch_size

        p_hat = num_of_hits / curr_num_of_tries

        # --- stopping condition ---
        if curr_num_of_tries >= min_tries:
            error = math.sqrt(p_hat * (1.0 - p_hat) / curr_num_of_tries)
            margin = 1.96 * error

            if margin < epsilon:
                break

        # --- safety cap ---
        if curr_num_of_tries >= max_tries:
            break


    return {
                "min_tries": min_tries,
                "max_tries": max_tries,
                "num_of_hits": num_of_hits,
                "num_of_tries": curr_num_of_tries,
                "p_hat": p_hat,
                "margin": margin if curr_num_of_tries >= min_tries else None,
                "stop_reason": "confidence" if curr_num_of_tries < max_tries else "max_tries",
                "trace_length": trace_length
    }


def fault_identification_non_deterministic_PO_unknown_fault_rate(
        debug_print,
        render_mode,
        instance_seed,
        ml_model_name,
        domain_name,
        observations,
        candidate_fault_modes,
        fault_rate_candidates,
        epsilon,
        ):

    # sims-vs-rank study knob: if MG_FIXED_TRIES=N is set, every (gap x pair) estimate runs EXACTLY
    # N simulations (epsilon made inert, min=max=N, batch<=N) -> total sims = N * num_estimates, a
    # directly-controlled x-axis. Unset -> normal adaptive behaviour.
    import os as _os
    _fixed_tries = _os.environ.get("MG_FIXED_TRIES")
    _fixed_tries = int(_fixed_tries) if _fixed_tries else None
    # adaptive-epsilon knobs: MG_MIN_TRIES overrides the per-estimate min-simulations floor
    # (default 100 + 10*gap); MG_BATCH overrides the sampling chunk size (default 50). Lowering both
    # lets an epsilon sweep push total sims BELOW the usual floor while staying adaptive.
    _min_override = _os.environ.get("MG_MIN_TRIES")
    _min_override = int(_min_override) if _min_override else None
    _batch_override = _os.environ.get("MG_BATCH")
    _batch_override = int(_batch_override) if _batch_override else None
    # value floor: default replaces a 0-hit estimate with 1e-12 (log -> -27.6, a harsh penalty that
    # dominates at low sim counts). MG_JEFFREYS=1 uses the Jeffreys estimate (hits+0.5)/(n+1) instead,
    # which never returns 0 (a 0-hit at n=25 -> ~0.019 -> log ~ -3.9) and equals ~hits/n for large n.
    _jeffreys = _os.environ.get("MG_JEFFREYS") == "1"

    diagnosis_seed = instance_seed + SIMULATION_OFFSET

    policy = load_trained_model(domain_name, ml_model_name)

    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)  # instance_seed IS the block base (slot 0)
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    assert len(observations) <= MAX_STATES, (
        f"trajectory length {len(observations)} exceeds MAX_STATES {MAX_STATES}; "
        f"raise MAX_STATES in h_consts.")

    diagnosis_time_sec_start = time.time()

    # structure:
    # fault_prob_hat_for_step_and_rate[i][fault_rate][fault_key] = p_hat
    fault_prob_hat_for_step_and_rate = {}

    last_observed_index = 0
    gap_times = []
    num_gaps = 0
    num_of_observed_states = 1
    adaptive_stats = []
    # simulation-count bookkeeping for the sims-vs-rank study:
    #   sims_per_gap  -> total sims spent on each gap (summed over the 100 pairs), in gap order
    #   sims_per_pair -> total sims spent on each (fault, rate) pair (summed over gaps)
    sims_per_gap = []
    sims_per_pair = {}


    for i in range(1, len(observations)):

        if observations[i] is None:
            continue

        fault_prob_hat_for_step_and_rate[i] = {}

        num_of_observed_states += 1
        current_gap_length = i - last_observed_index

        min_tries = 100 + 10 * current_gap_length
        if _min_override is not None:
            min_tries = _min_override           # low-min adaptive: fixed floor, no gap scaling
        scale = max(1.0, (0.025 / epsilon) ** 2)

        base_max = int(2500 * scale)
        gap_bonus = int(150 * current_gap_length * scale)
        max_tries = base_max + gap_bonus

        this_batch = _batch_override if _batch_override is not None else 50
        this_epsilon = epsilon
        # fixed-budget override (sims-vs-rank study): exactly N sims per estimate
        if _fixed_tries is not None:
            min_tries = _fixed_tries
            max_tries = _fixed_tries
            this_batch = min(this_batch, _fixed_tries)
            this_epsilon = -1.0   # inert: margin can never be < negative, so N always binds

        current_gap_seed = diagnosis_seed + last_observed_index
        top_seed_offset_during_iterations = (max_tries + 50) * MAX_STATES

        assert current_gap_seed + top_seed_offset_during_iterations  < instance_seed + SEED_BLOCK, (
            f"MC seeds overflow this instance's block: top offset {current_gap_seed + top_seed_offset_during_iterations} >= "
            f"SEED_BLOCK {instance_seed + SEED_BLOCK} (epsilon={epsilon}, max_tries={max_tries}, "
            f"MAX_STATES={MAX_STATES}). Increase SEED_BLOCK (e.g. 10_000_000).")

        gap_start_time = time.time()
        gap_sims_total = 0

        for curr_fault_rate in fault_rate_candidates:

            fault_prob_hat_for_step_and_rate[i][curr_fault_rate] = {}

            for curr_fault_key in candidate_fault_modes:

                res = simulate_m_traces_adaptive_monte_carlo(
                    observations[last_observed_index],
                    observations[i],
                    current_gap_length,
                    candidate_fault_modes[curr_fault_key],
                    curr_fault_rate,
                    domain_name,
                    current_gap_seed,  # gap residue class; per-trace stride = MAX_STATES
                    simulator,
                    policy,
                    comparators[domain_name],
                    debug_print,
                    min_tries=min_tries,
                    max_tries=max_tries,
                    batch_size=this_batch,
                    epsilon=this_epsilon
                )

                if _jeffreys:
                    p_hat = (res["num_of_hits"] + 0.5) / (res["num_of_tries"] + 1)
                else:
                    p_hat = max(res["p_hat"], 1e-12)
                fault_prob_hat_for_step_and_rate[i][curr_fault_rate][curr_fault_key] = p_hat
                adaptive_stats.append(res)

                # sim-count bookkeeping (per gap, per pair)
                n_sims = res["num_of_tries"]
                gap_sims_total += n_sims
                pair_key = f"{curr_fault_key}|{curr_fault_rate}"
                sims_per_pair[pair_key] = sims_per_pair.get(pair_key, 0) + n_sims

                if res["stop_reason"] == "max_tries":
                    print(
                        f"MAX HIT | gap={res['trace_length']} "
                        f"tries={res['num_of_tries']} "
                        f"p={res['p_hat']:.4f} "
                        f"margin={res['margin']} "
                        f"fault_rate={curr_fault_rate} "
                        f"curr_fault_key={curr_fault_key}"
                    )

        gap_end_time = time.time()
        gap_times.append(gap_end_time - gap_start_time)
        sims_per_gap.append(gap_sims_total)
        num_gaps += 1
        last_observed_index = i

    # ---------------------------------------------------
    # Compute log likelihood for each fault and each rate
    # ---------------------------------------------------

    log_prob_total_per_fault_and_rate = {}

    for f in candidate_fault_modes:
        log_prob_total_per_fault_and_rate[f] = {}

        for curr_fault_rate in fault_rate_candidates:
            log_prob = 0.0

            for i in range(1, len(observations)):
                if observations[i] is None:
                    continue

                p = fault_prob_hat_for_step_and_rate[i][curr_fault_rate][f]
                log_prob += math.log(p)

            log_prob_total_per_fault_and_rate[f][curr_fault_rate] = log_prob

    # ---------------------------------------------------
    # For each fault, choose the best fault rate
    # ---------------------------------------------------

    best_logL_per_fault = {}
    best_rate_per_fault = {}

    for f in candidate_fault_modes:

        best_rate = max(
            fault_rate_candidates,
            key=lambda r: log_prob_total_per_fault_and_rate[f][r]
        )

        best_rate_per_fault[f] = best_rate
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][best_rate]

    sorted_faults = sorted(
        best_logL_per_fault.items(),
        key=lambda x: x[1],
        reverse=True
    )
    # sorted_faults: List[Tuple[fault_key, logL]]

    T = num_of_observed_states - 1
    sorted_faults_geo = [
        (fault, math.exp(logL / T))
        for fault, logL in sorted_faults
    ]



    print("Fault scores using UNKNOWN fault rate method:")
    extra_output = ""

    for fault, logL in sorted_faults:
        rate = best_rate_per_fault[fault]

        curr_output = (
            f"Fault: {fault}, "
            f"logL: {logL:.6f}, "
            f"Normalized LogL: {(logL / T):.6f}, "
            f"Exp of Normalized LogL: {math.exp(logL / T):.6f}, "
            f"Best Estimated Rate: {rate}"
        )

        print(curr_output)
        extra_output += curr_output + "\n"

    diagnosis_time_sec_end = time.time()
    diagnosis_time_sec = diagnosis_time_sec_end - diagnosis_time_sec_start
    diagnosis_time_ms = diagnosis_time_sec * 1000

    avg_gap_time = sum(gap_times) / len(gap_times) if gap_times else 0.0

    output = {}
    output["diagnosis_time_sec"] = diagnosis_time_sec
    output["diagnosis_time_ms"] = diagnosis_time_ms

    output["avg_gap_time"] = avg_gap_time
    output["num_gaps"] = num_gaps

    output["sorted_faults"] = sorted_faults
    output["sorted_faults_with_exp_val"] = sorted_faults_geo

    output["best_rate_per_fault"] = best_rate_per_fault
    output["log_prob_total_per_fault_and_rate"] = log_prob_total_per_fault_and_rate
    output["fault_rate_candidates"] = fault_rate_candidates

    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output

    total_calls = len(adaptive_stats)
    avg_tries = sum(s["num_of_tries"] for s in adaptive_stats) / total_calls
    adaptive_max_tries_avg = sum(s["max_tries"] for s in adaptive_stats) / total_calls
    adaptive_min_tries_avg = sum(s["min_tries"] for s in adaptive_stats) / total_calls
    max_hits = sum(1 for s in adaptive_stats if s["stop_reason"] == "max_tries")
    conf_hits = total_calls - max_hits

    margins = [
        s["margin"]
        for s in adaptive_stats
        if s["margin"] is not None
    ]

    avg_margin = sum(margins) / len(margins) if margins else None

    avg_p_hat = (
        sum(s["p_hat"] for s in adaptive_stats) / len(adaptive_stats)
        if adaptive_stats else None
    )

    output["adaptive_total_calls"] = total_calls
    output["adaptive_avg_real_tries"] = avg_tries

    # ---- explicit simulation-count fields for the sims-vs-rank study ----
    import json as _json
    all_tries = [s["num_of_tries"] for s in adaptive_stats]
    output["jeffreys_floor"] = _jeffreys                         # value floor used: Jeffreys vs 1e-12
    output["total_simulations"] = sum(all_tries)                 # exact total sims this diagnosis
    output["sims_count"] = len(all_tries)                        # number of (gap x pair) estimates
    output["sims_avg"] = (sum(all_tries) / len(all_tries)) if all_tries else 0
    output["sims_min"] = min(all_tries) if all_tries else 0      # min sims over all gap x pair estimates
    output["sims_max"] = max(all_tries) if all_tries else 0      # max sims over all gap x pair estimates
    output["sims_per_gap"] = _json.dumps(sims_per_gap)           # total sims per gap (summed over pairs)
    output["sims_per_pair"] = _json.dumps(sims_per_pair)         # total sims per (fault|rate) pair (summed over gaps)

    output["adaptive_max_tries_avg"] = adaptive_max_tries_avg
    output["adaptive_min_tries_avg"] = adaptive_min_tries_avg
    output["adaptive_max_stops"] = max_hits
    output["adaptive_conf_stops"] = conf_hits
    output["adaptive_max_stop_rate"] = max_hits / total_calls
    output["adaptive_ever_hit_max"] = bool(max_hits > 0)
    output["adaptive_avg_margin"] = avg_margin
    output["adaptive_avg_p_hat"] = avg_p_hat

    print("\n========= ADAPTIVE MC DEBUG =========")
    print(f"Total calls: {total_calls}")
    print(f"Avg tries: {avg_tries:.2f}")
    print(f"Confidence stops: {conf_hits}")
    print(f"Max stops: {max_hits}")
    print(f"Max stop rate: {max_hits / total_calls:.3f}")

    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN(
        debug_print,
        render_mode,
        instance_seed,
        ml_model_name,
        domain_name,
        observations,
        candidate_fault_modes,
        fault_rate_candidates,
        epsilon,
        ):
    """DEDICATED, HARDCODED brute-force with a FIXED TOTAL budget (mentor note #3), EVEN split.

    Unlike the N-per-estimate brute (the shared full diagnoser driven by MG_FIXED_TRIES=N), this one
    fixes the TOTAL number of simulations per instance at ~B, INDEPENDENT of trajectory length, by
    splitting B evenly across every (fault, rate, gap) estimate:
        G  = number of gaps in THIS trajectory
        num_estimates = F * R * G        (F candidate faults, R candidate rates)
        n  = max(1, round(B / num_estimates))     # identical sims on every estimate (no cleverness)
    Every estimate then runs EXACTLY n simulations (min=max=n, epsilon inert), so total ~= B whatever
    the gap-count. The only swept parameter is B, read from env MG_BRUTE_B. Everything else is baked in
    (Jeffreys floor on, max-over-rate scoring) to match the existing brute runs. No other env knobs.
    A separate ..._BRUTE_LENGTH function (length-weighted split) will live alongside this one.
    """
    import os as _os
    B = int(_os.environ["MG_BRUTE_B"])          # total simulation budget for this instance (swept)
    _jeffreys = True                             # hardcoded: match the existing brute (jeffreys_floor=True)

    # even split: derive the per-estimate sim count from B and this trajectory's gap-count
    F = len(candidate_fault_modes)
    R = len(fault_rate_candidates)
    G = sum(1 for _i in range(1, len(observations)) if observations[_i] is not None)
    num_estimates = F * R * G
    n_per_estimate = max(1, round(B / num_estimates)) if num_estimates else 1

    diagnosis_seed = instance_seed + SIMULATION_OFFSET

    policy = load_trained_model(domain_name, ml_model_name)

    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)  # instance_seed IS the block base (slot 0)
    S_0 = initial_obs
    assert comparators[domain_name](observations[0], S_0)

    assert len(observations) <= MAX_STATES, (
        f"trajectory length {len(observations)} exceeds MAX_STATES {MAX_STATES}; "
        f"raise MAX_STATES in h_consts.")

    diagnosis_time_sec_start = time.time()

    fault_prob_hat_for_step_and_rate = {}
    last_observed_index = 0
    gap_times = []
    num_gaps = 0
    num_of_observed_states = 1
    adaptive_stats = []
    sims_per_gap = []
    sims_per_pair = {}

    for i in range(1, len(observations)):

        if observations[i] is None:
            continue

        fault_prob_hat_for_step_and_rate[i] = {}
        num_of_observed_states += 1
        current_gap_length = i - last_observed_index

        # EVEN split: every estimate gets exactly n_per_estimate sims (epsilon inert, no gap scaling)
        min_tries = n_per_estimate
        max_tries = n_per_estimate
        this_batch = n_per_estimate   # one batch of exactly n (epsilon inert) -> no overshoot past B
        this_epsilon = -1.0

        current_gap_seed = diagnosis_seed + last_observed_index
        top_seed_offset_during_iterations = (max_tries + 50) * MAX_STATES
        assert current_gap_seed + top_seed_offset_during_iterations < instance_seed + SEED_BLOCK, (
            f"MC seeds overflow this instance's block (B={B}, n={n_per_estimate}, "
            f"MAX_STATES={MAX_STATES}). Increase SEED_BLOCK.")

        gap_start_time = time.time()
        gap_sims_total = 0

        for curr_fault_rate in fault_rate_candidates:
            fault_prob_hat_for_step_and_rate[i][curr_fault_rate] = {}
            for curr_fault_key in candidate_fault_modes:
                res = simulate_m_traces_adaptive_monte_carlo(
                    observations[last_observed_index],
                    observations[i],
                    current_gap_length,
                    candidate_fault_modes[curr_fault_key],
                    curr_fault_rate,
                    domain_name,
                    current_gap_seed,
                    simulator,
                    policy,
                    comparators[domain_name],
                    debug_print,
                    min_tries=min_tries,
                    max_tries=max_tries,
                    batch_size=this_batch,
                    epsilon=this_epsilon
                )
                if _jeffreys:
                    p_hat = (res["num_of_hits"] + 0.5) / (res["num_of_tries"] + 1)
                else:
                    p_hat = max(res["p_hat"], 1e-12)
                fault_prob_hat_for_step_and_rate[i][curr_fault_rate][curr_fault_key] = p_hat
                adaptive_stats.append(res)
                n_sims = res["num_of_tries"]
                gap_sims_total += n_sims
                pair_key = f"{curr_fault_key}|{curr_fault_rate}"
                sims_per_pair[pair_key] = sims_per_pair.get(pair_key, 0) + n_sims

        gap_end_time = time.time()
        gap_times.append(gap_end_time - gap_start_time)
        sims_per_gap.append(gap_sims_total)
        num_gaps += 1
        last_observed_index = i

    # ----- log likelihood per (fault, rate), then MAX over rate (matches existing brute) -----
    log_prob_total_per_fault_and_rate = {}
    for f in candidate_fault_modes:
        log_prob_total_per_fault_and_rate[f] = {}
        for curr_fault_rate in fault_rate_candidates:
            log_prob = 0.0
            for i in range(1, len(observations)):
                if observations[i] is None:
                    continue
                p = fault_prob_hat_for_step_and_rate[i][curr_fault_rate][f]
                log_prob += math.log(p)
            log_prob_total_per_fault_and_rate[f][curr_fault_rate] = log_prob

    best_logL_per_fault = {}
    best_rate_per_fault = {}
    for f in candidate_fault_modes:
        best_rate = max(fault_rate_candidates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = best_rate
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][best_rate]

    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    T = num_of_observed_states - 1
    sorted_faults_geo = [(fault, math.exp(logL / T)) for fault, logL in sorted_faults]

    extra_output = ""
    for fault, logL in sorted_faults:
        rate = best_rate_per_fault[fault]
        extra_output += (f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {rate}\n")

    diagnosis_time_sec = time.time() - diagnosis_time_sec_start
    avg_gap_time = sum(gap_times) / len(gap_times) if gap_times else 0.0

    output = {}
    output["diagnosis_time_sec"] = diagnosis_time_sec
    output["diagnosis_time_ms"] = diagnosis_time_sec * 1000
    output["avg_gap_time"] = avg_gap_time
    output["num_gaps"] = num_gaps
    output["sorted_faults"] = sorted_faults
    output["sorted_faults_with_exp_val"] = sorted_faults_geo
    output["best_rate_per_fault"] = best_rate_per_fault
    output["log_prob_total_per_fault_and_rate"] = log_prob_total_per_fault_and_rate
    output["fault_rate_candidates"] = fault_rate_candidates
    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output

    total_calls = len(adaptive_stats)
    avg_tries = sum(s["num_of_tries"] for s in adaptive_stats) / total_calls if total_calls else 0
    output["adaptive_total_calls"] = total_calls
    output["adaptive_avg_real_tries"] = avg_tries

    import json as _json
    all_tries = [s["num_of_tries"] for s in adaptive_stats]
    output["jeffreys_floor"] = _jeffreys
    output["total_simulations"] = sum(all_tries)
    output["sims_count"] = len(all_tries)
    output["sims_avg"] = (sum(all_tries) / len(all_tries)) if all_tries else 0
    output["sims_min"] = min(all_tries) if all_tries else 0
    output["sims_max"] = max(all_tries) if all_tries else 0
    output["sims_per_gap"] = _json.dumps(sims_per_gap)
    output["sims_per_pair"] = _json.dumps(sims_per_pair)

    # ---- total-budget brute fields (even split) ----
    output["budget_total_requested"] = B
    output["budget_split"] = "even"
    output["budget_per_estimate_n"] = n_per_estimate
    output["budget_num_estimates"] = num_estimates

    return output


# =====================================================================================
# brute_even_mis : BRUTE_EVEN with Multiple-Importance-Sampling (balance-heuristic) RE-SCORING.
# Sampling is byte-for-byte identical to BRUTE_EVEN (same rollouts, same seeds, same budget).
# The ONLY change is the gap-probability estimator used for the final fault score:
#   baseline : p_hat(f,r,g) = (hits_r + 0.5)/(n + 1)          -- each rate uses only its own samples
#   MIS      : p_hat(f,r,g) = sum_i H_i c_r(K_i,N_i) / sum_j n_j c_{r_j}(K_i,N_i)
#              pooling EVERY rate's recorded rollouts for the same (fault,gap), re-weighted to r.
# Both rankings are produced from the identical recorded rollouts; MIS is the primary ranking
# (-> real_fault_rank), the baseline ranking is stored for an in-run fairness cross-check.
# =====================================================================================

_NEG_INF = float("-inf")


def _log_c_rate(rho, K, N):
    """log of c_rho(K,N) = rho^N (1-rho)^(K-N), with the degenerate boundaries handled (0^0=1)."""
    if rho <= 0.0:
        return 0.0 if N == 0 else _NEG_INF          # c_0 = [N==0]
    if rho >= 1.0:
        return 0.0 if N == K else _NEG_INF          # c_1 = [N==K]
    return N * math.log(rho) + (K - N) * math.log1p(-rho)


def _logsumexp(vals):
    m = max(vals)
    if m == _NEG_INF:
        return _NEG_INF
    s = 0.0
    for v in vals:
        s += math.exp(v - m)
    return m + math.log(s)


def execute_one_trace_counted(starting_state,
                              trace_length,
                              fault_mode,
                              fault_rate,
                              domain_name,
                              instance_seed,
                              rng,
                              simulator,
                              model,
                              debug_print):
    """IDENTICAL rollout to execute_one_trace (same rng consumption, same trajectory), but also
    returns K = number of executed steps (coins thrown) and N = number of coin-FIRES
    (random_val < fault_rate), including fires that did not change the action. Counting consumes
    no RNG, so the produced trajectory is bit-for-bit the same as execute_one_trace."""
    initial_obs, _ = simulator.reset(seed=instance_seed)
    simulator.set_state(starting_state)
    done = False
    trunc = False
    exec_len = 1
    obs = starting_state
    K = 0
    N = 0

    while not done and not trunc and exec_len <= trace_length:
        healthy_action, _ = model.predict(refiners[domain_name](obs),
                                          deterministic=DETERMINISTIC)
        healthy_action = int(healthy_action)

        random_val = rng.random()
        K += 1
        if random_val < fault_rate:
            N += 1
            faulty_action = fault_mode(healthy_action)
        else:
            faulty_action = healthy_action

        obs, reward, done, trunc, info = simulator.step(faulty_action)
        exec_len += 1

    return obs, K, N


def simulate_m_traces_mc_recorded(starting_state, observed_next_state, trace_length,
                                  fault_mode, fault_rate,
                                  domain_name, instance_seed,
                                  simulator, model, comparator, debug_print,
                                  min_tries=100,
                                  max_tries=2000,
                                  batch_size=50,
                                  epsilon=0.02):
    """Recording twin of simulate_m_traces_adaptive_monte_carlo: SAME seeding / loop / stop logic,
    so the rollouts match exactly, but it additionally records per-rollout (K, N, H) in `samples`.
    H = 1 if the rollout reproduced the observed gap end-state, else 0."""
    curr_num_of_tries = 0
    num_of_hits = 0
    margin = None
    curr_sim_seed = instance_seed
    samples = []

    rng = random.Random()

    while True:
        for i in range(batch_size):
            rng.seed(curr_sim_seed)
            sim_next_state, K, N = execute_one_trace_counted(starting_state, trace_length,
                                                             fault_mode, fault_rate,
                                                             domain_name, curr_sim_seed, rng,
                                                             simulator, model, debug_print)
            H = 1 if comparator(sim_next_state, observed_next_state) else 0
            num_of_hits += H
            samples.append((K, N, H))
            curr_sim_seed += MAX_STATES

        curr_num_of_tries += batch_size
        p_hat = num_of_hits / curr_num_of_tries

        if curr_num_of_tries >= min_tries:
            error = math.sqrt(p_hat * (1.0 - p_hat) / curr_num_of_tries)
            margin = 1.96 * error
            if margin < epsilon:
                break

        if curr_num_of_tries >= max_tries:
            break

    return {
        "min_tries": min_tries,
        "max_tries": max_tries,
        "num_of_hits": num_of_hits,
        "num_of_tries": curr_num_of_tries,
        "p_hat": p_hat,
        "margin": margin if curr_num_of_tries >= min_tries else None,
        "stop_reason": "confidence" if curr_num_of_tries < max_tries else "max_tries",
        "trace_length": trace_length,
        "samples": samples,
    }


def fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS(
        debug_print,
        render_mode,
        instance_seed,
        ml_model_name,
        domain_name,
        observations,
        candidate_fault_modes,
        fault_rate_candidates,
        epsilon,
        ):
    """BRUTE_EVEN sampling (unchanged), MIS balance-heuristic re-scoring. See header block above.

    Only env knob is the total budget B (MG_BRUTE_B), identical to BRUTE_EVEN. The MIS estimate
    pools, per (fault, gap), the recorded (K,N,H) of ALL rates in fault_rate_candidates and
    re-weights to each target rate in the SAME grid (no rate 0 added -> grid is {0.1..1.0}).
    """
    import os as _os
    import json as _json
    B = int(_os.environ["MG_BRUTE_B"])
    _jeffreys = True
    LOG_FLOOR = 1e-12                               # guards log() only; Jeffreys keeps values well above it

    F = len(candidate_fault_modes)
    R = len(fault_rate_candidates)
    G = sum(1 for _i in range(1, len(observations)) if observations[_i] is not None)
    num_estimates = F * R * G
    n_per_estimate = max(1, round(B / num_estimates)) if num_estimates else 1
    log_n = math.log(n_per_estimate)

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    S_0 = initial_obs
    assert comparators[domain_name](observations[0], S_0)
    assert len(observations) <= MAX_STATES, (
        f"trajectory length {len(observations)} exceeds MAX_STATES {MAX_STATES}; "
        f"raise MAX_STATES in h_consts.")

    diagnosis_time_sec_start = time.time()

    # final per-gap scalar estimates: [i][rate][fault] -> p_hat  (raw samples discarded per gap)
    baseline_phat = {}
    mis_phat = {}
    last_observed_index = 0
    gap_times = []
    num_gaps = 0
    num_of_observed_states = 1
    adaptive_stats = []
    sims_per_gap = []
    sims_per_pair = {}
    ess_values = []                                 # ESS per (gap,fault,target-rate) MIS estimate
    mis_raw_gt1 = 0                                 # #raw MIS estimates > 1.0 (reported, not clipped)
    mis_raw_zero = 0                                # #raw MIS estimates == 0.0 (need the floor)
    mis_estimate_count = 0

    rates = list(fault_rate_candidates)

    # ----- opt-in persistence of the (K,N)->(total,hits) sufficient statistics (MG_IS_DATA_DIR) -----
    # These stats are everything any rate-reweighting estimator needs (plain MC, origin-specific IS,
    # balance-heuristic MIS), so future estimators can be tested WITHOUT re-running simulations.
    # Bounded by gap geometry, not by budget. Unset env -> nothing written.
    _is_data_dir = _os.environ.get("MG_IS_DATA_DIR")
    is_store = {} if _is_data_dir else None          # is_store[fault][gap_idx][r_origin] = {(K,N):[tot,hits]}
    gaps_meta = []

    for i in range(1, len(observations)):
        if observations[i] is None:
            continue

        baseline_phat[i] = {r: {} for r in rates}
        mis_phat[i] = {r: {} for r in rates}
        num_of_observed_states += 1
        current_gap_length = i - last_observed_index

        min_tries = n_per_estimate
        max_tries = n_per_estimate
        this_batch = n_per_estimate
        this_epsilon = -1.0

        current_gap_seed = diagnosis_seed + last_observed_index
        top_seed_offset_during_iterations = (max_tries + 50) * MAX_STATES
        assert current_gap_seed + top_seed_offset_during_iterations < instance_seed + SEED_BLOCK, (
            f"MC seeds overflow this instance's block (B={B}, n={n_per_estimate}, "
            f"MAX_STATES={MAX_STATES}). Increase SEED_BLOCK.")

        gap_start_time = time.time()
        gap_sims_total = 0

        # per-gap (K,N)->[total,hits] histograms per (fault, rate); raw sample lists freed immediately.
        gidx = num_gaps
        hist_fr = {f: {} for f in candidate_fault_modes}

        for curr_fault_rate in rates:
            for curr_fault_key in candidate_fault_modes:
                res = simulate_m_traces_mc_recorded(
                    observations[last_observed_index],
                    observations[i],
                    current_gap_length,
                    candidate_fault_modes[curr_fault_key],
                    curr_fault_rate,
                    domain_name,
                    current_gap_seed,
                    simulator,
                    policy,
                    comparators[domain_name],
                    debug_print,
                    min_tries=min_tries,
                    max_tries=max_tries,
                    batch_size=this_batch,
                    epsilon=this_epsilon,
                )
                # collapse the per-rollout (K,N,H) to a (K,N)->[total,hits] histogram (sufficient
                # statistic for every rate-reweighting estimator); the full sample list is dropped.
                h = {}
                for (K, N, H) in res["samples"]:
                    cell = h.get((K, N))
                    if cell is None:
                        cell = [0, 0]
                        h[(K, N)] = cell
                    cell[0] += 1
                    cell[1] += H
                hist_fr[curr_fault_key][curr_fault_rate] = h
                # ----- baseline (own-samples Jeffreys) : identical to BRUTE_EVEN -----
                if _jeffreys:
                    p_hat = (res["num_of_hits"] + 0.5) / (res["num_of_tries"] + 1)
                else:
                    p_hat = max(res["p_hat"], 1e-12)
                baseline_phat[i][curr_fault_rate][curr_fault_key] = p_hat
                adaptive_stats.append(res)
                n_sims = res["num_of_tries"]
                gap_sims_total += n_sims
                pair_key = f"{curr_fault_key}|{curr_fault_rate}"
                sims_per_pair[pair_key] = sims_per_pair.get(pair_key, 0) + n_sims

        # ----- MIS re-scoring from the (K,N) histograms (grouping is EXACT: weight constant per cell) -----
        for f in candidate_fault_modes:
            # union of cells across origin rates, with per-cell summed (total, hits)
            cells = {}
            for r in rates:
                for kn, c in hist_fr[f][r].items():
                    cc = cells.get(kn)
                    if cc is None:
                        cc = [0, 0]
                        cells[kn] = cc
                    cc[0] += c[0]
                    cc[1] += c[1]
            # mixture log-denominator per cell: log( sum_j n_j c_{r_j}(K,N) ), n_j = n_per_estimate all j
            logden = {kn: _logsumexp([log_n + _log_c_rate(rj, kn[0], kn[1]) for rj in rates]) for kn in cells}
            for r_t in rates:
                num = 0.0
                sw = 0.0
                sw2 = 0.0
                for kn, (tot, hit) in cells.items():
                    ld = logden[kn]
                    if ld == _NEG_INF:
                        continue
                    w = math.exp(_log_c_rate(r_t, kn[0], kn[1]) - ld)
                    sw += tot * w
                    sw2 += tot * w * w
                    num += hit * w
                mis_phat[i][r_t][f] = num
                mis_estimate_count += 1
                if num > 1.0:
                    mis_raw_gt1 += 1
                if num == 0.0:
                    mis_raw_zero += 1
                if sw2 > 0.0:
                    ess_values.append((sw * sw) / sw2)
            if is_store is not None:
                is_store.setdefault(f, {})[gidx] = {
                    r: [[kn[0], kn[1], c[0], c[1]] for kn, c in hist_fr[f][r].items()] for r in rates
                }

        if is_store is not None:
            gaps_meta.append({"gap_index": gidx, "start": last_observed_index,
                              "end": i, "length": current_gap_length})
        del hist_fr
        gap_end_time = time.time()
        gap_times.append(gap_end_time - gap_start_time)
        sims_per_gap.append(gap_sims_total)
        num_gaps += 1
        last_observed_index = i

    def _score_and_rank(phat_table, jeffreys_point):
        # jeffreys_point=False : values are ALREADY Jeffreys (baseline) -> log directly.
        # jeffreys_point=True  : values are raw MIS point estimates -> apply the SAME Jeffreys
        #   smoothing as the baseline, with the SAME per-estimate n, so zero/one boundaries and the
        #   score range [0.5/(n+1), (n+0.5)/(n+1)] match baseline exactly. Only the estimator differs.
        logL = {}
        for f in candidate_fault_modes:
            logL[f] = {}
            for r in rates:
                s = 0.0
                for i in range(1, len(observations)):
                    if observations[i] is None:
                        continue
                    p = phat_table[i][r][f]
                    if jeffreys_point:
                        p_clip = min(max(p, 0.0), 1.0)
                        p = (p_clip * n_per_estimate + 0.5) / (n_per_estimate + 1)
                    p = min(max(p, LOG_FLOOR), 1.0)
                    s += math.log(p)
                logL[f][r] = s
        best_rate = {}
        best_logL = {}
        for f in candidate_fault_modes:
            br = max(rates, key=lambda r: logL[f][r])
            best_rate[f] = br
            best_logL[f] = logL[f][br]
        ranked = sorted(best_logL.items(), key=lambda x: x[1], reverse=True)
        return ranked, best_rate, best_logL, logL

    mis_sorted, mis_best_rate, mis_best_logL, mis_logL = _score_and_rank(mis_phat, jeffreys_point=True)
    base_sorted, base_best_rate, base_best_logL, _base_logL = _score_and_rank(baseline_phat, jeffreys_point=False)

    # primary ranking = MIS
    sorted_faults = mis_sorted
    best_rate_per_fault = mis_best_rate
    T = num_of_observed_states - 1
    sorted_faults_geo = [(fault, math.exp(logL / T)) for fault, logL in sorted_faults]

    extra_output = ""
    for fault, logL in sorted_faults:
        rate = best_rate_per_fault[fault]
        extra_output += (f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {rate}\n")

    diagnosis_time_sec = time.time() - diagnosis_time_sec_start
    avg_gap_time = sum(gap_times) / len(gap_times) if gap_times else 0.0

    output = {}
    output["diagnosis_time_sec"] = diagnosis_time_sec
    output["diagnosis_time_ms"] = diagnosis_time_sec * 1000
    output["avg_gap_time"] = avg_gap_time
    output["num_gaps"] = num_gaps
    output["sorted_faults"] = sorted_faults                 # MIS (primary -> real_fault_rank)
    output["sorted_faults_with_exp_val"] = sorted_faults_geo
    output["best_rate_per_fault"] = best_rate_per_fault
    output["log_prob_total_per_fault_and_rate"] = mis_logL
    output["fault_rate_candidates"] = fault_rate_candidates
    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output

    # ----- baseline ranking from the SAME rollouts (in-run fairness cross-check) -----
    output["baseline_sorted_faults"] = base_sorted
    output["baseline_best_rate_per_fault"] = base_best_rate

    total_calls = len(adaptive_stats)
    avg_tries = sum(s["num_of_tries"] for s in adaptive_stats) / total_calls if total_calls else 0
    output["adaptive_total_calls"] = total_calls
    output["adaptive_avg_real_tries"] = avg_tries

    all_tries = [s["num_of_tries"] for s in adaptive_stats]
    output["jeffreys_floor"] = _jeffreys
    output["total_simulations"] = sum(all_tries)
    output["sims_count"] = len(all_tries)
    output["sims_avg"] = (sum(all_tries) / len(all_tries)) if all_tries else 0
    output["sims_min"] = min(all_tries) if all_tries else 0
    output["sims_max"] = max(all_tries) if all_tries else 0
    output["sims_per_gap"] = _json.dumps(sims_per_gap)
    output["sims_per_pair"] = _json.dumps(sims_per_pair)

    # ----- total-budget fields -----
    output["budget_total_requested"] = B
    output["budget_split"] = "even_mis"
    output["budget_per_estimate_n"] = n_per_estimate
    output["budget_num_estimates"] = num_estimates

    # ----- MIS diagnostics -----
    output["mis_estimator"] = "balance_heuristic"
    output["mis_num_references"] = R
    output["mis_mean_ess"] = (sum(ess_values) / len(ess_values)) if ess_values else 0.0
    output["mis_min_ess"] = min(ess_values) if ess_values else 0.0
    output["mis_estimate_count"] = mis_estimate_count
    output["mis_raw_gt1_count"] = mis_raw_gt1           # raw estimate > 1.0 (reported, not silenced)
    output["mis_raw_zero_count"] = mis_raw_zero         # raw estimate == 0.0 (handled by matched Jeffreys)
    output["mis_score_transform"] = "jeffreys_point_n"  # (clip01*n+0.5)/(n+1), same n & range as baseline
    output["mis_log_floor"] = LOG_FLOOR
    output["mis_pooled_per_estimate"] = R * n_per_estimate

    # ----- persist the (K,N) sufficient statistics to disk (opt-in via MG_IS_DATA_DIR) -----
    # One gzipped JSON per instance. cells = [K, N, total_sims, hits] per (fault, gap, origin-rate);
    # lets any future estimator (MC / origin-specific IS / balance-MIS) be recomputed WITHOUT re-running.
    if is_store is not None:
        import gzip as _gzip
        import hashlib as _hashlib
        _os.makedirs(_is_data_dir, exist_ok=True)
        obs_sig = _hashlib.sha1(repr(observations).encode()).hexdigest()[:10]
        fname = (f"is_seed{instance_seed}_obs{len(observations)}_"
                 f"vis{num_of_observed_states}_B{B}_{obs_sig}.json.gz")
        fpath = _os.path.join(_is_data_dir, fname)
        payload = {
            "schema": "is_sufficient_stats_v1",
            "note": "data[fault][gap][origin_rate] = list of [K, N, total_sims, hits]; "
                    "sufficient for MC / origin-specific IS / balance-heuristic MIS (no reruns needed).",
            "instance_seed": instance_seed,
            "budget_B": B,
            "n_per_estimate": n_per_estimate,
            "num_estimates": num_estimates,
            "rates": rates,
            "obs_len": len(observations),
            "num_observed_states": num_of_observed_states,
            "obs_sig": obs_sig,
            "gaps": gaps_meta,
            "faults": list(candidate_fault_modes.keys()),
            "data": {
                str(f): {str(g): {str(r): cells for r, cells in per_r.items()}
                         for g, per_r in per_g.items()}
                for f, per_g in is_store.items()
            },
        }
        with _gzip.open(fpath, "wt", encoding="utf-8") as _fh:
            _json.dump(payload, _fh)
        output["is_data_file"] = fpath
        output["is_data_cells"] = sum(len(cells) for per_g in is_store.values()
                                      for per_r in per_g.values() for cells in per_r.values())

    return output


# =====================================================================================
# brute_even_mis_sub : like BRUTE_EVEN_MIS, but the sampling budget is spent ONLY on a
# SUBSET of reference rates (env MG_MIS_SAMPLE_RATES, e.g. "0.1,0.5,0.9"). The FULL budget B
# is split across just those references (each gets ~3.3x more sims than the 10-rate brute),
# then balance-heuristic MIS re-weights the pooled subset to score ALL target rates
# (fault_rate_candidates, the full {0.1..1.0} grid), max-over-rate. So: sample 3 rates fully,
# diagnose over 10. Distinct from the offline 3-ref re-score (which sampled all 10 at B/10 and
# only pooled 3): here the 3 references actually RECEIVE the whole budget.
# Compare against the standalone brute_even (all-10 sampling) run, paired by instance.
# =====================================================================================

def fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS_SUB(
        debug_print,
        render_mode,
        instance_seed,
        ml_model_name,
        domain_name,
        observations,
        candidate_fault_modes,
        fault_rate_candidates,
        epsilon,
        ):
    """BRUTE_EVEN sampling restricted to the SUBSET of reference rates in MG_MIS_SAMPLE_RATES
    (full budget B split across just those), MIS-reweighted to ALL target rates
    (fault_rate_candidates), max-over-rate scoring. If MG_MIS_SAMPLE_RATES is unset it falls back
    to sampling every target rate (== plain brute_even_mis). Budget knob: MG_BRUTE_B.
    """
    import os as _os
    import json as _json
    B = int(_os.environ["MG_BRUTE_B"])
    _jeffreys = True
    LOG_FLOOR = 1e-12

    target_rates = list(fault_rate_candidates)                      # the 10-rate diagnosis grid
    # sampling references: parse env subset; default = every target rate (plain brute_even_mis).
    # Accept comma / underscore / semicolon / space as separators -- sbatch --export splits VALUES on
    # commas, so the cluster passes an underscore-delimited list (e.g. "0.1_0.5_0.9") to stay intact.
    import re as _re
    _raw = _os.environ.get("MG_MIS_SAMPLE_RATES", "").strip()
    if _raw:
        sample_rates = [float(x) for x in _re.split(r"[,_;\s]+", _raw) if x != ""]
    else:
        sample_rates = list(target_rates)
    S = len(sample_rates)

    F = len(candidate_fault_modes)
    G = sum(1 for _i in range(1, len(observations)) if observations[_i] is not None)
    num_estimates = F * S * G                                       # SAMPLING cost uses S references
    n_per_estimate = max(1, round(B / num_estimates)) if num_estimates else 1
    log_n = math.log(n_per_estimate)

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    S_0 = initial_obs
    assert comparators[domain_name](observations[0], S_0)
    assert len(observations) <= MAX_STATES, (
        f"trajectory length {len(observations)} exceeds MAX_STATES {MAX_STATES}; "
        f"raise MAX_STATES in h_consts.")

    diagnosis_time_sec_start = time.time()

    baseline_phat = {}                                             # over SAMPLED rates (restricted brute)
    mis_phat = {}                                                  # over ALL target rates
    last_observed_index = 0
    gap_times = []
    num_gaps = 0
    num_of_observed_states = 1
    adaptive_stats = []
    sims_per_gap = []
    sims_per_pair = {}
    ess_values = []
    mis_raw_gt1 = 0
    mis_raw_zero = 0
    mis_estimate_count = 0

    _is_data_dir = _os.environ.get("MG_IS_DATA_DIR")
    is_store = {} if _is_data_dir else None
    gaps_meta = []

    for i in range(1, len(observations)):
        if observations[i] is None:
            continue

        baseline_phat[i] = {r: {} for r in sample_rates}
        mis_phat[i] = {r: {} for r in target_rates}
        num_of_observed_states += 1
        current_gap_length = i - last_observed_index

        min_tries = n_per_estimate
        max_tries = n_per_estimate
        this_batch = n_per_estimate
        this_epsilon = -1.0

        current_gap_seed = diagnosis_seed + last_observed_index
        top_seed_offset_during_iterations = (max_tries + 50) * MAX_STATES
        assert current_gap_seed + top_seed_offset_during_iterations < instance_seed + SEED_BLOCK, (
            f"MC seeds overflow this instance's block (B={B}, n={n_per_estimate}, "
            f"MAX_STATES={MAX_STATES}). Increase SEED_BLOCK.")

        gap_start_time = time.time()
        gap_sims_total = 0
        gidx = num_gaps
        hist_fr = {f: {} for f in candidate_fault_modes}

        for curr_fault_rate in sample_rates:                       # SAMPLE only the subset
            for curr_fault_key in candidate_fault_modes:
                res = simulate_m_traces_mc_recorded(
                    observations[last_observed_index],
                    observations[i],
                    current_gap_length,
                    candidate_fault_modes[curr_fault_key],
                    curr_fault_rate,
                    domain_name,
                    current_gap_seed,
                    simulator,
                    policy,
                    comparators[domain_name],
                    debug_print,
                    min_tries=min_tries,
                    max_tries=max_tries,
                    batch_size=this_batch,
                    epsilon=this_epsilon,
                )
                h = {}
                for (K, N, H) in res["samples"]:
                    cell = h.get((K, N))
                    if cell is None:
                        cell = [0, 0]
                        h[(K, N)] = cell
                    cell[0] += 1
                    cell[1] += H
                hist_fr[curr_fault_key][curr_fault_rate] = h
                if _jeffreys:
                    p_hat = (res["num_of_hits"] + 0.5) / (res["num_of_tries"] + 1)
                else:
                    p_hat = max(res["p_hat"], 1e-12)
                baseline_phat[i][curr_fault_rate][curr_fault_key] = p_hat
                adaptive_stats.append(res)
                n_sims = res["num_of_tries"]
                gap_sims_total += n_sims
                pair_key = f"{curr_fault_key}|{curr_fault_rate}"
                sims_per_pair[pair_key] = sims_per_pair.get(pair_key, 0) + n_sims

        # ----- MIS: pool the SAMPLED references, re-weight to ALL target rates -----
        for f in candidate_fault_modes:
            cells = {}
            for r in sample_rates:
                for kn, c in hist_fr[f][r].items():
                    cc = cells.get(kn)
                    if cc is None:
                        cc = [0, 0]
                        cells[kn] = cc
                    cc[0] += c[0]
                    cc[1] += c[1]
            # mixture log-denominator over the SAMPLED references (n_j = n_per_estimate each)
            logden = {kn: _logsumexp([log_n + _log_c_rate(rj, kn[0], kn[1]) for rj in sample_rates])
                      for kn in cells}
            for r_t in target_rates:
                num = 0.0
                sw = 0.0
                sw2 = 0.0
                for kn, (tot, hit) in cells.items():
                    ld = logden[kn]
                    if ld == _NEG_INF:
                        continue
                    w = math.exp(_log_c_rate(r_t, kn[0], kn[1]) - ld)
                    sw += tot * w
                    sw2 += tot * w * w
                    num += hit * w
                mis_phat[i][r_t][f] = num
                mis_estimate_count += 1
                if num > 1.0:
                    mis_raw_gt1 += 1
                if num == 0.0:
                    mis_raw_zero += 1
                if sw2 > 0.0:
                    ess_values.append((sw * sw) / sw2)
            if is_store is not None:
                is_store.setdefault(f, {})[gidx] = {
                    r: [[kn[0], kn[1], c[0], c[1]] for kn, c in hist_fr[f][r].items()]
                    for r in sample_rates
                }

        if is_store is not None:
            gaps_meta.append({"gap_index": gidx, "start": last_observed_index,
                              "end": i, "length": current_gap_length})
        del hist_fr
        gap_end_time = time.time()
        gap_times.append(gap_end_time - gap_start_time)
        sims_per_gap.append(gap_sims_total)
        num_gaps += 1
        last_observed_index = i

    def _score_and_rank(phat_table, rate_list, jeffreys_point):
        logL = {}
        for f in candidate_fault_modes:
            logL[f] = {}
            for r in rate_list:
                s = 0.0
                for i in range(1, len(observations)):
                    if observations[i] is None:
                        continue
                    p = phat_table[i][r][f]
                    if jeffreys_point:
                        p_clip = min(max(p, 0.0), 1.0)
                        p = (p_clip * n_per_estimate + 0.5) / (n_per_estimate + 1)
                    p = min(max(p, LOG_FLOOR), 1.0)
                    s += math.log(p)
                logL[f][r] = s
        best_rate = {}
        best_logL = {}
        for f in candidate_fault_modes:
            br = max(rate_list, key=lambda r: logL[f][r])
            best_rate[f] = br
            best_logL[f] = logL[f][br]
        ranked = sorted(best_logL.items(), key=lambda x: x[1], reverse=True)
        return ranked, best_rate, best_logL, logL

    mis_sorted, mis_best_rate, mis_best_logL, mis_logL = _score_and_rank(
        mis_phat, target_rates, jeffreys_point=True)
    base_sorted, base_best_rate, base_best_logL, _base_logL = _score_and_rank(
        baseline_phat, sample_rates, jeffreys_point=False)

    sorted_faults = mis_sorted
    best_rate_per_fault = mis_best_rate
    T = num_of_observed_states - 1
    sorted_faults_geo = [(fault, math.exp(logL / T)) for fault, logL in sorted_faults]

    extra_output = ""
    for fault, logL in sorted_faults:
        rate = best_rate_per_fault[fault]
        extra_output += (f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {rate}\n")

    diagnosis_time_sec = time.time() - diagnosis_time_sec_start
    avg_gap_time = sum(gap_times) / len(gap_times) if gap_times else 0.0

    output = {}
    output["diagnosis_time_sec"] = diagnosis_time_sec
    output["diagnosis_time_ms"] = diagnosis_time_sec * 1000
    output["avg_gap_time"] = avg_gap_time
    output["num_gaps"] = num_gaps
    output["sorted_faults"] = sorted_faults
    output["sorted_faults_with_exp_val"] = sorted_faults_geo
    output["best_rate_per_fault"] = best_rate_per_fault
    output["log_prob_total_per_fault_and_rate"] = mis_logL
    output["fault_rate_candidates"] = fault_rate_candidates
    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output

    output["baseline_sorted_faults"] = base_sorted                 # restricted brute (subset-sampled)
    output["baseline_best_rate_per_fault"] = base_best_rate

    total_calls = len(adaptive_stats)
    avg_tries = sum(s["num_of_tries"] for s in adaptive_stats) / total_calls if total_calls else 0
    output["adaptive_total_calls"] = total_calls
    output["adaptive_avg_real_tries"] = avg_tries

    all_tries = [s["num_of_tries"] for s in adaptive_stats]
    output["jeffreys_floor"] = _jeffreys
    output["total_simulations"] = sum(all_tries)
    output["sims_count"] = len(all_tries)
    output["sims_avg"] = (sum(all_tries) / len(all_tries)) if all_tries else 0
    output["sims_min"] = min(all_tries) if all_tries else 0
    output["sims_max"] = max(all_tries) if all_tries else 0
    output["sims_per_gap"] = _json.dumps(sims_per_gap)
    output["sims_per_pair"] = _json.dumps(sims_per_pair)

    output["budget_total_requested"] = B
    output["budget_split"] = "even_mis_sub"
    output["budget_per_estimate_n"] = n_per_estimate
    output["budget_num_estimates"] = num_estimates

    output["mis_estimator"] = "balance_heuristic"
    output["mis_sample_rates"] = _json.dumps(sample_rates)          # the SAMPLED references
    output["mis_target_rates"] = _json.dumps(target_rates)          # the scored targets (all 10)
    output["mis_num_references"] = S
    output["mis_num_targets"] = len(target_rates)
    output["mis_mean_ess"] = (sum(ess_values) / len(ess_values)) if ess_values else 0.0
    output["mis_min_ess"] = min(ess_values) if ess_values else 0.0
    output["mis_estimate_count"] = mis_estimate_count
    output["mis_raw_gt1_count"] = mis_raw_gt1
    output["mis_raw_zero_count"] = mis_raw_zero
    output["mis_score_transform"] = "jeffreys_point_n"
    output["mis_log_floor"] = LOG_FLOOR
    output["mis_pooled_per_estimate"] = S * n_per_estimate

    if is_store is not None:
        import gzip as _gzip
        import hashlib as _hashlib
        _os.makedirs(_is_data_dir, exist_ok=True)
        obs_sig = _hashlib.sha1(repr(observations).encode()).hexdigest()[:10]
        fname = (f"is_seed{instance_seed}_obs{len(observations)}_"
                 f"vis{num_of_observed_states}_B{B}_{obs_sig}.json.gz")
        fpath = _os.path.join(_is_data_dir, fname)
        payload = {
            "schema": "is_sufficient_stats_v1",
            "note": "data[fault][gap][origin_rate] = list of [K, N, total_sims, hits]; "
                    "origin rates here are the SAMPLED subset (MG_MIS_SAMPLE_RATES).",
            "instance_seed": instance_seed,
            "budget_B": B,
            "n_per_estimate": n_per_estimate,
            "num_estimates": num_estimates,
            "rates": sample_rates,
            "target_rates": target_rates,
            "obs_len": len(observations),
            "num_observed_states": num_of_observed_states,
            "obs_sig": obs_sig,
            "gaps": gaps_meta,
            "faults": list(candidate_fault_modes.keys()),
            "data": {
                str(f): {str(g): {str(r): cells for r, cells in per_r.items()}
                         for g, per_r in per_g.items()}
                for f, per_g in is_store.items()
            },
        }
        with _gzip.open(fpath, "wt", encoding="utf-8") as _fh:
            _json.dump(payload, _fh)
        output["is_data_file"] = fpath
        output["is_data_cells"] = sum(len(cells) for per_g in is_store.values()
                                      for per_r in per_g.values() for cells in per_r.values())

    return output


# =====================================================================================
# brute_even_mis_adaptive_ess : same total budget B and per-(fault,gap) budget M = B/(F*G) as
# brute_even / sub3, but the M rollouts are allocated across the 10 reference rates ADAPTIVELY by
# Effective Sample Size (ESS). Each round we pick r_next = argmin_r ESS(r) -- the target rate the
# current balance-heuristic MIS pool informs LEAST (is "thirstiest") -- and draw a batch there, then
# recompute ESS. A small spanning init {0.1,0.5,0.9} (one batch each, the SAME anchors as sub3) makes
# ESS well-defined over the whole grid; after that selection is PURE ESS (no likelihood / argmax /
# UCB term). Final scoring is identical to sub3: balance-heuristic MIS p_hat at all 10 target rates,
# matched Jeffreys (same per-estimate n = M/3 as sub3, so scores are on an identical scale),
# max-over-rate. The ONLY intended difference from sub3 is how the per-(fault,gap) budget is split
# across rates -- here data-adaptive instead of fixed-even on 3 rates. Budget knob: MG_BRUTE_B.
#
# Adaptive-MIS validity: the counts n_j are random (depend on earlier samples via ESS), so the
# fixed-allocation balance heuristic is not automatically unbiased. We use the DETERMINISTIC-MIXTURE /
# AMIS estimator: the denominator sum_j n_j c_{r_j}(K,N) uses the FINAL realized counts n_j, and every
# pooled sample is weighted by that full realized mixture. This is the standard consistent AMIS form
# (Cornuet et al. 2012, "Adaptive Multiple Importance Sampling"); finite-sample bias is second-order
# and vanishes as M grows. Selection ESS depends only on (K,N) (coin-fire counts), NEVER on the hit
# outcome H being estimated, so selection does not peek at the target quantity.
#
# Seeding: unit-stride, caller-managed per-rollout seeds (gap_base + rollout_index), one disjoint
# block of size M per gap, reused across faults (CRN across faults). Unit stride (not the legacy
# MAX_STATES stride) is required because the worst-case single-rate allocation can be ~B/F; each
# rollout fully reseeds its RNG, so unit-stride integer seeds give independent replicates. Total
# per-instance span = G*M ~ B/F << SEED_BLOCK.
# =====================================================================================

def _adaptive_ess_per_rate(hist, counts, rates):
    """ESS(r) for every target rate r from the current pooled (K,N)->[tot,hits] histogram and the
    realized per-rate counts. Balance-heuristic weights w_i(r) = c_r(x_i) / sum_j n_j c_{r_j}(x_i);
    ESS(r) = (sum_i w_i)^2 / sum_i w_i^2. No supporting mass -> 0.0 (== maximally thirsty, gets picked).
    Depends ONLY on (K,N), not on hits, so adaptive selection never conditions on the estimated H."""
    active = [(rj, math.log(counts[rj])) for rj in rates if counts.get(rj, 0) > 0]
    logden = {}
    for kn in hist:
        logden[kn] = _logsumexp([lc + _log_c_rate(rj, kn[0], kn[1]) for rj, lc in active])
    ess = {}
    for r in rates:
        sw = 0.0
        sw2 = 0.0
        for kn, c in hist.items():
            ld = logden[kn]
            if ld == _NEG_INF:
                continue
            lcr = _log_c_rate(r, kn[0], kn[1])
            if lcr == _NEG_INF:
                continue
            w = math.exp(lcr - ld)
            sw += c[0] * w
            sw2 += c[0] * w * w
        ess[r] = (sw * sw) / sw2 if sw2 > 0.0 else 0.0
    return ess


def _one_rollout_kn_h(obs_start, obs_end, gap_len, fault_mode, rate, domain_name, seed,
                      simulator, model, comparator, debug_print):
    """A single (K, N, H) Monte-Carlo rollout at `rate`, seeded exactly by `seed` (caller manages the
    unit stride). Wraps simulate_m_traces_mc_recorded with batch_size=1 so only this one seed is used
    (the internal MAX_STATES stride is never consumed beyond the single rollout)."""
    res = simulate_m_traces_mc_recorded(
        obs_start, obs_end, gap_len, fault_mode, rate, domain_name, seed,
        simulator, model, comparator, debug_print,
        min_tries=1, max_tries=1, batch_size=1, epsilon=-1.0)
    return res["samples"][0]


def fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS_ADAPTIVE_ESS(
        debug_print,
        render_mode,
        instance_seed,
        ml_model_name,
        domain_name,
        observations,
        candidate_fault_modes,
        fault_rate_candidates,
        epsilon,
        ):
    """Adaptive-ESS MIS diagnoser. Per (fault,gap) budget M = B/(F*G) (same as sub3 / brute_even),
    allocated across the 10 target rates by argmin-ESS selection (pure ESS, no likelihood/argmax/UCB).
    Spanning init {0.1,0.5,0.9}. Final scoring = balance-heuristic MIS at all 10 rates, matched
    Jeffreys, max-over-rate -- identical to sub3 except for the allocation. Budget knob: MG_BRUTE_B.
    """
    import os as _os
    import json as _json
    B = int(_os.environ["MG_BRUTE_B"])
    _jeffreys = True
    LOG_FLOOR = 1e-12
    ROUNDS_TARGET = 300                 # ~#adaptive re-selection rounds; batch b = max(1, M//ROUNDS_TARGET)
    ANCHORS_PREF = [0.1, 0.5, 0.9]      # spanning init -- the SAME 3 anchors sub3 samples

    target_rates = list(fault_rate_candidates)
    anchors = [a for a in ANCHORS_PREF if a in target_rates]
    if not anchors:                                 # non-standard grid: fall back to min/median/max
        anchors = [target_rates[0], target_rates[len(target_rates) // 2], target_rates[-1]]
    A = len(anchors)

    F = len(candidate_fault_modes)
    G = sum(1 for _i in range(1, len(observations)) if observations[_i] is not None)
    num_estimates = F * G                                   # per-(fault,gap) budget cells
    M = max(1, round(B / num_estimates)) if num_estimates else 1     # rollouts per (fault,gap)
    b = max(1, M // ROUNDS_TARGET)                          # adaptive batch size
    # matched-Jeffreys n = sub3's per-estimate n (M/A) so the score scale is IDENTICAL to sub3;
    # only the allocation differs. (A=3 -> n == B/(F*3*G) == sub3 n_per_estimate.)
    n_jeffreys = max(1, round(B / (F * A * G))) if num_estimates else 1

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    S_0 = initial_obs
    assert comparators[domain_name](observations[0], S_0)
    assert len(observations) <= MAX_STATES, (
        f"trajectory length {len(observations)} exceeds MAX_STATES {MAX_STATES}; "
        f"raise MAX_STATES in h_consts.")

    diagnosis_time_sec_start = time.time()

    mis_phat = {}
    last_observed_index = 0
    gap_times = []
    num_gaps = 0
    num_of_observed_states = 1
    sims_per_gap = []
    sims_per_pair = {}
    ess_values = []
    mis_raw_gt1 = 0
    mis_raw_zero = 0
    mis_estimate_count = 0
    total_rollouts = 0
    global_alloc = {r: 0 for r in target_rates}
    distinct_counts = []                                    # #distinct rates sampled per (fault,gap)

    _is_data_dir = _os.environ.get("MG_IS_DATA_DIR")
    is_store = {} if _is_data_dir else None
    gaps_meta = []

    for i in range(1, len(observations)):
        if observations[i] is None:
            continue

        mis_phat[i] = {r: {} for r in target_rates}
        num_of_observed_states += 1
        current_gap_length = i - last_observed_index

        gidx = num_gaps
        gap_base = diagnosis_seed + gidx * M               # disjoint seed block per gap (reused by faults)
        assert gap_base + M < instance_seed + SEED_BLOCK, (
            f"adaptive MC seeds overflow this instance's block (B={B}, M={M}, G={G}, gidx={gidx}); "
            f"increase SEED_BLOCK.")

        gap_start_time = time.time()
        gap_sims_total = 0

        for f in candidate_fault_modes:
            fm = candidate_fault_modes[f]
            counts = {r: 0 for r in target_rates}
            hist = {}                                       # pooled (K,N)->[tot,hits] over all rates
            per_rate_hist = {r: {} for r in target_rates}
            gcnt = 0
            remaining = M

            def _accum(rate, nb):
                nonlocal gcnt, remaining
                for _ in range(nb):
                    if remaining <= 0:
                        return
                    seed = gap_base + gcnt
                    K, N, H = _one_rollout_kn_h(
                        observations[last_observed_index], observations[i], current_gap_length,
                        fm, rate, domain_name, seed, simulator, policy,
                        comparators[domain_name], debug_print)
                    cell = hist.get((K, N))
                    if cell is None:
                        cell = [0, 0]
                        hist[(K, N)] = cell
                    cell[0] += 1
                    cell[1] += H
                    pr = per_rate_hist[rate].get((K, N))
                    if pr is None:
                        pr = [0, 0]
                        per_rate_hist[rate][(K, N)] = pr
                    pr[0] += 1
                    pr[1] += H
                    counts[rate] += 1
                    gcnt += 1
                    remaining -= 1

            # ----- spanning init: one batch at each anchor (ESS well-defined over the whole grid) -----
            for a in anchors:
                _accum(a, min(b, remaining))

            # ----- pure-ESS adaptive allocation of the remaining budget -----
            while remaining > 0:
                ess = _adaptive_ess_per_rate(hist, counts, target_rates)
                # argmin ESS; tie-break on fewest samples so equally-thirsty (incl. 0.0) rates spread
                r_next = min(target_rates, key=lambda r: (ess[r], counts[r]))
                _accum(r_next, min(b, remaining))

            # ----- final balance-heuristic MIS estimate at ALL target rates (realized counts) -----
            active = [(rj, math.log(counts[rj])) for rj in target_rates if counts[rj] > 0]
            logden = {kn: _logsumexp([lc + _log_c_rate(rj, kn[0], kn[1]) for rj, lc in active])
                      for kn in hist}
            for r_t in target_rates:
                num = 0.0
                sw = 0.0
                sw2 = 0.0
                for kn, c in hist.items():
                    ld = logden[kn]
                    if ld == _NEG_INF:
                        continue
                    lcr = _log_c_rate(r_t, kn[0], kn[1])
                    if lcr == _NEG_INF:
                        continue
                    w = math.exp(lcr - ld)
                    sw += c[0] * w
                    sw2 += c[0] * w * w
                    num += c[1] * w
                mis_phat[i][r_t][f] = num
                mis_estimate_count += 1
                if num > 1.0:
                    mis_raw_gt1 += 1
                if num == 0.0:
                    mis_raw_zero += 1
                if sw2 > 0.0:
                    ess_values.append((sw * sw) / sw2)

            nsamp = sum(counts.values())
            total_rollouts += nsamp
            gap_sims_total += nsamp
            distinct_counts.append(sum(1 for r in target_rates if counts[r] > 0))
            for r in target_rates:
                if counts[r]:
                    global_alloc[r] += counts[r]
                    pk = f"{f}|{r}"
                    sims_per_pair[pk] = sims_per_pair.get(pk, 0) + counts[r]

            if is_store is not None:
                is_store.setdefault(f, {})[gidx] = {
                    r: [[kn[0], kn[1], c[0], c[1]] for kn, c in per_rate_hist[r].items()]
                    for r in target_rates if counts[r] > 0
                }

        if is_store is not None:
            gaps_meta.append({"gap_index": gidx, "start": last_observed_index,
                              "end": i, "length": current_gap_length})
        gap_end_time = time.time()
        gap_times.append(gap_end_time - gap_start_time)
        sims_per_gap.append(gap_sims_total)
        num_gaps += 1
        last_observed_index = i

    def _score_and_rank(phat_table, rate_list, jeffreys_point):
        logL = {}
        for f in candidate_fault_modes:
            logL[f] = {}
            for r in rate_list:
                s = 0.0
                for i in range(1, len(observations)):
                    if observations[i] is None:
                        continue
                    p = phat_table[i][r][f]
                    if jeffreys_point:
                        p_clip = min(max(p, 0.0), 1.0)
                        p = (p_clip * n_jeffreys + 0.5) / (n_jeffreys + 1)
                    p = min(max(p, LOG_FLOOR), 1.0)
                    s += math.log(p)
                logL[f][r] = s
        best_rate = {}
        best_logL = {}
        for f in candidate_fault_modes:
            br = max(rate_list, key=lambda r: logL[f][r])
            best_rate[f] = br
            best_logL[f] = logL[f][br]
        ranked = sorted(best_logL.items(), key=lambda x: x[1], reverse=True)
        return ranked, best_rate, best_logL, logL

    mis_sorted, mis_best_rate, mis_best_logL, mis_logL = _score_and_rank(
        mis_phat, target_rates, jeffreys_point=True)

    sorted_faults = mis_sorted
    best_rate_per_fault = mis_best_rate
    T = num_of_observed_states - 1
    sorted_faults_geo = ([(fault, math.exp(logL / T)) for fault, logL in sorted_faults]
                         if T else [(fault, 0.0) for fault, _ in sorted_faults])

    extra_output = ""
    for fault, logL in sorted_faults:
        rate = best_rate_per_fault[fault]
        extra_output += (f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {rate}\n")

    diagnosis_time_sec = time.time() - diagnosis_time_sec_start
    avg_gap_time = sum(gap_times) / len(gap_times) if gap_times else 0.0

    output = {}
    output["diagnosis_time_sec"] = diagnosis_time_sec
    output["diagnosis_time_ms"] = diagnosis_time_sec * 1000
    output["avg_gap_time"] = avg_gap_time
    output["num_gaps"] = num_gaps
    output["sorted_faults"] = sorted_faults
    output["sorted_faults_with_exp_val"] = sorted_faults_geo
    output["best_rate_per_fault"] = best_rate_per_fault
    output["log_prob_total_per_fault_and_rate"] = mis_logL
    output["fault_rate_candidates"] = fault_rate_candidates
    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output

    output["jeffreys_floor"] = _jeffreys
    output["total_simulations"] = total_rollouts
    output["sims_count"] = total_rollouts
    output["sims_avg"] = (total_rollouts / (F * num_gaps)) if num_gaps else 0
    output["sims_min"] = M
    output["sims_max"] = M
    output["sims_per_gap"] = _json.dumps(sims_per_gap)
    output["sims_per_pair"] = _json.dumps(sims_per_pair)

    output["budget_total_requested"] = B
    output["budget_split"] = "adaptive_ess"
    output["budget_per_estimate_n"] = n_jeffreys           # matched-Jeffreys n (== sub3 n_per_estimate)
    output["budget_num_estimates"] = num_estimates
    output["budget_M_per_fault_gap"] = M

    output["mis_estimator"] = "balance_heuristic_adaptive_dm"   # deterministic-mixture / AMIS
    output["mis_sample_rates"] = _json.dumps(target_rates)      # any target rate may be sampled
    output["mis_target_rates"] = _json.dumps(target_rates)
    output["mis_num_references"] = len(target_rates)
    output["mis_num_targets"] = len(target_rates)
    output["mis_mean_ess"] = (sum(ess_values) / len(ess_values)) if ess_values else 0.0
    output["mis_min_ess"] = min(ess_values) if ess_values else 0.0
    output["mis_estimate_count"] = mis_estimate_count
    output["mis_raw_gt1_count"] = mis_raw_gt1
    output["mis_raw_zero_count"] = mis_raw_zero
    output["mis_score_transform"] = "jeffreys_point_n"
    output["mis_log_floor"] = LOG_FLOOR
    output["mis_pooled_per_estimate"] = M

    # ----- adaptive-allocation diagnostics (answer "which rates does ESS pick?") -----
    output["adaptive_rounds_target"] = ROUNDS_TARGET
    output["adaptive_batch_b"] = b
    output["adaptive_anchors"] = _json.dumps(anchors)
    output["adaptive_alloc"] = _json.dumps(global_alloc)        # total rollouts per rate (this instance)
    _alloc_tot = sum(global_alloc.values()) or 1
    output["adaptive_alloc_frac"] = _json.dumps(
        {str(r): round(global_alloc[r] / _alloc_tot, 5) for r in target_rates})
    output["adaptive_distinct_rates_mean"] = (
        sum(distinct_counts) / len(distinct_counts)) if distinct_counts else 0.0

    if is_store is not None:
        import gzip as _gzip
        import hashlib as _hashlib
        _os.makedirs(_is_data_dir, exist_ok=True)
        obs_sig = _hashlib.sha1(repr(observations).encode()).hexdigest()[:10]
        fname = (f"is_seed{instance_seed}_obs{len(observations)}_"
                 f"vis{num_of_observed_states}_B{B}_{obs_sig}.json.gz")
        fpath = _os.path.join(_is_data_dir, fname)
        payload = {
            "schema": "is_sufficient_stats_v1",
            "note": "data[fault][gap][origin_rate] = list of [K, N, total_sims, hits]; origin rates "
                    "are the ADAPTIVELY sampled rates (counts vary). budget_split=adaptive_ess.",
            "instance_seed": instance_seed,
            "budget_B": B,
            "budget_split": "adaptive_ess",
            "M_per_fault_gap": M,
            "batch_b": b,
            "anchors": anchors,
            "n_per_estimate": n_jeffreys,
            "num_estimates": num_estimates,
            "rates": target_rates,
            "target_rates": target_rates,
            "alloc": global_alloc,
            "obs_len": len(observations),
            "num_observed_states": num_of_observed_states,
            "obs_sig": obs_sig,
            "gaps": gaps_meta,
            "faults": list(candidate_fault_modes.keys()),
            "data": {
                str(f): {str(g): {str(r): cells for r, cells in per_r.items()}
                         for g, per_r in per_g.items()}
                for f, per_g in is_store.items()
            },
        }
        with _gzip.open(fpath, "wt", encoding="utf-8") as _fh:
            _json.dump(payload, _fh)
        output["is_data_file"] = fpath
        output["is_data_cells"] = sum(len(cells) for per_g in is_store.values()
                                      for per_r in per_g.values() for cells in per_r.values())

    return output


def _adaptive_sumlik_per_rate(hist, rates):
    """Mentor's raw sum-of-likelihoods thirst score: Score(r) = sum_i c_r(x_i)
    = sum_(K,N) count(K,N) * r^N (1-r)^(K-N), returned in LOG space (logsumexp) for stability.
    NO mixture denominator (no balance-heuristic weight) and NO ESS normalization -- deliberately.
    Selection picks argmin Score(r): the rate under which the pooled samples are collectively LEAST
    likely is the least-explored. A rate with zero supporting mass -> -inf == maximally thirsty.
    Uses only (K,N) (coin-fire counts), never the hit outcome, so selection never peeks at H."""
    score = {}
    for r in rates:
        terms = []
        for kn, c in hist.items():
            lcr = _log_c_rate(r, kn[0], kn[1])
            if lcr != _NEG_INF:
                terms.append(math.log(c[0]) + lcr)
        score[r] = _logsumexp(terms) if terms else _NEG_INF
    return score


def fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS_ADAPTIVE_SUMLIK(
        debug_print,
        render_mode,
        instance_seed,
        ml_model_name,
        domain_name,
        observations,
        candidate_fault_modes,
        fault_rate_candidates,
        epsilon,
        ):
    """Adaptive SUM-LIKELIHOOD MIS diagnoser (mentor variant). Per (fault,gap) budget M = B/(F*G),
    allocated across the 10 target rates by argmin of the RAW sum of per-sample likelihoods
    Score(r) = sum_i c_r(x_i) -- NO mixture denominator (no balance-heuristic weight) and NO ESS
    normalization, deliberately (this is the whole point of the variant vs ADAPTIVE_ESS). Spanning
    init {0.1,0.5,0.9}. Final scoring = balance-heuristic MIS at all 10 rates, matched Jeffreys,
    max-over-rate -- identical to sub3 / adaptive_ess except for the SELECTION rule. MG_BRUTE_B.
    """
    import os as _os
    import json as _json
    B = int(_os.environ["MG_BRUTE_B"])
    _jeffreys = True
    LOG_FLOOR = 1e-12
    ROUNDS_TARGET = 300                 # ~#adaptive re-selection rounds; batch b = max(1, M//ROUNDS_TARGET)
    ANCHORS_PREF = [0.1, 0.5, 0.9]      # spanning init -- the SAME 3 anchors sub3 samples

    target_rates = list(fault_rate_candidates)
    anchors = [a for a in ANCHORS_PREF if a in target_rates]
    if not anchors:                                 # non-standard grid: fall back to min/median/max
        anchors = [target_rates[0], target_rates[len(target_rates) // 2], target_rates[-1]]
    A = len(anchors)

    F = len(candidate_fault_modes)
    G = sum(1 for _i in range(1, len(observations)) if observations[_i] is not None)
    num_estimates = F * G                                   # per-(fault,gap) budget cells
    M = max(1, round(B / num_estimates)) if num_estimates else 1     # rollouts per (fault,gap)
    b = max(1, M // ROUNDS_TARGET)                          # adaptive batch size
    # matched-Jeffreys n = sub3's per-estimate n (M/A) so the score scale is IDENTICAL to sub3;
    # only the allocation differs. (A=3 -> n == B/(F*3*G) == sub3 n_per_estimate.)
    n_jeffreys = max(1, round(B / (F * A * G))) if num_estimates else 1

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    S_0 = initial_obs
    assert comparators[domain_name](observations[0], S_0)
    assert len(observations) <= MAX_STATES, (
        f"trajectory length {len(observations)} exceeds MAX_STATES {MAX_STATES}; "
        f"raise MAX_STATES in h_consts.")

    diagnosis_time_sec_start = time.time()

    mis_phat = {}
    last_observed_index = 0
    gap_times = []
    num_gaps = 0
    num_of_observed_states = 1
    sims_per_gap = []
    sims_per_pair = {}
    ess_values = []
    mis_raw_gt1 = 0
    mis_raw_zero = 0
    mis_estimate_count = 0
    total_rollouts = 0
    global_alloc = {r: 0 for r in target_rates}
    distinct_counts = []                                    # #distinct rates sampled per (fault,gap)

    _is_data_dir = _os.environ.get("MG_IS_DATA_DIR")
    is_store = {} if _is_data_dir else None
    gaps_meta = []

    for i in range(1, len(observations)):
        if observations[i] is None:
            continue

        mis_phat[i] = {r: {} for r in target_rates}
        num_of_observed_states += 1
        current_gap_length = i - last_observed_index

        gidx = num_gaps
        gap_base = diagnosis_seed + gidx * M               # disjoint seed block per gap (reused by faults)
        assert gap_base + M < instance_seed + SEED_BLOCK, (
            f"adaptive MC seeds overflow this instance's block (B={B}, M={M}, G={G}, gidx={gidx}); "
            f"increase SEED_BLOCK.")

        gap_start_time = time.time()
        gap_sims_total = 0

        for f in candidate_fault_modes:
            fm = candidate_fault_modes[f]
            counts = {r: 0 for r in target_rates}
            hist = {}                                       # pooled (K,N)->[tot,hits] over all rates
            per_rate_hist = {r: {} for r in target_rates}
            gcnt = 0
            remaining = M

            def _accum(rate, nb):
                nonlocal gcnt, remaining
                for _ in range(nb):
                    if remaining <= 0:
                        return
                    seed = gap_base + gcnt
                    K, N, H = _one_rollout_kn_h(
                        observations[last_observed_index], observations[i], current_gap_length,
                        fm, rate, domain_name, seed, simulator, policy,
                        comparators[domain_name], debug_print)
                    cell = hist.get((K, N))
                    if cell is None:
                        cell = [0, 0]
                        hist[(K, N)] = cell
                    cell[0] += 1
                    cell[1] += H
                    pr = per_rate_hist[rate].get((K, N))
                    if pr is None:
                        pr = [0, 0]
                        per_rate_hist[rate][(K, N)] = pr
                    pr[0] += 1
                    pr[1] += H
                    counts[rate] += 1
                    gcnt += 1
                    remaining -= 1

            # ----- spanning init: one batch at each anchor (ESS well-defined over the whole grid) -----
            for a in anchors:
                _accum(a, min(b, remaining))

            # ----- pure-ESS adaptive allocation of the remaining budget -----
            while remaining > 0:
                sl = _adaptive_sumlik_per_rate(hist, target_rates)
                # argmin raw sum-likelihood (mentor's thirst): the rate under which the pooled
                # samples are collectively LEAST likely is least-explored. Tie-break fewest samples.
                r_next = min(target_rates, key=lambda r: (sl[r], counts[r]))
                _accum(r_next, min(b, remaining))

            # ----- final balance-heuristic MIS estimate at ALL target rates (realized counts) -----
            active = [(rj, math.log(counts[rj])) for rj in target_rates if counts[rj] > 0]
            logden = {kn: _logsumexp([lc + _log_c_rate(rj, kn[0], kn[1]) for rj, lc in active])
                      for kn in hist}
            for r_t in target_rates:
                num = 0.0
                sw = 0.0
                sw2 = 0.0
                for kn, c in hist.items():
                    ld = logden[kn]
                    if ld == _NEG_INF:
                        continue
                    lcr = _log_c_rate(r_t, kn[0], kn[1])
                    if lcr == _NEG_INF:
                        continue
                    w = math.exp(lcr - ld)
                    sw += c[0] * w
                    sw2 += c[0] * w * w
                    num += c[1] * w
                mis_phat[i][r_t][f] = num
                mis_estimate_count += 1
                if num > 1.0:
                    mis_raw_gt1 += 1
                if num == 0.0:
                    mis_raw_zero += 1
                if sw2 > 0.0:
                    ess_values.append((sw * sw) / sw2)

            nsamp = sum(counts.values())
            total_rollouts += nsamp
            gap_sims_total += nsamp
            distinct_counts.append(sum(1 for r in target_rates if counts[r] > 0))
            for r in target_rates:
                if counts[r]:
                    global_alloc[r] += counts[r]
                    pk = f"{f}|{r}"
                    sims_per_pair[pk] = sims_per_pair.get(pk, 0) + counts[r]

            if is_store is not None:
                is_store.setdefault(f, {})[gidx] = {
                    r: [[kn[0], kn[1], c[0], c[1]] for kn, c in per_rate_hist[r].items()]
                    for r in target_rates if counts[r] > 0
                }

        if is_store is not None:
            gaps_meta.append({"gap_index": gidx, "start": last_observed_index,
                              "end": i, "length": current_gap_length})
        gap_end_time = time.time()
        gap_times.append(gap_end_time - gap_start_time)
        sims_per_gap.append(gap_sims_total)
        num_gaps += 1
        last_observed_index = i

    def _score_and_rank(phat_table, rate_list, jeffreys_point):
        logL = {}
        for f in candidate_fault_modes:
            logL[f] = {}
            for r in rate_list:
                s = 0.0
                for i in range(1, len(observations)):
                    if observations[i] is None:
                        continue
                    p = phat_table[i][r][f]
                    if jeffreys_point:
                        p_clip = min(max(p, 0.0), 1.0)
                        p = (p_clip * n_jeffreys + 0.5) / (n_jeffreys + 1)
                    p = min(max(p, LOG_FLOOR), 1.0)
                    s += math.log(p)
                logL[f][r] = s
        best_rate = {}
        best_logL = {}
        for f in candidate_fault_modes:
            br = max(rate_list, key=lambda r: logL[f][r])
            best_rate[f] = br
            best_logL[f] = logL[f][br]
        ranked = sorted(best_logL.items(), key=lambda x: x[1], reverse=True)
        return ranked, best_rate, best_logL, logL

    mis_sorted, mis_best_rate, mis_best_logL, mis_logL = _score_and_rank(
        mis_phat, target_rates, jeffreys_point=True)

    sorted_faults = mis_sorted
    best_rate_per_fault = mis_best_rate
    T = num_of_observed_states - 1
    sorted_faults_geo = ([(fault, math.exp(logL / T)) for fault, logL in sorted_faults]
                         if T else [(fault, 0.0) for fault, _ in sorted_faults])

    extra_output = ""
    for fault, logL in sorted_faults:
        rate = best_rate_per_fault[fault]
        extra_output += (f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {rate}\n")

    diagnosis_time_sec = time.time() - diagnosis_time_sec_start
    avg_gap_time = sum(gap_times) / len(gap_times) if gap_times else 0.0

    output = {}
    output["diagnosis_time_sec"] = diagnosis_time_sec
    output["diagnosis_time_ms"] = diagnosis_time_sec * 1000
    output["avg_gap_time"] = avg_gap_time
    output["num_gaps"] = num_gaps
    output["sorted_faults"] = sorted_faults
    output["sorted_faults_with_exp_val"] = sorted_faults_geo
    output["best_rate_per_fault"] = best_rate_per_fault
    output["log_prob_total_per_fault_and_rate"] = mis_logL
    output["fault_rate_candidates"] = fault_rate_candidates
    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output

    output["jeffreys_floor"] = _jeffreys
    output["total_simulations"] = total_rollouts
    output["sims_count"] = total_rollouts
    output["sims_avg"] = (total_rollouts / (F * num_gaps)) if num_gaps else 0
    output["sims_min"] = M
    output["sims_max"] = M
    output["sims_per_gap"] = _json.dumps(sims_per_gap)
    output["sims_per_pair"] = _json.dumps(sims_per_pair)

    output["budget_total_requested"] = B
    output["budget_split"] = "adaptive_sumlik"
    output["budget_per_estimate_n"] = n_jeffreys           # matched-Jeffreys n (== sub3 n_per_estimate)
    output["budget_num_estimates"] = num_estimates
    output["budget_M_per_fault_gap"] = M

    output["mis_estimator"] = "balance_heuristic_adaptive_dm"   # deterministic-mixture / AMIS
    output["adaptive_select"] = "sumlik"                        # mentor raw-sum-likelihood selection
    output["mis_sample_rates"] = _json.dumps(target_rates)      # any target rate may be sampled
    output["mis_target_rates"] = _json.dumps(target_rates)
    output["mis_num_references"] = len(target_rates)
    output["mis_num_targets"] = len(target_rates)
    output["mis_mean_ess"] = (sum(ess_values) / len(ess_values)) if ess_values else 0.0
    output["mis_min_ess"] = min(ess_values) if ess_values else 0.0
    output["mis_estimate_count"] = mis_estimate_count
    output["mis_raw_gt1_count"] = mis_raw_gt1
    output["mis_raw_zero_count"] = mis_raw_zero
    output["mis_score_transform"] = "jeffreys_point_n"
    output["mis_log_floor"] = LOG_FLOOR
    output["mis_pooled_per_estimate"] = M

    # ----- adaptive-allocation diagnostics (answer "which rates does ESS pick?") -----
    output["adaptive_rounds_target"] = ROUNDS_TARGET
    output["adaptive_batch_b"] = b
    output["adaptive_anchors"] = _json.dumps(anchors)
    output["adaptive_alloc"] = _json.dumps(global_alloc)        # total rollouts per rate (this instance)
    _alloc_tot = sum(global_alloc.values()) or 1
    output["adaptive_alloc_frac"] = _json.dumps(
        {str(r): round(global_alloc[r] / _alloc_tot, 5) for r in target_rates})
    output["adaptive_distinct_rates_mean"] = (
        sum(distinct_counts) / len(distinct_counts)) if distinct_counts else 0.0

    if is_store is not None:
        import gzip as _gzip
        import hashlib as _hashlib
        _os.makedirs(_is_data_dir, exist_ok=True)
        obs_sig = _hashlib.sha1(repr(observations).encode()).hexdigest()[:10]
        fname = (f"is_seed{instance_seed}_obs{len(observations)}_"
                 f"vis{num_of_observed_states}_B{B}_{obs_sig}.json.gz")
        fpath = _os.path.join(_is_data_dir, fname)
        payload = {
            "schema": "is_sufficient_stats_v1",
            "note": "data[fault][gap][origin_rate] = list of [K, N, total_sims, hits]; origin rates "
                    "are the ADAPTIVELY sampled rates (counts vary). budget_split=adaptive_sumlik.",
            "instance_seed": instance_seed,
            "budget_B": B,
            "budget_split": "adaptive_sumlik",
            "M_per_fault_gap": M,
            "batch_b": b,
            "anchors": anchors,
            "n_per_estimate": n_jeffreys,
            "num_estimates": num_estimates,
            "rates": target_rates,
            "target_rates": target_rates,
            "alloc": global_alloc,
            "obs_len": len(observations),
            "num_observed_states": num_of_observed_states,
            "obs_sig": obs_sig,
            "gaps": gaps_meta,
            "faults": list(candidate_fault_modes.keys()),
            "data": {
                str(f): {str(g): {str(r): cells for r, cells in per_r.items()}
                         for g, per_r in per_g.items()}
                for f, per_g in is_store.items()
            },
        }
        with _gzip.open(fpath, "wt", encoding="utf-8") as _fh:
            _json.dump(payload, _fh)
        output["is_data_file"] = fpath
        output["is_data_cells"] = sum(len(cells) for per_g in is_store.values()
                                      for per_r in per_g.values() for cells in per_r.values())

    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_LENGTH(
        debug_print,
        render_mode,
        instance_seed,
        ml_model_name,
        domain_name,
        observations,
        candidate_fault_modes,
        fault_rate_candidates,
        epsilon,
        ):
    """DEDICATED, HARDCODED brute-force with a FIXED TOTAL budget B, split by GAP LENGTH.

    Same total budget B as BRUTE_EVEN (env MG_BRUTE_B), but instead of giving every (fault,rate,gap)
    estimate the same n, a gap of hidden length L_g gets sims proportional to its length:
        L = sum of all gap lengths (total hidden steps)
        n_g = max(1, round( B * L_g / (F * R * L) ))     # longer (harder, smaller-p) gaps get more
    So each gap's estimates all run n_g sims; total ~= B (same budget, just distributed by length).
    Rationale: the fault score is sum_g log p, and long gaps have small, noisy p that can dominate
    that sum -- length-weighting pours sims where the estimate is hardest. Everything else matches
    BRUTE_EVEN and the existing brute (Jeffreys floor on, max-over-rate scoring, same CRN seeding).
    """
    import os as _os
    B = int(_os.environ["MG_BRUTE_B"])          # total simulation budget for this instance (swept)
    _jeffreys = True

    F = len(candidate_fault_modes)
    R = len(fault_rate_candidates)
    # pre-scan the gap structure: length of each hidden stretch (endpoint i where obs[i] is not None)
    _gap_lengths = []
    _last = 0
    for _i in range(1, len(observations)):
        if observations[_i] is None:
            continue
        _gap_lengths.append(_i - _last)
        _last = _i
    G = len(_gap_lengths)
    L_total = sum(_gap_lengths) if _gap_lengths else 1
    num_estimates = F * R * G

    diagnosis_seed = instance_seed + SIMULATION_OFFSET

    policy = load_trained_model(domain_name, ml_model_name)

    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    S_0 = initial_obs
    assert comparators[domain_name](observations[0], S_0)

    assert len(observations) <= MAX_STATES, (
        f"trajectory length {len(observations)} exceeds MAX_STATES {MAX_STATES}; "
        f"raise MAX_STATES in h_consts.")

    diagnosis_time_sec_start = time.time()

    fault_prob_hat_for_step_and_rate = {}
    last_observed_index = 0
    gap_times = []
    num_gaps = 0
    num_of_observed_states = 1
    adaptive_stats = []
    sims_per_gap = []
    sims_per_pair = {}

    for i in range(1, len(observations)):

        if observations[i] is None:
            continue

        fault_prob_hat_for_step_and_rate[i] = {}
        num_of_observed_states += 1
        current_gap_length = i - last_observed_index

        # LENGTH-weighted split: this gap's per-estimate sims scale with its hidden length
        n_this_gap = max(1, round(B * current_gap_length / (F * R * L_total)))
        min_tries = n_this_gap
        max_tries = n_this_gap
        this_batch = n_this_gap   # one batch of exactly n_g (epsilon inert) -> no overshoot past B
        this_epsilon = -1.0

        current_gap_seed = diagnosis_seed + last_observed_index
        top_seed_offset_during_iterations = (max_tries + 50) * MAX_STATES
        assert current_gap_seed + top_seed_offset_during_iterations < instance_seed + SEED_BLOCK, (
            f"MC seeds overflow this instance's block (B={B}, n_gap={n_this_gap}, "
            f"MAX_STATES={MAX_STATES}). Increase SEED_BLOCK.")

        gap_start_time = time.time()
        gap_sims_total = 0

        for curr_fault_rate in fault_rate_candidates:
            fault_prob_hat_for_step_and_rate[i][curr_fault_rate] = {}
            for curr_fault_key in candidate_fault_modes:
                res = simulate_m_traces_adaptive_monte_carlo(
                    observations[last_observed_index],
                    observations[i],
                    current_gap_length,
                    candidate_fault_modes[curr_fault_key],
                    curr_fault_rate,
                    domain_name,
                    current_gap_seed,
                    simulator,
                    policy,
                    comparators[domain_name],
                    debug_print,
                    min_tries=min_tries,
                    max_tries=max_tries,
                    batch_size=this_batch,
                    epsilon=this_epsilon
                )
                if _jeffreys:
                    p_hat = (res["num_of_hits"] + 0.5) / (res["num_of_tries"] + 1)
                else:
                    p_hat = max(res["p_hat"], 1e-12)
                fault_prob_hat_for_step_and_rate[i][curr_fault_rate][curr_fault_key] = p_hat
                adaptive_stats.append(res)
                n_sims = res["num_of_tries"]
                gap_sims_total += n_sims
                pair_key = f"{curr_fault_key}|{curr_fault_rate}"
                sims_per_pair[pair_key] = sims_per_pair.get(pair_key, 0) + n_sims

        gap_end_time = time.time()
        gap_times.append(gap_end_time - gap_start_time)
        sims_per_gap.append(gap_sims_total)
        num_gaps += 1
        last_observed_index = i

    # ----- log likelihood per (fault, rate), then MAX over rate (matches existing brute) -----
    log_prob_total_per_fault_and_rate = {}
    for f in candidate_fault_modes:
        log_prob_total_per_fault_and_rate[f] = {}
        for curr_fault_rate in fault_rate_candidates:
            log_prob = 0.0
            for i in range(1, len(observations)):
                if observations[i] is None:
                    continue
                p = fault_prob_hat_for_step_and_rate[i][curr_fault_rate][f]
                log_prob += math.log(p)
            log_prob_total_per_fault_and_rate[f][curr_fault_rate] = log_prob

    best_logL_per_fault = {}
    best_rate_per_fault = {}
    for f in candidate_fault_modes:
        best_rate = max(fault_rate_candidates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = best_rate
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][best_rate]

    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    T = num_of_observed_states - 1
    sorted_faults_geo = [(fault, math.exp(logL / T)) for fault, logL in sorted_faults]

    extra_output = ""
    for fault, logL in sorted_faults:
        rate = best_rate_per_fault[fault]
        extra_output += (f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {rate}\n")

    diagnosis_time_sec = time.time() - diagnosis_time_sec_start
    avg_gap_time = sum(gap_times) / len(gap_times) if gap_times else 0.0

    output = {}
    output["diagnosis_time_sec"] = diagnosis_time_sec
    output["diagnosis_time_ms"] = diagnosis_time_sec * 1000
    output["avg_gap_time"] = avg_gap_time
    output["num_gaps"] = num_gaps
    output["sorted_faults"] = sorted_faults
    output["sorted_faults_with_exp_val"] = sorted_faults_geo
    output["best_rate_per_fault"] = best_rate_per_fault
    output["log_prob_total_per_fault_and_rate"] = log_prob_total_per_fault_and_rate
    output["fault_rate_candidates"] = fault_rate_candidates
    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output

    total_calls = len(adaptive_stats)
    avg_tries = sum(s["num_of_tries"] for s in adaptive_stats) / total_calls if total_calls else 0
    output["adaptive_total_calls"] = total_calls
    output["adaptive_avg_real_tries"] = avg_tries

    import json as _json
    all_tries = [s["num_of_tries"] for s in adaptive_stats]
    output["jeffreys_floor"] = _jeffreys
    output["total_simulations"] = sum(all_tries)
    output["sims_count"] = len(all_tries)
    output["sims_avg"] = (sum(all_tries) / len(all_tries)) if all_tries else 0
    output["sims_min"] = min(all_tries) if all_tries else 0
    output["sims_max"] = max(all_tries) if all_tries else 0
    output["sims_per_gap"] = _json.dumps(sims_per_gap)
    output["sims_per_pair"] = _json.dumps(sims_per_pair)

    # ---- total-budget brute fields (length-weighted split) ----
    output["budget_total_requested"] = B
    output["budget_split"] = "length"
    output["budget_per_estimate_n"] = round(sum(all_tries) / num_estimates) if num_estimates else None  # realized mean
    output["budget_num_estimates"] = num_estimates

    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_RACING(
        debug_print,
        render_mode,
        instance_seed,
        ml_model_name,
        domain_name,
        observations,
        candidate_fault_modes,
        fault_rate_candidates,
        epsilon,
        confidence=0.95,
        init_batch=40,
        round_batch=40,
        max_tries_cap=1200,
        max_rounds=80,
        tie_margin=1.0,
        ):
    """UNKNOWN-fault-rate diagnosis by CONFIDENCE-BOUNDED RACING (keeps all candidates; never drops
    a priori). Same inputs/outputs as fault_identification_non_deterministic_PO_unknown_fault_rate,
    so run_NON_DETERMINSTIC_single_experiment_PO can call it interchangeably.

    Idea (see references/UFR_SPEEDUP_FINDINGS.md):
      * 100 pairs = (candidate_fault_mode x candidate_fault_rate); the trajectory has GAPS.
      * For each (pair, gap) we Monte-Carlo estimate p_hat = P(reach the gap's observed end state).
        p_hat is an estimate: the true p sits in a confidence interval [p_lo, p_hi] (Hoeffding), which
        NARROWS as we add traces.
      * pair total  L(pair) = sum_gaps log p(pair, gap)   -> CI [L_lo, L_hi] (sum of the gap bounds).
      * fault score(cf) = max over its rates of L(cf, rate)  (the ufr rule) -> CI too.
      * Rank faults by score. A comparison cf_A vs cf_B is DECIDED when their score CIs don't overlap.
      Racing: seed every (pair,gap) with a small batch, then spend more traces ONLY where they can
      still change the ranking. Freeze a rate that provably can't be its fault's best rate; stop when
      every fault's position is settled. CRN: all pairs share the gap's seed base, so a given trace
      index uses the SAME env randomness across faults/rates -> comparison DIFFERENCES have far lower
      variance -> decisions come faster. Safety: we only ever stop sampling something the CIs have
      PROVED; worst case (all near-ties, e.g. Taxi) nothing is frozen and we do full work -> never
      worse than the full method.
    """
    # Budget is tunable at launch (no code edit) via env vars, so we can sweep the time<->rank dial:
    #   MG_RACING_INIT / MG_RACING_ROUND / MG_RACING_CAP / MG_RACING_ROUNDS
    #   MG_RACING_CONF -> confidence (0..1); MG_RACING_Z -> set the per-comparison quantile DIRECTLY
    #   (overrides confidence); MG_RACING_TIE -> tie_margin (log-L half-width below which we call a tie).
    import os as _os
    init_batch = int(_os.environ.get("MG_RACING_INIT", init_batch))
    round_batch = int(_os.environ.get("MG_RACING_ROUND", round_batch))
    max_tries_cap = int(_os.environ.get("MG_RACING_CAP", max_tries_cap))
    max_rounds = int(_os.environ.get("MG_RACING_ROUNDS", max_rounds))
    confidence = float(_os.environ.get("MG_RACING_CONF", confidence))
    tie_margin = float(_os.environ.get("MG_RACING_TIE", tie_margin))
    _z_override = _os.environ.get("MG_RACING_Z")
    # --- v3 improvements (opt-in, default OFF so plain racing is unchanged) ---
    # #1 REINVEST: after the race decides the bottom, pour the leftover budget into the TOP-K
    #    contenders' arms up to the per-arm cap, so the real candidates for the true fault get
    #    brute-force-quality estimates (fixes racing's under-sampling rank ceiling).
    # #2 RANKDIFF: order the top-K by a CRN pairwise-difference tournament (low-variance) instead
    #    of noisy absolute scores.
    # JEFFREYS: rank with the (hits+0.5)/(n+1) point estimate (matches brute-force/wwmg, no 1e-12 floor).
    reinvest_top = _os.environ.get("MG_RACING_REINVEST", "0") == "1"
    rank_bydiff = _os.environ.get("MG_RACING_RANKDIFF", "0") == "1"
    topk_protect = int(_os.environ.get("MG_RACING_TOPK", "5"))
    use_jeffreys_rank = _os.environ.get("MG_RACING_JEFFREYS", "0") == "1"

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    S_0 = initial_obs
    assert comparators[domain_name](observations[0], S_0)
    assert len(observations) <= MAX_STATES, (
        f"trajectory length {len(observations)} exceeds MAX_STATES {MAX_STATES}")
    comparator = comparators[domain_name]

    diagnosis_time_sec_start = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    # ----- build the gap list (start state, observed end state, hidden length, shared seed base) -----
    gaps = []
    last_observed_index = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({
            "idx": len(gaps),
            "start": observations[last_observed_index],
            "end": observations[i],
            "length": i - last_observed_index,
            # shared across ALL (fault,rate) for this gap -> Common Random Numbers.
            # last_observed_index puts each gap on its own residue class mod MAX_STATES (no collisions).
            "seed": diagnosis_seed + last_observed_index,
        })
        last_observed_index = i
    G = len(gaps)

    # ----- per (fault, rate, gap): the HIT VECTOR (0/1 per trace), aligned by trace index so that a
    # given index uses the SAME random seed across every fault/rate (Common Random Numbers). Storing
    # the vectors (not just a count) lets us measure the CORRELATION between two faults, hence the
    # variance of their DIFFERENCE -- the key to deciding comparisons cheaply. -----
    H = {(f, r, g["idx"]): [] for f in faults for r in rates for g in gaps}
    frozen_rate = set()   # (unused in v2; kept for output-schema compatibility)
    # per-comparison normal quantile: direct MG_RACING_Z wins; else map confidence -> z finely so a
    # confidence sweep actually moves the rank/sims dial (the old 2-step rule was too coarse).
    if _z_override is not None:
        z = float(_z_override)
    else:
        _Z_TABLE = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.9600, 0.975: 2.2414,
                    0.99: 2.5758, 0.995: 2.8070, 0.999: 3.2905}
        z = _Z_TABLE.get(round(confidence, 3))
        if z is None:
            # interpolate/standard-normal inverse-CDF for arbitrary confidence values
            try:
                from statistics import NormalDist as _ND
                z = _ND().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
            except Exception:
                z = 1.96 if confidence <= 0.95 else 2.576

    def sample(f, r, gidx, n):
        """Run n MORE traces for (f,r,gap), continuing the seed sequence (CRN-aligned by index)."""
        a = H[(f, r, gidx)]
        g = gaps[gidx]
        fm = candidate_fault_modes[f]
        base = g["seed"]; start = g["start"]; end = g["end"]; length = g["length"]
        rng = random.Random()
        for i in range(len(a), len(a) + n):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(start, length, fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            a.append(1 if comparator(nxt, end) else 0)

    _EPS = 1e-6

    def phat(f, r, gidx):
        a = H[(f, r, gidx)]
        return (sum(a) / len(a)) if a else _EPS

    def L_point(f, r):
        if use_jeffreys_rank:
            s = 0.0
            for g in gaps:
                a = H[(f, r, g["idx"])]; n = len(a)
                p = (sum(a) + 0.5) / (n + 1.0) if n > 0 else 0.5
                s += math.log(p)
            return s
        return sum(math.log(max(phat(f, r, g["idx"]), 1e-12)) for g in gaps)

    def best_rate(f):
        return max(rates, key=lambda r: L_point(f, r))

    def diff_decision(A, rA, B, rB):
        """Decide the sign of D = L(A,rA) - L(B,rB) = sum_g (log pA_g - log pB_g), using the CRN
        PAIRED variance (delta method): per gap, over the common trace prefix (same seeds),
          var_g = (1-a)/(a n) + (1-b)/(b n) - 2(pab - a b)/(a b n),
        where a,b are the two hit-rates and pab the co-hit rate. The -2*cov term is what shrinks the
        difference's variance far below the two marginals. Returns (D_hat, half_width)."""
        D = 0.0; var = 0.0
        for g in gaps:
            gi = g["idx"]
            Xa = H[(A, rA, gi)]; Yb = H[(B, rB, gi)]
            n = min(len(Xa), len(Yb))
            if n == 0:
                return 0.0, float("inf")
            xa = np.frombuffer(bytes(Xa[:n]), dtype=np.uint8)
            yb = np.frombuffer(bytes(Yb[:n]), dtype=np.uint8)
            a = min(max(xa.mean(), _EPS), 1.0 - 1e-9)
            b = min(max(yb.mean(), _EPS), 1.0 - 1e-9)
            pab = float(np.dot(xa, yb)) / n
            D += math.log(a) - math.log(b)
            var += (1 - a) / (a * n) + (1 - b) / (b * n) - 2.0 * (pab - a * b) / (a * b * n)
        var = max(var, 0.0)
        return D, z * math.sqrt(var)

    # ----- 1. seed every (pair, gap) with a small batch -----
    for f in faults:
        for r in rates:
            for g in gaps:
                sample(f, r, g["idx"], init_batch)

    # A fault is HOPELESS if, at every rate, it never reproduces a single observed transition
    # (0 hits across all gaps) -> its likelihood sits at the floor and it can't be told apart from
    # any other hopeless fault. Two hopeless faults are a genuine tie: their mutual order is
    # meaningless and must NOT block the confidence-stop (otherwise the useless bottom of the ranking
    # keeps the whole instance sampling forever).
    def hopeless(f):
        return all(all(sum(H[(f, r, g["idx"])]) == 0 for g in gaps) for r in rates)

    # ----- 2. racing rounds: decide ADJACENT comparisons in the current order via the paired diff CI.
    # Refine only the undecided adjacent pairs, on the gap contributing the most variance, sampling
    # BOTH faults (keeps the CRN pairing). A pair is auto-resolved when both faults are hopeless.
    num_rounds = 0
    stop_reason = "decided"
    while True:
        order = sorted(faults, key=lambda f: L_point(f, best_rate(f)), reverse=True)
        brate = {f: best_rate(f) for f in order}
        hop = {f: hopeless(f) for f in faults}

        undecided = []
        for k in range(len(order) - 1):
            A, B = order[k], order[k + 1]
            # both hopeless -> genuine tie at the bottom, resolved (don't waste budget).
            # A above and B hopeless (A not) -> A clearly wins, resolved.
            if hop[A] and hop[B]:
                continue
            if hop[B] and not hop[A]:
                continue
            D, half = diff_decision(A, brate[A], B, brate[B])
            # A pair is RESOLVED when either: A is proven strictly above B (D - half > 0), OR the
            # difference is pinned to within tie_margin (half < tie_margin) -> we are CONFIDENT it is a
            # (near-)tie, so more sampling is pointless. Otherwise it is genuinely uncertain -> refine.
            if (D - half > 0) or (half < tie_margin):
                continue
            undecided.append((A, brate[A], B, brate[B]))

        if not undecided:
            stop_reason = "decided"; break
        if num_rounds >= max_rounds:
            stop_reason = "max_rounds"; break

        did_sample = False
        for (A, rA, B, rB) in undecided:
            # gap with the largest (marginal) variance contribution that isn't at the cap
            best_g, best_v = None, -1.0
            for g in gaps:
                gi = g["idx"]
                nmin = min(len(H[(A, rA, gi)]), len(H[(B, rB, gi)]))
                if nmin >= max_tries_cap:
                    continue
                nn = max(nmin, 1)
                a = min(max(phat(A, rA, gi), _EPS), 1.0 - 1e-9)
                b = min(max(phat(B, rB, gi), _EPS), 1.0 - 1e-9)
                v = (1 - a) / (a * nn) + (1 - b) / (b * nn)
                if v > best_v:
                    best_v, best_g = v, gi
            if best_g is not None:
                sample(A, rA, best_g, round_batch)
                sample(B, rB, best_g, round_batch)
                did_sample = True
        if not did_sample:
            stop_reason = "budget_exhausted"; break
        num_rounds += 1

    # ----- 2b. REINVEST (#1): spend the budget the race saved on the TOP-K contenders, filling
    # all their (rate, gap) arms up to the per-arm cap so the true fault (almost always in the top
    # cluster) gets a brute-force-quality estimate -- same total budget ceiling as brute-force, but
    # concentrated where the ranking is actually decided. -----
    reinvested = 0
    if reinvest_top:
        full_budget = len(H) * max_tries_cap
        spent = sum(len(v) for v in H.values())
        order_now = sorted(faults, key=lambda f: L_point(f, best_rate(f)), reverse=True)
        top = order_now[:max(topk_protect, 2)]
        while spent < full_budget:
            cand = [(f, r, g["idx"]) for f in top for r in rates for g in gaps
                    if len(H[(f, r, g["idx"])]) < max_tries_cap]
            if not cand:
                break
            f, r, gi = min(cand, key=lambda k: len(H[k]))
            k = min(round_batch, max_tries_cap - len(H[(f, r, gi)]), full_budget - spent)
            if k <= 0:
                break
            sample(f, r, gi, k); spent += k; reinvested += k
        stop_reason = stop_reason + "+reinvest"

    # ----- 3. build outputs (mirror the full ufr method) -----
    log_prob_total_per_fault_and_rate = {f: {r: L_point(f, r) for r in rates} for f in faults}
    best_rate_per_fault = {}
    best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]

    if rank_bydiff:
        # #2: order the TOP-K by a Copeland tournament on CRN pairwise differences (low variance),
        # keep the rest by absolute score below them.
        base_order = [f for f, _ in sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)]
        K = min(max(topk_protect, 2), len(base_order))
        top = base_order[:K]; rest = base_order[K:]
        wins = {f: 0 for f in top}; margin = {f: 0.0 for f in top}
        for i in range(len(top)):
            for j in range(i + 1, len(top)):
                A = top[i]; B = top[j]
                D, _half = diff_decision(A, best_rate_per_fault[A], B, best_rate_per_fault[B])
                if D > 0: wins[A] += 1
                elif D < 0: wins[B] += 1
                margin[A] += D; margin[B] -= D
        top_sorted = sorted(top, key=lambda f: (wins[f], margin[f]), reverse=True)
        ordered = top_sorted + rest
        sorted_faults = [(f, best_logL_per_fault[f]) for f in ordered]
    else:
        sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    T = max(G, 1)
    sorted_faults_geo = [(fault, math.exp(logL / T)) for fault, logL in sorted_faults]

    total_traces = sum(len(v) for v in H.values())
    # what the FULL method would have sampled if every (pair,gap) ran to the cap (a conservative
    # upper baseline for the speedup, machine-independent):
    full_baseline_traces = len(H) * max_tries_cap

    extra_output = ""
    for fault, logL in sorted_faults:
        curr = (f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}")
        extra_output += curr + "\n"

    diagnosis_time_sec = time.time() - diagnosis_time_sec_start
    output = {}
    output["diagnosis_time_sec"] = diagnosis_time_sec
    output["diagnosis_time_ms"] = diagnosis_time_sec * 1000
    output["avg_gap_time"] = 0.0
    output["num_gaps"] = G
    output["sorted_faults"] = sorted_faults
    output["sorted_faults_with_exp_val"] = sorted_faults_geo
    output["best_rate_per_fault"] = best_rate_per_fault
    output["log_prob_total_per_fault_and_rate"] = log_prob_total_per_fault_and_rate
    output["fault_rate_candidates"] = fault_rate_candidates
    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output
    # racing-specific stats
    output["racing_total_traces"] = total_traces
    output["racing_full_baseline_traces"] = full_baseline_traces
    output["racing_trace_speedup_vs_cap"] = full_baseline_traces / total_traces if total_traces else None
    output["racing_num_rounds"] = num_rounds
    output["racing_frozen_rate_pairs"] = len(frozen_rate)
    output["racing_stop_reason"] = stop_reason
    output["racing_confidence"] = confidence
    # sweep knobs recorded per instance so the xlsx is self-describing (config -> rank/sims)
    output["racing_z"] = z
    output["racing_tie_margin"] = tie_margin
    output["racing_cap"] = max_tries_cap
    output["racing_init_batch"] = init_batch
    output["racing_round_batch"] = round_batch
    output["racing_reinvest"] = int(reinvest_top)
    output["racing_reinvested_traces"] = reinvested
    output["racing_rank_bydiff"] = int(rank_bydiff)
    output["racing_topk"] = topk_protect
    output["racing_jeffreys"] = int(use_jeffreys_rank)
    # keep the columns the ufr path also emits, so the xlsx schema lines up
    output["adaptive_total_calls"] = len(H)
    output["adaptive_avg_real_tries"] = total_traces / len(H) if H else 0

    print(f"\n===== RACING done: stop={stop_reason} rounds={num_rounds} "
          f"traces={total_traces} (cap-baseline {full_baseline_traces}, "
          f"~{output['racing_trace_speedup_vs_cap']:.1f}x) frozen_rates={len(frozen_rate)}/"
          f"{len(faults)*len(rates)} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_RACE(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """RACE -- dedicated, HARDCODED fixed-CONFIDENCE racing diagnoser (mg_method='race').

    Produces a FULL ranking of all faults (nothing is discarded); it spends traces only to resolve
    the adjacent boundaries whose order isn't yet confident. Fixed-CONFIDENCE: the ONLY stop is
    confidence (every adjacent pair confidently DECIDED or confidently TIED) -- so total sims VARY per
    instance (that is the comparison axis vs brute/wwmg/ucb, not a fixed N).

    ARM = a fault; score L(f) = max over (live) rate of sum_gaps log p_jeffreys(f,r,g).

    CRN paired difference (the whole point): since trace i of a gap uses the same seed for every fault
    (seed depends on gap+index only), fault A and B are simulated under identical randomness. The
    decision for a pair uses the PAIRED difference D = L(A)-L(B) whose variance is shrunk by the
    co-hit covariance:  var_g = (1-a)/(a n) + (1-b)/(b n) - 2(pab - a b)/(a b n). Far fewer traces to
    get the SIGN of D than to pin each absolute L.

    Procedure:
      0. HONEST INIT -- seed every (fault,rate,gap) with INIT traces (so no rate/fault is judged on noise).
      1. RACE (to confidence): rank faults by best-rate L; for each ADJACENT pair (A,B):
           decided if A confidently above B (D - half > 0) OR a confident tie (half < tie_margin);
           else UNDECIDED -> refine:
             * DECISION (heavy): sample A@bestRate and B@bestRate on the gap with the largest paired
               var_g (the gap limiting the decision) -- batch_dec.
             * KEEP-ALIVE (light): every still-LIVE non-best rate of A and of B gets a small batch on
               ITS OWN widest-Wilson-CI gap -- batch_keep -- so a truly-best-but-unlucky rate can climb.
             * FREEZE a rate only when its L-interval is confidently below another live rate's low end.
         Hopeless faults (0 hits everywhere) are treated as genuine ties so they don't block the stop.
         A pair whose decision gaps are all at the safety cap is treated as resolved (can't refine further).
      2. RANK by each fault's best-rate Jeffreys L -> real_fault_rank. Same scorer as brute/wwmg/ucb.

    INPUT (env):  MG_RACE_CONF (confidence, default 0.95; sweep 0.95/0.97),
                  MG_RACE_INIT (honest init per (f,r,gap), default 50).
    HARDCODED:    batch_dec=20, batch_keep=10, tie_margin=0.05, per-estimate safety cap=2000,
                  Jeffreys ranking, CRN paired var_g decision gap, within-fault rate-freeze."""
    import os as _os
    confidence = float(_os.environ.get("MG_RACE_CONF", "0.95"))
    init_batch = int(_os.environ.get("MG_RACE_INIT", "50"))
    # hardcoded method constants
    batch_dec = 20       # heavy batch: best-rate decision sampling on the max-var_g gap
    batch_keep = 10      # light batch: keep-alive for each live non-best rate on its widest-CI gap
    tie_margin = 0.05    # a pair with half-width < this (in log-L) is a CONFIDENT tie -> resolved
    max_tries_cap = 2000 # per-(f,r,gap) safety cap so genuine ties can't spin forever
    try:
        from statistics import NormalDist as _ND
        z = _ND().inv_cdf(1.0 - (1.0 - confidence) / 2.0)
    except Exception:
        z = 1.96 if confidence <= 0.95 else 2.576

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)
    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    _EPS = 1e-6

    H = {(f, r, g["idx"]): [] for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, n):
        a = H[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(len(a), len(a) + n):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            a.append(1 if comparator(nxt, g["end"]) else 0)

    def jeff_p(f, r, gi):
        a = H[(f, r, gi)]; n = len(a)
        return (sum(a) + 0.5) / (n + 1.0) if n > 0 else 0.5

    def phat(f, r, gi):
        a = H[(f, r, gi)]
        return (sum(a) / len(a)) if a else _EPS

    def L_point(f, r):
        return sum(math.log(jeff_p(f, r, g["idx"])) for g in gaps)

    def wilson_lohi(a):
        n = len(a)
        if n == 0:
            return 1e-12, 1.0
        zz = 1.96; p = sum(a) / n; den = 1.0 + zz * zz / n
        c = (p + zz * zz / (2 * n)) / den
        hw = (zz / den) * math.sqrt(p * (1 - p) / n + zz * zz / (4 * n * n))
        return max(c - hw, 1e-12), min(c + hw, 1.0)

    def gap_logwidth(f, r, gi):
        lo, hi = wilson_lohi(H[(f, r, gi)])
        return math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12))

    frozen = set()  # (f, r) rates proven not to be their fault's best

    def rate_interval(f, r):
        Lp = 0.0; sq = 0.0
        for g in gaps:
            gi = g["idx"]
            Lp += math.log(jeff_p(f, r, gi))
            lo, hi = wilson_lohi(H[(f, r, gi)])
            hw = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
            sq += hw * hw
        H_ = math.sqrt(sq)
        return Lp, Lp - H_, Lp + H_

    def live_rates(f):
        return [r for r in rates if (f, r) not in frozen] or rates

    def best_rate(f):
        return max(live_rates(f), key=lambda r: L_point(f, r))

    def refreeze_rates(f):
        lr = [r for r in rates if (f, r) not in frozen]
        if len(lr) <= 1:
            return
        ivs = {r: rate_interval(f, r) for r in lr}
        best_low = max(ivs[r][1] for r in lr)
        for r in lr:
            if ivs[r][2] < best_low:
                frozen.add((f, r))

    def diff_decision(A, rA, B, rB):
        """(D, half) for D = L(A,rA) - L(B,rB), using the CRN paired variance (the -2cov term)."""
        D = 0.0; var = 0.0
        for g in gaps:
            gi = g["idx"]
            Xa = H[(A, rA, gi)]; Yb = H[(B, rB, gi)]
            n = min(len(Xa), len(Yb))
            if n == 0:
                return 0.0, float("inf")
            xa = np.frombuffer(bytes(Xa[:n]), dtype=np.uint8)
            yb = np.frombuffer(bytes(Yb[:n]), dtype=np.uint8)
            a = min(max(xa.mean(), _EPS), 1.0 - 1e-9)
            b = min(max(yb.mean(), _EPS), 1.0 - 1e-9)
            pab = float(np.dot(xa, yb)) / n
            D += math.log(a) - math.log(b)
            var += (1 - a) / (a * n) + (1 - b) / (b * n) - 2.0 * (pab - a * b) / (a * b * n)
        return D, z * math.sqrt(max(var, 0.0))

    def max_vargap(A, rA, B, rB):
        """The gap with the largest marginal variance of the paired difference, skipping capped gaps."""
        best_g, best_v = None, -1.0
        for g in gaps:
            gi = g["idx"]
            nmin = min(len(H[(A, rA, gi)]), len(H[(B, rB, gi)]))
            if nmin >= max_tries_cap:
                continue
            nn = max(nmin, 1)
            a = min(max(phat(A, rA, gi), _EPS), 1.0 - 1e-9)
            b = min(max(phat(B, rB, gi), _EPS), 1.0 - 1e-9)
            v = (1 - a) / (a * nn) + (1 - b) / (b * nn)
            if v > best_v:
                best_v, best_g = v, gi
        return best_g

    def hopeless(f):
        return all(all(sum(H[(f, r, g["idx"])]) == 0 for g in gaps) for r in rates)

    # 0. HONEST INIT
    for f in faults:
        for r in rates:
            for g in gaps:
                sample(f, r, g["idx"], init_batch)
    for f in faults:
        refreeze_rates(f)

    # 1. RACE to confidence
    num_rounds = 0; stop_reason = "decided"
    while True:
        order = sorted(faults, key=lambda f: L_point(f, best_rate(f)), reverse=True)
        brate = {f: best_rate(f) for f in order}
        hop = {f: hopeless(f) for f in faults}
        undecided = []
        for k in range(len(order) - 1):
            A, B = order[k], order[k + 1]
            if hop[A] and hop[B]:
                continue
            if hop[B] and not hop[A]:
                continue
            D, half = diff_decision(A, brate[A], B, brate[B])
            if (D - half > 0) or (half < tie_margin):
                continue
            if max_vargap(A, brate[A], B, brate[B]) is None:
                continue  # decision gaps all at cap -> can't refine; treat as resolved
            undecided.append((A, B))
        if not undecided:
            stop_reason = "decided"; break
        did = False
        for (A, B) in undecided:
            gi = max_vargap(A, brate[A], B, brate[B])
            if gi is not None:
                sample(A, brate[A], gi, batch_dec)
                sample(B, brate[B], gi, batch_dec)
                did = True
            for F in (A, B):
                bf = brate[F]
                for r in live_rates(F):
                    if r == bf:
                        continue
                    cand = [g["idx"] for g in gaps if len(H[(F, r, g["idx"])]) < max_tries_cap]
                    if not cand:
                        continue
                    gk = max(cand, key=lambda gi2: gap_logwidth(F, r, gi2))
                    sample(F, r, gk, batch_keep); did = True
            refreeze_rates(A); refreeze_rates(B)
        if not did:
            stop_reason = "capped"; break
        num_rounds += 1

    # 2. RANK by best-rate Jeffreys L (same scorer as brute/wwmg/ucb)
    log_prob_total = {f: {r: L_point(f, r) for r in rates} for f in faults}
    best_rate_per_fault = {}; best_logL = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total[f][r])
        best_rate_per_fault[f] = br
        best_logL[f] = log_prob_total[f][br]
    sorted_faults = sorted(best_logL.items(), key=lambda x: x[1], reverse=True)
    total_traces = sum(len(v) for v in H.values())
    T = max(G, 1)

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}\n"

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "race_total_traces": total_traces,
        "race_confidence": confidence,
        "race_z": z,
        "race_init_batch": init_batch,
        "race_num_rounds": num_rounds,
        "race_frozen_rate_pairs": len(frozen),
        "race_stop_reason": stop_reason,
        "adaptive_total_calls": len(H),
        "adaptive_avg_real_tries": total_traces / len(H) if H else 0,
    }
    print(f"\n===== RACE done: stop={stop_reason} conf={confidence} init={init_batch} rounds={num_rounds} "
          f"traces={total_traces} frozen_rates={len(frozen)}/{len(faults) * len(rates)} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FRG(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """UCB VARIANT 1 -- ARM = (fault, rate, gap).  Dedicated, HARDCODED diagnoser for the
    bruteforce-improvement study (mg_method = 'ucb_frg'). Self-contained: shares no logic with the
    coarse-arm ucbv variants; only the shared infrastructure (execute_one_trace / load_trained_model /
    make_wrapped_env / comparators) is common.

    One bandit arm per (fault, rate, gap). Spend the SAME total budget as brute-force fixed-N
    (B = N * |faults| * |rates| * |gaps|) but allocate it greedily with UCB1:

        UCB(f,r,g) = p_jeffreys(f,r,g)  +  C * sqrt( ln(all) / n_{f,r,g} )
          exploit  p_jeffreys = (hits+0.5)/(n+1)   -- the SAME Jeffreys estimate used to rank, in [0,1].
          explore  C * sqrt( ln(all) / n )         -- all = total sims so far over EVERY arm,
                                                       n   = sims on THIS arm. Few samples -> big bonus.

    Procedure:
      0. INIT   -- pull every (fault,rate,gap) arm INIT_BATCH times (uniform warm-up; gives each arm a
                   first estimate and makes all faults score over the same gaps -> comparable).
      1. LOOP   -- while budget remains: pull the single LIVE arm with the largest UCB, add BATCH sims,
                   then re-run FREEZE (after EVERY pull). FREEZE has two parts, IDENTICAL to wwmg:
                     (a) RATE freeze    -- a rate whose L-interval upper end is below another live
                         rate's lower end can't be that fault's best rate -> stop refining it; and
                     (b) FAULT freeze (neighbour separation) -- rank faults by score; a fault is
                         "decided" (frozen) once it is separated from BOTH its ranking neighbours
                         (its low > the next fault's high, AND the previous fault's low > its high).
      2. RANK   -- each fault scored by its best rate's Jeffreys log-likelihood summed over all gaps,
                   sorted descending. IDENTICAL scoring to brute-force / wwmg; only ALLOCATION differs.

    Estimators: Jeffreys point (hits+0.5)/(n+1) for ranking (boundary-safe, no 1e-12 floor); 95% Wilson
    score interval for the freeze intervals. Per-gap Common-Random-Numbers seeding (base + i*MAX_STATES).

    HARDCODED method constants (fixed for the whole comparison; NOT env-tunable):
        INIT_BATCH = 30                        uniform warm-up sims per arm
        FREEZE     = True                      prune dominated rates + decide faults (wwmg neighbour
                                               rule); re-run after EVERY pull (no recheck knob)
        BATCH      = 100 if N>=200 else 20      pull size (matches brute/wwmg batch convention)
    Only the two STUDY VARIABLES are read from the environment:
        MG_UCB_FRG_C   exploration constant C   (sweep: {0.25,0.5,1.0,1.414,2.0,3.0,4.0})
        MG_UCB_FRG_N   per-estimate budget N    (sweep: {50,100,200,400,800})
    """
    import os as _os
    # --- the only two tunables: the study variables swept on the cluster ---
    C = float(_os.environ.get("MG_UCB_FRG_C", "1.4142"))
    budget_N = int(_os.environ.get("MG_UCB_FRG_N", "100"))
    # --- hardcoded method constants (fixed for the comparison) ---
    init_batch = 30
    do_freeze = True
    batch = 100 if budget_N >= 200 else 20
    # refreeze cadence: re-run FREEZE every `recheck` pulls (default 20, matching the fast prior
    # adaptive runs). refreeze is O(faults*rates*gaps) per call, so for many-gap instances doing it
    # every single pull (recheck=1) is costly; 20 keeps the overhead low. Fixed for the study.
    recheck = int(_os.environ.get("MG_UCB_FRG_RECHECK", "20"))

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    n_arms = len(faults) * len(rates) * len(gaps)
    total_budget = budget_N * n_arms

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def jeff(a):
        return (a["hits"] + 0.5) / (a["n"] + 1.0)

    def wilson(a):
        n = a["n"]
        if n == 0:
            return 1e-12, 1.0
        z = 1.96; phat = a["hits"] / n; denom = 1.0 + z * z / n
        center = (phat + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        return max(center - half, 1e-12), min(center + half, 1.0)

    def pair_interval(f, r):
        Lp = 0.0; sq = 0.0
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            Lp += math.log(jeff(a))
            lo, hi = wilson(a)
            h = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
            sq += h * h
        H = math.sqrt(sq)
        return Lp, Lp - H, Lp + H

    frozen_rates = set()      # (fault, rate) pairs proven not to be their fault's best rate
    decided_faults = set()    # faults whose rank is locked vs BOTH neighbours (frozen; wwmg rule)

    def fault_score(f):
        """(L_point, L_lo, L_hi, best_rate) for a fault at its best live rate."""
        live = [r for r in rates if (f, r) not in frozen_rates] or rates
        ivs = {r: pair_interval(f, r) for r in live}
        best_r = max(live, key=lambda r: ivs[r][0])
        Lp = ivs[best_r][0]
        Llo = max(ivs[r][1] for r in live)
        Lhi = max(ivs[r][2] for r in live)
        return Lp, Llo, Lhi, best_r

    def refreeze_decide():
        """Freeze dominated rates; decide (freeze) faults whose rank is fixed vs both neighbours.
        IDENTICAL rule to wwmg's refreeze_decide. Returns the still-undecided fault set."""
        # (a) RATE freeze: a rate whose interval upper end is below another live rate's low end
        for f in faults:
            if f in decided_faults:
                continue
            live = [r for r in rates if (f, r) not in frozen_rates]
            if len(live) <= 1:
                continue
            ivs = {r: pair_interval(f, r) for r in live}
            best_low = max(ivs[r][1] for r in live)
            for r in live:
                if ivs[r][2] < best_low:
                    frozen_rates.add((f, r))
        # (b) FAULT freeze: decide faults separated from BOTH ranking neighbours (neighbour separation)
        sc = {f: fault_score(f) for f in faults}
        order = sorted(faults, key=lambda f: sc[f][0], reverse=True)
        undec = set()
        for k in range(len(order) - 1):
            A, B = order[k], order[k + 1]
            if not (sc[A][1] > sc[B][2]):   # A's low not above B's high -> order not yet confident
                undec.add(A); undec.add(B)
        for f in faults:
            if f not in undec:
                decided_faults.add(f)
        return undec

    # ---- init: pull every arm once (init_batch) ----
    for f in faults:
        for r in rates:
            for g in gaps:
                sample(f, r, g["idx"], min(init_batch, budget_N))
    spent = sum(a["n"] for a in acc.values())
    if do_freeze:
        refreeze_decide()

    # ---- UCB loop (re-run FREEZE every `recheck` pulls) ----
    picks = 0; stop_reason = "budget"
    while spent < total_budget:
        all_n = spent
        best_key = None; best_u = -1e18
        for f in faults:
            if do_freeze and f in decided_faults:
                continue
            for r in rates:
                if do_freeze and (f, r) in frozen_rates:
                    continue
                for g in gaps:
                    a = acc[(f, r, g["idx"])]
                    u = jeff(a) + C * math.sqrt(math.log(max(all_n, 2.0)) / a["n"])
                    if u > best_u:
                        best_u = u; best_key = (f, r, g["idx"])
        if best_key is None:
            stop_reason = "all_decided"; break
        k = min(batch, total_budget - spent)
        if k <= 0:
            break
        sample(best_key[0], best_key[1], best_key[2], k); spent += k; picks += 1
        if do_freeze and picks % recheck == 0:
            refreeze_decide()

    # ---- rank by best-rate Jeffreys logL over all gaps (same scoring as brute-force/wwmg) ----
    def L_point(f, r):
        return sum(math.log(jeff(acc[(f, r, g["idx"])])) for g in gaps)
    log_prob_total_per_fault_and_rate = {f: {r: L_point(f, r) for r in rates} for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    total_traces = sum(a["n"] for a in acc.values())
    T = G

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}\n"

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "ucb_total_traces": total_traces,
        "ucb_total_budget": total_budget,
        "ucb_budget_N": budget_N,
        "ucb_C": C,
        "ucb_init_batch": init_batch,
        "ucb_batch": batch,
        "ucb_freeze": int(do_freeze),
        "ucb_picks": picks,
        "ucbfrg_rate_freezes": len(frozen_rates),      # # of (fault,rate) rate-freezes this diagnosis
        "ucbfrg_fault_freezes": len(decided_faults),   # # of entire-fault freezes this diagnosis
        "ucb_frozen_rates": len(frozen_rates),
        "ucb_frozen_faults": len(decided_faults),
        "ucb_stop_reason": stop_reason,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== UCB_FRG done: stop={stop_reason} C={C} N={budget_N} picks={picks} "
          f"traces={total_traces}/{total_budget} rate_freezes={len(frozen_rates)} "
          f"fault_freezes={len(decided_faults)} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """UCB VARIANT 2 -- ARM = (fault, rate).  Dedicated, HARDCODED diagnoser (mg_method = 'ucb_fr').
    The combine-wwmg-and-UCB idea: a bandit over the COARSE (fault, rate) arm, with wwmg's own rule for
    WHICH GAP to spend on. Self-contained; shares only the common infra (execute_one_trace /
    load_trained_model / make_wrapped_env / comparators).

    One bandit arm per (fault, rate) -- len(faults)*len(rates) arms, NOT per gap. UCB chooses which
    PAIR to invest the next batch in; wwmg's rule chooses WHICH gap of that pair to spend it on:

        UCB(f,r) = geomean_g p_jeffreys(f,r,g)  +  C * sqrt( ln(all) / n_arm )
          exploit  geomean over the pair's gaps of (hits+0.5)/(n+1)  -- a [0,1] reward (geometric mean
                   of the per-gap Jeffreys hit-rates, i.e. exp(L/G)).
          explore  C * sqrt( ln(all) / n_arm )  -- all = total sims so far over EVERY arm,
                   n_arm = sims over ALL of this pair's gaps.

    Procedure:
      0. INIT   -- seed EVERY (fault, rate, gap) with INIT_BATCH sims (uniform warm-up), so every pair
                   scores L over the SAME gaps -> fault scores stay comparable. Then run FREEZE once.
      1. LOOP   -- while budget remains: pull the max-UCB LIVE arm, and add a batch to that pair's
                   WIDEST-Wilson-CI gap (its currently most UNCERTAIN estimate -- exactly wwmg's
                   within-pair rule). Every RECHECK pulls re-run FREEZE (identical to wwmg / ucb_frg):
                     (a) RATE freeze    -- a rate whose L-interval upper end is below another live
                         rate's lower end can't be that fault's best rate -> stop refining it; and
                     (b) FAULT freeze (neighbour separation) -- a fault is "decided" (frozen) once it
                         is separated from BOTH its ranking neighbours.
      2. RANK   -- each fault scored by its best rate's Jeffreys log-likelihood over all gaps, sorted.
                   IDENTICAL scoring to brute-force / wwmg / ucb_frg; only the ALLOCATION differs.

    Estimators: Jeffreys point for ranking; 95% Wilson interval for freeze + the widest-CI gap pick.
    Per-gap Common-Random-Numbers seeding (base + i*MAX_STATES). Total budget = N*faults*rates*gaps
    (== brute-force fixed-N), so comparisons are at equal budget.

    HARDCODED method constants (fixed for the study; NOT env-tunable):
        INIT_BATCH = 30                        uniform warm-up sims per (fault,rate,gap)
        FREEZE     = True                      rate freeze + fault neighbour-separation freeze
        RECHECK    = 20                        re-run FREEZE every 20 pulls
        BATCH      = 100 if N>=200 else 20      pull size
    Only the two STUDY VARIABLES are read from the environment:
        MG_UCB_FR_C   exploration constant C   (sweep: {1.4142, 2.0})
        MG_UCB_FR_N   per-estimate budget N    (sweep: {50,100,200,400,800})
    """
    import os as _os
    # --- the only two tunables (study variables) ---
    C = float(_os.environ.get("MG_UCB_FR_C", "1.4142"))
    budget_N = int(_os.environ.get("MG_UCB_FR_N", "100"))
    # --- hardcoded method constants ---
    init_batch = 30
    do_freeze = True
    recheck = 20
    batch = 100 if budget_N >= 200 else 20

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    n_arms = len(faults) * len(rates)
    total_budget = budget_N * len(faults) * len(rates) * len(gaps)   # == brute-force fixed-N

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def jeff(a):
        return (a["hits"] + 0.5) / (a["n"] + 1.0)

    def wilson(a):
        n = a["n"]
        if n == 0:
            return 1e-12, 1.0
        z = 1.96; phat = a["hits"] / n; denom = 1.0 + z * z / n
        center = (phat + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        return max(center - half, 1e-12), min(center + half, 1.0)

    def gap_logwidth(a):
        lo, hi = wilson(a)
        return math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12))

    def arm_reward(f, r):   # geometric mean of per-gap Jeffreys rates (in [0,1]) = exp(L/G)
        s = 0.0
        for g in gaps:
            s += math.log(jeff(acc[(f, r, g["idx"])]))
        return math.exp(s / G)

    def arm_total_n(f, r):
        return sum(acc[(f, r, g["idx"])]["n"] for g in gaps)

    def pick_gap(f, r):   # wwmg rule: the pair's widest-Wilson-CI (most uncertain) gap, log-space
        return max((g["idx"] for g in gaps),
                   key=lambda gi: gap_logwidth(acc[(f, r, gi)]))

    def pair_interval(f, r):
        Lp = 0.0; sq = 0.0
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            Lp += math.log(jeff(a))
            lo, hi = wilson(a)
            h = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
            sq += h * h
        H = math.sqrt(sq)
        return Lp, Lp - H, Lp + H

    frozen_rates = set()      # (fault, rate) pairs proven not to be their fault's best rate
    decided_faults = set()    # faults whose rank is locked vs BOTH neighbours (frozen; wwmg rule)

    def fault_score(f):
        live = [r for r in rates if (f, r) not in frozen_rates] or rates
        ivs = {r: pair_interval(f, r) for r in live}
        best_r = max(live, key=lambda r: ivs[r][0])
        Lp = ivs[best_r][0]
        Llo = max(ivs[r][1] for r in live)
        Lhi = max(ivs[r][2] for r in live)
        return Lp, Llo, Lhi, best_r

    def refreeze_decide():
        for f in faults:
            if f in decided_faults:
                continue
            live = [r for r in rates if (f, r) not in frozen_rates]
            if len(live) <= 1:
                continue
            ivs = {r: pair_interval(f, r) for r in live}
            best_low = max(ivs[r][1] for r in live)
            for r in live:
                if ivs[r][2] < best_low:
                    frozen_rates.add((f, r))
        sc = {f: fault_score(f) for f in faults}
        order = sorted(faults, key=lambda f: sc[f][0], reverse=True)
        undec = set()
        for k in range(len(order) - 1):
            A, B = order[k], order[k + 1]
            if not (sc[A][1] > sc[B][2]):
                undec.add(A); undec.add(B)
        for f in faults:
            if f not in undec:
                decided_faults.add(f)
        return undec

    # ---- init: seed EVERY (fault, rate, gap) uniformly (comparable scores) ----
    for f in faults:
        for r in rates:
            for g in gaps:
                sample(f, r, g["idx"], min(init_batch, budget_N))
    spent = sum(a["n"] for a in acc.values())
    if do_freeze:
        refreeze_decide()

    # ---- UCB loop over (fault, rate) arms; within a pull spend on the widest-CI gap ----
    picks = 0; stop_reason = "budget"
    while spent < total_budget:
        all_n = spent
        best_key = None; best_u = -1e18
        for f in faults:
            if do_freeze and f in decided_faults:
                continue
            for r in rates:
                if do_freeze and (f, r) in frozen_rates:
                    continue
                an = arm_total_n(f, r)
                u = arm_reward(f, r) + C * math.sqrt(math.log(max(all_n, 2.0)) / max(an, 1))
                if u > best_u:
                    best_u = u; best_key = (f, r)
        if best_key is None:
            stop_reason = "all_decided"; break
        k = min(batch, total_budget - spent)
        if k <= 0:
            break
        gidx = pick_gap(best_key[0], best_key[1])
        sample(best_key[0], best_key[1], gidx, k); spent += k; picks += 1
        if do_freeze and picks % recheck == 0:
            refreeze_decide()

    # ---- rank by best-rate Jeffreys logL over all gaps (same scoring as brute/wwmg/ucb_frg) ----
    def L_point(f, r):
        return sum(math.log(jeff(acc[(f, r, g["idx"])])) for g in gaps)
    log_prob_total_per_fault_and_rate = {f: {r: L_point(f, r) for r in rates} for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    total_traces = sum(a["n"] for a in acc.values())
    T = G

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}\n"

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "ucbfr_total_traces": total_traces,
        "ucbfr_total_budget": total_budget,
        "ucbfr_budget_N": budget_N,
        "ucbfr_n_arms": n_arms,
        "ucbfr_C": C,
        "ucbfr_init_batch": init_batch,
        "ucbfr_batch": batch,
        "ucbfr_picks": picks,
        "ucbfr_rate_freezes": len(frozen_rates),
        "ucbfr_fault_freezes": len(decided_faults),
        "ucbfr_stop_reason": stop_reason,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== UCB_FR done: stop={stop_reason} C={C} N={budget_N} picks={picks} "
          f"traces={total_traces}/{total_budget} rate_freezes={len(frozen_rates)} "
          f"fault_freezes={len(decided_faults)} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR_B(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """TOTAL-BUDGET ucb_fr (mg_method = 'ucb_fr_b'). Dedicated, HARDCODED; identical bandit to ucb_fr
    (arm = (fault,rate), UCB with C, spend on widest-Wilson-CI gap, neighbour-separation freeze,
    max-over-rate ranking) EXCEPT two total-budget adjustments so it is comparable to brute_even/_length
    at equal total budget B (independent of trajectory length):

      1. BUDGET: total_budget = B (env MG_UCB_FR_B), not N*F*R*G. Stop when spent >= B.
      2. INIT:   seed every (fault,rate,gap) with
                     init_per_estimate = max(1, min(30, round(0.5 * B / (F*R*G))))
                 i.e. the familiar 30 whenever the budget can afford it (init <= 0.5*B), else half the
                 even-split per-estimate budget -- fits any B, leaves >=half for adaptivity, and caps at
                 30 at high B so surplus goes to the adaptive loop (no INITFRAC sweep needed).

    Only study variable from env: MG_UCB_FR_C (exploration C). Everything else hardcoded.
    """
    import os as _os
    C = float(_os.environ.get("MG_UCB_FR_C", "1.4142"))
    B = int(_os.environ.get("MG_UCB_FR_B", "400000"))   # TOTAL simulation budget for this instance
    do_freeze = True
    recheck = 20

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    n_arms = len(faults) * len(rates)
    num_estimates = len(faults) * len(rates) * len(gaps)
    total_budget = B
    # budget-scaled init: 30 if affordable, else half the even-split per-estimate; floor 1
    even_n = B / max(num_estimates, 1)
    init_per_estimate = max(1, min(30, round(0.5 * even_n)))
    batch = 100 if even_n >= 200 else 20
    # No-init variant (meeting note 'ucb without init'): MG_UCB_FR_NOINIT=1 -> init_per_estimate=0,
    # so the seeding loop below is a no-op and the UCB loop cold-starts, allocating purely via arm
    # selection (unplayed arms carry the max exploration bonus, so they get pulled first). Default
    # off -> ucb_fr_b behaviour (and its committed results) unchanged.
    if _os.environ.get("MG_UCB_FR_NOINIT", "0") == "1":
        init_per_estimate = 0

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def jeff(a):
        return (a["hits"] + 0.5) / (a["n"] + 1.0)

    def wilson(a):
        n = a["n"]
        if n == 0:
            return 1e-12, 1.0
        z = 1.96; phat = a["hits"] / n; denom = 1.0 + z * z / n
        center = (phat + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        return max(center - half, 1e-12), min(center + half, 1.0)

    def gap_logwidth(a):
        lo, hi = wilson(a)
        return math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12))

    def arm_reward(f, r):
        s = 0.0
        for g in gaps:
            s += math.log(jeff(acc[(f, r, g["idx"])]))
        return math.exp(s / G)

    def arm_total_n(f, r):
        return sum(acc[(f, r, g["idx"])]["n"] for g in gaps)

    def pick_gap(f, r):
        return max((g["idx"] for g in gaps),
                   key=lambda gi: gap_logwidth(acc[(f, r, gi)]))

    def pair_interval(f, r):
        Lp = 0.0; sq = 0.0
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            Lp += math.log(jeff(a))
            lo, hi = wilson(a)
            h = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
            sq += h * h
        H = math.sqrt(sq)
        return Lp, Lp - H, Lp + H

    frozen_rates = set()
    decided_faults = set()

    def fault_score(f):
        live = [r for r in rates if (f, r) not in frozen_rates] or rates
        ivs = {r: pair_interval(f, r) for r in live}
        best_r = max(live, key=lambda r: ivs[r][0])
        Lp = ivs[best_r][0]
        Llo = max(ivs[r][1] for r in live)
        Lhi = max(ivs[r][2] for r in live)
        return Lp, Llo, Lhi, best_r

    def refreeze_decide():
        for f in faults:
            if f in decided_faults:
                continue
            live = [r for r in rates if (f, r) not in frozen_rates]
            if len(live) <= 1:
                continue
            ivs = {r: pair_interval(f, r) for r in live}
            best_low = max(ivs[r][1] for r in live)
            for r in live:
                if ivs[r][2] < best_low:
                    frozen_rates.add((f, r))
        sc = {f: fault_score(f) for f in faults}
        order = sorted(faults, key=lambda f: sc[f][0], reverse=True)
        undec = set()
        for k in range(len(order) - 1):
            A, B2 = order[k], order[k + 1]
            if not (sc[A][1] > sc[B2][2]):
                undec.add(A); undec.add(B2)
        for f in faults:
            if f not in undec:
                decided_faults.add(f)
        return undec

    # ---- init: seed EVERY (fault, rate, gap) with the budget-scaled init ----
    for f in faults:
        for r in rates:
            for g in gaps:
                sample(f, r, g["idx"], init_per_estimate)
    spent = sum(a["n"] for a in acc.values())
    if do_freeze:
        refreeze_decide()

    # ---- UCB loop over (fault, rate) arms; spend on the widest-CI gap of the pulled arm ----
    picks = 0; stop_reason = "budget"
    while spent < total_budget:
        all_n = spent
        best_key = None; best_u = -1e18
        for f in faults:
            if do_freeze and f in decided_faults:
                continue
            for r in rates:
                if do_freeze and (f, r) in frozen_rates:
                    continue
                an = arm_total_n(f, r)
                u = arm_reward(f, r) + C * math.sqrt(math.log(max(all_n, 2.0)) / max(an, 1))
                if u > best_u:
                    best_u = u; best_key = (f, r)
        if best_key is None:
            stop_reason = "all_decided"; break
        k = min(batch, total_budget - spent)
        if k <= 0:
            break
        gidx = pick_gap(best_key[0], best_key[1])
        sample(best_key[0], best_key[1], gidx, k); spent += k; picks += 1
        if do_freeze and picks % recheck == 0:
            refreeze_decide()

    # ---- rank by best-rate Jeffreys logL over all gaps (same scoring as brute/wwmg/ucb_fr) ----
    def L_point(f, r):
        return sum(math.log(jeff(acc[(f, r, g["idx"])])) for g in gaps)
    log_prob_total_per_fault_and_rate = {f: {r: L_point(f, r) for r in rates} for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    total_traces = sum(a["n"] for a in acc.values())
    T = G

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}\n"

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "ucbfr_total_traces": total_traces,
        "ucbfr_total_budget": total_budget,
        "ucbfr_n_arms": n_arms,
        "ucbfr_C": C,
        "ucbfr_init_batch": init_per_estimate,
        "ucbfr_batch": batch,
        "ucbfr_picks": picks,
        "ucbfr_rate_freezes": len(frozen_rates),
        "ucbfr_fault_freezes": len(decided_faults),
        "ucbfr_stop_reason": stop_reason,
        # total-budget fields (parity with brute_even/_length)
        "budget_total_requested": B,
        "budget_split": "ucb",
        "budget_per_estimate_n": init_per_estimate,
        "budget_num_estimates": num_estimates,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== UCB_FR_B done: stop={stop_reason} C={C} B={B} init/est={init_per_estimate} "
          f"picks={picks} traces={total_traces}/{total_budget} rate_freezes={len(frozen_rates)} "
          f"fault_freezes={len(decided_faults)} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR_B_NOINIT(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """ucb_fr_b with NO init / warm-up (mg_method = 'ucb_fr_b_noinit'; meeting note 'ucb without init').

    Identical to ucb_fr_b EXCEPT the uniform seeding of every (fault,rate,gap) is skipped: the UCB
    loop cold-starts from zero samples and allocates the whole budget purely through arm selection.
    Unplayed arms carry the maximum exploration bonus (reward defaults to the Jeffreys 0.5, count 0 ->
    bonus C*sqrt(ln(all_n)/1)), so UCB naturally pulls each arm before it starts exploiting.

    Thin wrapper that forces MG_UCB_FR_NOINIT=1 and delegates to UCB_FR_B, so the two share ONE
    implementation (any fix to the UCB core applies to both). Reads the same budget/C env as ucb_fr_b
    (MG_UCB_FR_B / MG_UCB_FR_C) so it is a clean 1:1 contrast isolating the effect of init.
    """
    import os as _os
    _prev = _os.environ.get("MG_UCB_FR_NOINIT")
    _os.environ["MG_UCB_FR_NOINIT"] = "1"
    try:
        out = fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR_B(
            debug_print, render_mode, instance_seed, ml_model_name, domain_name,
            observations, candidate_fault_modes, fault_rate_candidates, epsilon)
    finally:
        if _prev is None:
            _os.environ.pop("MG_UCB_FR_NOINIT", None)
        else:
            _os.environ["MG_UCB_FR_NOINIT"] = _prev
    out["budget_split"] = "ucb_noinit"
    out["ucbfr_noinit"] = True
    return out


def fault_identification_non_deterministic_PO_unknown_fault_rate_BAI_FR(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """TOTAL-BUDGET best-arm-IDENTIFICATION diagnoser (mg_method = 'bai_fr').

    Motivation (lit review 2026-10): our goal is PURE EXPLORATION -- we only want the final
    RANKING of faults, not to maximise reward while sampling. That is best-arm identification
    (simple regret), NOT the regret-minimising objective UCB (ucb_fr_b) is built for. The
    structural template is Combinatorial Pure Exploration (Chen & Lin, NeurIPS 2014): we pull
    base arms (fault,rate,gap) but must identify a DECISION object (a fault) defined over them
    through an offline argmax oracle. The scheduler here is SEQUENTIAL HALVING
    (Karnin/Koren/Somekh; Audibert-Bubeck-Munos successive-rejects family) run at the FAULT level.

    How it differs from brute_even (which spends B once, uniformly over every fault x rate x gap)
    and from ucb_fr_b (UCB index over (fault,rate) arms):
      * phased elimination: ceil(log2 F) phases; each phase spends an equal slice of B UNIFORMLY
        over the SURVIVING faults (and, within a fault, over its rate x gap estimates), then drops
        the worst half of surviving faults. Budget freed by eliminated faults is REALLOCATED to the
        survivors, so the hard top-of-ranking contenders get progressively more samples -> sharper
        separation exactly where it matters. This is the Sequential-Halving advantage over a flat
        even split, and the simple-regret-correct alternative to a UCB index.
      * NO init / warm-up (meeting note "ucb without init"): phase 1 is just the uniform allocation.
      * roles of the triple are explicit: FAULT = decision target (argmax); RATE = nuisance,
        profiled out by max-over-rate; GAP = conditionally-independent evidence, combined by
        geomean of Jeffreys p-hat (identical scoring to brute/ucb_fr_b, so ranks are comparable).

    A full ranking (needed for real_fault_rank) is recovered from the elimination order: a fault
    that survives more phases ranks above one eliminated earlier; ties broken by best-rate logL.

    Env study variable: none required. MG_BAI_B sets the total budget B (default 400000).
    Shares CRN seeding, sample(), jeff() with ucb_fr_b so the two are paired on identical sims.
    """
    import os as _os
    B = int(_os.environ.get("MG_BAI_B", "400000"))   # TOTAL simulation budget for this instance

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    F = len(faults)
    R = len(rates)
    num_estimates = F * R * len(gaps)
    total_budget = B

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def jeff(a):
        return (a["hits"] + 0.5) / (a["n"] + 1.0)

    def best_rate_logL(f):
        """profile over rate: max_r sum_g log jeff(f,r,g).  Returns (best_logL, best_rate)."""
        best_L = -1e18; best_r = rates[0]
        for r in rates:
            L = 0.0
            for g in gaps:
                L += math.log(jeff(acc[(f, r, g["idx"])]))
            if L > best_L:
                best_L = L; best_r = r
        return best_L, best_r

    # ---- Sequential Halving over FAULTS ----
    import math as _math
    phases = max(1, int(_math.ceil(_math.log2(max(F, 2)))))
    surviving = list(faults)
    survived_phases = {f: 0 for f in faults}   # how many phases a fault was still alive at start of
    spent = 0
    phase_log = []

    for phase in range(phases):
        S = len(surviving)
        if S <= 1:
            break
        phases_left = phases - phase
        remaining = total_budget - spent
        if remaining <= 0:
            break
        per_phase = remaining // phases_left
        # per surviving fault, split across its R*G estimates; uniform (true Sequential Halving)
        per_estimate = max(1, per_phase // max(S * R * len(gaps), 1))
        # don't blow the phase budget by more than one estimate-block when we can afford to shrink
        if per_estimate > 1 and per_estimate * S * R * len(gaps) > remaining:
            per_estimate = max(1, remaining // max(S * R * len(gaps), 1))
        for f in surviving:
            survived_phases[f] = phase + 1
            for r in rates:
                for g in gaps:
                    if spent >= total_budget:
                        break
                    k = per_estimate
                    if spent + k > total_budget:
                        k = total_budget - spent
                    if k <= 0:
                        break
                    sample(f, r, g["idx"], k); spent += k
        # score survivors and drop the worst half
        scores = {f: best_rate_logL(f)[0] for f in surviving}
        ranked = sorted(surviving, key=lambda f: scores[f], reverse=True)
        keep = max(1, int(_math.ceil(S / 2.0)))
        surviving = ranked[:keep]
        phase_log.append({"phase": phase, "S": S, "keep": keep, "per_estimate": per_estimate,
                          "spent": spent})

    # the single (or few) survivor(s) survived all phases
    for f in surviving:
        survived_phases[f] = phases

    # ---- final ranking: identical scoring to brute/ucb_fr_b, ordered by (survival depth, logL) ----
    log_prob_total_per_fault_and_rate = {
        f: {r: sum(math.log(jeff(acc[(f, r, g["idx"])])) for g in gaps) for r in rates}
        for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    # Ranking rule (study knob MG_BAI_RANK): 'survival' (default) = Sequential-Halving order
    # (survival depth first, then logL) -- eliminated faults sit below all survivors. 'logL' = rank
    # purely by accumulated best-rate logL, ignoring elimination (lets a discarded-but-evidenced
    # fault climb back). Same samples either way; isolates the ranking rule from the SH mechanism.
    _rank_mode = _os.environ.get("MG_BAI_RANK", "survival")
    if _rank_mode == "logL":
        _rank_key = lambda f: (best_logL_per_fault[f],)
    else:
        _rank_key = lambda f: (survived_phases[f], best_logL_per_fault[f])
    sorted_faults = [(f, best_logL_per_fault[f]) for f in sorted(faults, key=_rank_key, reverse=True)]
    total_traces = sum(a["n"] for a in acc.values())
    T = G

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += (f"Fault: {fault}, logL: {logL:.6f}, survived_phases: {survived_phases[fault]}, "
                         f"Best Estimated Rate: {best_rate_per_fault[fault]}\n")

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "bai_total_traces": total_traces,
        "bai_total_budget": total_budget,
        "bai_num_faults": F,
        "bai_phases": phases,
        "bai_survived_phases": survived_phases,
        "bai_phase_log": phase_log,
        # total-budget fields (parity with brute_even/_length/ucb_fr_b)
        "budget_total_requested": B,
        "budget_split": "bai",
        "budget_per_estimate_n": (phase_log[0]["per_estimate"] if phase_log else 0),
        "budget_num_estimates": num_estimates,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== BAI_FR done: B={B} phases={phases} traces={total_traces}/{total_budget} "
          f"winner={sorted_faults[0][0]} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_UGAPE_FR(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """TOTAL-BUDGET UGapE-style pure-exploration diagnoser (mg_method = 'ugape_fr').

    Motivation: bai_fr (Sequential Halving) failed because HARD ELIMINATION under-samples the
    non-leaders, which is fatal for a RANK metric (see multi_arm_bandit_variants/). UGapE
    (Gabillon-Ghavamzadeh-Lazaric, NeurIPS 2012) is the NON-ELIMINATING, gap-based pure-exploration
    algorithm for the fixed-budget setting: it keeps every arm eligible forever and steers budget to
    wherever the TOP of the ranking is still contested. That is exactly the property our metric wants.

    Mapping to our structure (same roles/estimation machinery as ucb_fr_b, so ranks are comparable):
      * FAULT = the arm we identify; RATE = nuisance, profiled out by max-over-rate; GAP = independent
        evidence, combined by geomean of Jeffreys p-hat. Score(f) = max_r sum_g log jeff(f,r,g).
      * Confidence interval on Score(f): per (f,r) we have a Wilson-based log-interval [Lp-H, Lp+H]
        with H the sqrt-sum of per-gap half-log-widths (correct independent-gap combination). Then
        U_f = max_r (Lp+H), L_f = max_r (Lp-H), both VALID bounds on the max-over-rate score.
      * UGapE selection each step: gap index B_f = max_{j!=f} U_j - L_f; candidate J = argmin_f B_f;
        challenger c = argmax_{j!=J} U_j; sample whichever of {J, c} has the WIDER interval (U-L),
        i.e. resolve the uncertainty that could still flip the top of the ranking.
      * Within the chosen fault: sample the rate with the largest UPPER bound (the rate that defines
        the fault's optimistic score) at its widest-Wilson-CI gap -- the single pull that most tightens
        that fault's bound.

    KEY DIFFERENCES from bai_fr and ucb_fr_b:
      * vs bai_fr: NO elimination, NO phases -- every fault keeps getting considered, so no fault is
        ever driven below its init allocation (the fix for bai_fr's rank>=6 tail).
      * vs ucb_fr_b: selection is pure-exploration gap-based (separate the contested top), NOT a
        regret-style optimism index; and there is NO freeze/decide (ucb_fr_b freezes rates / decides
        faults). UGapE never permanently stops considering an arm.

    A modest uniform init (same as ucb_fr_b) gives every (f,r,g) valid bounds and guarantees every
    fault stays rankable -- this is NOT bai_fr's mistake (that was elimination, not init; a controlled
    test showed bai_fr's damage was 100% the elimination mechanism). Ranking is by point logL, the
    same scorer as brute/ucb_fr_b/bai_fr. Budget via env MG_UGAPE_B. Fixed-budget stop (spent >= B).
    """
    import os as _os
    B = int(_os.environ.get("MG_UGAPE_B", "400000"))   # TOTAL simulation budget for this instance

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    F = len(faults)
    num_estimates = len(faults) * len(rates) * len(gaps)
    total_budget = B
    even_n = B / max(num_estimates, 1)
    init_per_estimate = max(1, min(30, round(0.5 * even_n)))   # same as ucb_fr_b (for comparability)
    batch = 100 if even_n >= 200 else 20                        # same batch rule as ucb_fr_b

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def jeff(a):
        return (a["hits"] + 0.5) / (a["n"] + 1.0)

    def wilson(a):
        n = a["n"]
        if n == 0:
            return 1e-12, 1.0
        z = 1.96; phat = a["hits"] / n; denom = 1.0 + z * z / n
        center = (phat + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        return max(center - half, 1e-12), min(center + half, 1.0)

    def gap_logwidth(a):
        lo, hi = wilson(a)
        return math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12))

    def pair_interval(f, r):
        """-> (point logL, lower, upper) for arm (f,r): point = sum_g log jeff; half-width H =
        sqrt(sum_g (half-log-Wilson-width)^2) (independent-gap combination)."""
        Lp = 0.0; sq = 0.0
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            Lp += math.log(jeff(a))
            lo, hi = wilson(a)
            h = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
            sq += h * h
        H = math.sqrt(sq)
        return Lp, Lp - H, Lp + H

    # per-(f,r) interval cache: only the arm we sample changes, so recomputing all of them every
    # batch would be O(F*R*G) for no reason (ucb_fr_b avoids it by freezing; UGapE never freezes).
    # Invalidate ONLY the sampled (f,r) after each pull -> per-iteration cost drops to O(F*R)+O(G).
    _pi_cache = {}
    def pi(f, r):
        v = _pi_cache.get((f, r))
        if v is None:
            v = pair_interval(f, r); _pi_cache[(f, r)] = v
        return v

    def fault_bounds(f):
        """-> (point score, L_f, U_f, rate_for_U). Score = max_r point; U_f = max_r upper;
        L_f = max_r lower (all valid bounds on the max-over-rate score). rate_for_U = the rate
        achieving U_f -- the optimistic rate to sample to tighten the fault's bound."""
        best_pt = -1e18; Lf = -1e18; Uf = -1e18; r_for_U = rates[0]
        for r in rates:
            pt, lo, hi = pi(f, r)
            if pt > best_pt: best_pt = pt
            if lo > Lf: Lf = lo
            if hi > Uf: Uf = hi; r_for_U = r
        return best_pt, Lf, Uf, r_for_U

    def pick_gap(f, r):
        return max((g["idx"] for g in gaps),
                   key=lambda gi: gap_logwidth(acc[(f, r, gi)]))

    # J = argmin_f [ max_{j!=f} U_j - L_f ]; defined once (reads the per-iteration bounds/Us dicts).
    def gap_index(f, bounds, Us):
        best_other = max((Us[j] for j in faults if j != f), default=-1e18)
        return best_other - bounds[f][1]

    # ---- init: seed every (fault, rate, gap) so all bounds are valid and every fault stays rankable.
    # Cap each sample at the remaining budget so init never exceeds B (keeps the equal-total-budget
    # comparison honest at tiny budgets; same discipline as bai_fr). For our budgets init is ~0.5*B.
    spent = 0
    for f in faults:
        for r in rates:
            for g in gaps:
                k0 = min(init_per_estimate, total_budget - spent)
                if k0 <= 0:
                    break
                sample(f, r, g["idx"], k0); spent += k0

    # ---- UGapE loop: non-eliminating; resolve the contested top of the ranking ----
    picks = 0
    stop_reason = "no_gaps" if not gaps else "budget"
    while gaps and spent < total_budget:
        bounds = {f: fault_bounds(f) for f in faults}      # (point, L, U, r_for_U)
        Us = {f: bounds[f][2] for f in faults}
        J = min(faults, key=lambda f: gap_index(f, bounds, Us))
        # challenger = non-J arm with the highest upper bound (most able to overtake J)
        challenger = max((j for j in faults if j != J), key=lambda j: Us[j]) if F > 1 else None
        # sample the MORE UNCERTAIN of {J, challenger} (widest interval U-L)
        target = (J if challenger is None or
                  (bounds[J][2] - bounds[J][1]) >= (bounds[challenger][2] - bounds[challenger][1])
                  else challenger)
        r_target = bounds[target][3]
        gidx = pick_gap(target, r_target)
        k = min(batch, total_budget - spent)
        if k <= 0:
            break
        sample(target, r_target, gidx, k); spent += k; picks += 1
        _pi_cache.pop((target, r_target), None)   # only this arm's counts changed; invalidate it

    # ---- final ranking: point best-rate logL, same scorer as brute/ucb_fr_b/bai_fr ----
    log_prob_total_per_fault_and_rate = {
        f: {r: sum(math.log(jeff(acc[(f, r, g["idx"])])) for g in gaps) for r in rates}
        for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    total_traces = sum(a["n"] for a in acc.values())
    T = G

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}\n"

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "ugape_total_traces": total_traces,
        "ugape_total_budget": total_budget,
        "ugape_num_faults": F,
        "ugape_init_per_estimate": init_per_estimate,
        "ugape_batch": batch,
        "ugape_picks": picks,
        "ugape_stop_reason": stop_reason,
        # total-budget fields (parity with brute_even/_length/ucb_fr_b/bai_fr)
        "budget_total_requested": B,
        "budget_split": "ugape",
        "budget_per_estimate_n": init_per_estimate,
        "budget_num_estimates": num_estimates,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== UGAPE_FR done: B={B} init/est={init_per_estimate} picks={picks} "
          f"traces={total_traces}/{total_budget} winner={sorted_faults[0][0]} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_UGAPE_RANK(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """TOTAL-BUDGET RANKING-AWARE pure-exploration diagnoser (mg_method = 'ugape_rank').

    Standalone sibling of ugape_fr. Same non-eliminating, interval-based machinery (Jeffreys point,
    Wilson-based per-(f,r) log-interval [Lp-H, Lp+H], fault bounds U_f=max_r(Lp+H), L_f=max_r(Lp-H)),
    same within-fault pick (optimistic rate, widest-Wilson-CI gap), same final scorer (max_r sum_g log
    jeff). The ONLY difference is the SELECTION RULE:

      ugape_fr : resolves the top-1 contest -- candidate J=argmin_f B_f vs its strongest challenger.
      ugape_rank: resolves the most-uncertain ADJACENT PAIR anywhere in the current ranking.

    Motivation: our metric is the RANK of the true fault, not top-1. ugape_fr concentrates budget on
    the #1-vs-#2 contest; ugape_rank instead orders faults by point score and, for each adjacent pair
    (k, k+1), measures order-uncertainty overlap = U_{k+1} - L_k (>0 => their order could still flip).
    It samples the pair with the largest POSITION-WEIGHTED overlap (overlap / rank) -- the contested
    top still dominates, but lower pairs get resolved once the top is settled, and the 1/rank weight
    keeps budget off the (irrelevant) ordering of clear losers. Within the chosen pair, it samples the
    MORE UNCERTAIN of the two (widest interval), identical to ugape_fr.

    Budget via env MG_UGAPE_RANK_B. Fixed-budget stop (spent >= B). Preserves the fixed-budget design,
    Jeffreys points, final scoring and brute-force comparability.
    """
    import os as _os
    B = int(_os.environ.get("MG_UGAPE_RANK_B", "400000"))   # TOTAL simulation budget for this instance

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    F = len(faults)
    num_estimates = len(faults) * len(rates) * len(gaps)
    total_budget = B
    even_n = B / max(num_estimates, 1)
    init_per_estimate = max(1, min(30, round(0.5 * even_n)))   # same as ugape_fr / ucb_fr_b
    batch = 100 if even_n >= 200 else 20                        # same batch rule

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def jeff(a):
        return (a["hits"] + 0.5) / (a["n"] + 1.0)

    def wilson(a):
        n = a["n"]
        if n == 0:
            return 1e-12, 1.0
        z = 1.96; phat = a["hits"] / n; denom = 1.0 + z * z / n
        center = (phat + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        return max(center - half, 1e-12), min(center + half, 1.0)

    def gap_logwidth(a):
        lo, hi = wilson(a)
        return math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12))

    def pair_interval(f, r):
        Lp = 0.0; sq = 0.0
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            Lp += math.log(jeff(a))
            lo, hi = wilson(a)
            h = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
            sq += h * h
        H = math.sqrt(sq)
        return Lp, Lp - H, Lp + H

    _pi_cache = {}
    def pi(f, r):
        v = _pi_cache.get((f, r))
        if v is None:
            v = pair_interval(f, r); _pi_cache[(f, r)] = v
        return v

    def fault_bounds(f):
        """-> (point score, L_f, U_f, rate_for_U). Score=max_r point; U_f=max_r upper; L_f=max_r lower."""
        best_pt = -1e18; Lf = -1e18; Uf = -1e18; r_for_U = rates[0]
        for r in rates:
            pt, lo, hi = pi(f, r)
            if pt > best_pt: best_pt = pt
            if lo > Lf: Lf = lo
            if hi > Uf: Uf = hi; r_for_U = r
        return best_pt, Lf, Uf, r_for_U

    def pick_gap(f, r):
        return max((g["idx"] for g in gaps),
                   key=lambda gi: gap_logwidth(acc[(f, r, gi)]))

    # ---- init: seed every (fault, rate, gap); cap at remaining budget so init never exceeds B ----
    spent = 0
    for f in faults:
        for r in rates:
            for g in gaps:
                k0 = min(init_per_estimate, total_budget - spent)
                if k0 <= 0:
                    break
                sample(f, r, g["idx"], k0); spent += k0

    # ---- RANKING-AWARE loop: resolve the most-uncertain adjacent pair across the whole ranking ----
    picks = 0
    stop_reason = "no_gaps" if not gaps else "budget"
    while gaps and spent < total_budget:
        bounds = {f: fault_bounds(f) for f in faults}      # (point, L, U, r_for_U)
        order = sorted(faults, key=lambda f: bounds[f][0], reverse=True)   # by point score, best first
        if len(order) < 2:
            target = order[0]
        else:
            best_i = 0; best_pri = -1e18
            for i in range(len(order) - 1):
                hi = order[i]; lo = order[i + 1]
                overlap = bounds[lo][2] - bounds[hi][1]        # U_lo - L_hi (>0 => order uncertain)
                pri = overlap / (i + 1)                        # down-weight deeper pairs (1/rank)
                if pri > best_pri:
                    best_pri = pri; best_i = i
            a = order[best_i]; b = order[best_i + 1]
            # sample the MORE UNCERTAIN of the contested pair (widest interval U-L)
            target = a if (bounds[a][2] - bounds[a][1]) >= (bounds[b][2] - bounds[b][1]) else b
        r_target = bounds[target][3]
        gidx = pick_gap(target, r_target)
        k = min(batch, total_budget - spent)
        if k <= 0:
            break
        sample(target, r_target, gidx, k); spent += k; picks += 1
        _pi_cache.pop((target, r_target), None)   # only this arm's counts changed; invalidate it

    # ---- final ranking: point best-rate logL (same scorer as brute/ucb_fr_b/ugape_fr) ----
    log_prob_total_per_fault_and_rate = {
        f: {r: sum(math.log(jeff(acc[(f, r, g["idx"])])) for g in gaps) for r in rates}
        for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    total_traces = sum(a["n"] for a in acc.values())
    T = G

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}\n"

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "ugaperank_total_traces": total_traces,
        "ugaperank_total_budget": total_budget,
        "ugaperank_num_faults": F,
        "ugaperank_init_per_estimate": init_per_estimate,
        "ugaperank_batch": batch,
        "ugaperank_picks": picks,
        "ugaperank_stop_reason": stop_reason,
        # total-budget fields (parity with the other variants)
        "budget_total_requested": B,
        "budget_split": "ugape_rank",
        "budget_per_estimate_n": init_per_estimate,
        "budget_num_estimates": num_estimates,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== UGAPE_RANK done: B={B} init/est={init_per_estimate} picks={picks} "
          f"traces={total_traces}/{total_budget} winner={sorted_faults[0][0]} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_COCI_FR_B(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """TOTAL-BUDGET COCI-style decision-critical diagnoser (mg_method = 'coci_fr_b').

    Adapted from Combinatorial Pure Exploration with continuous/separable rewards (Huang et al. 2018,
    'COCI') / the CLUCB confidence-consistency idea: spend each simulation on the elementary arm
    whose uncertainty is keeping the OPTIMAL DECISION (which fault wins) ambiguous -- not merely the
    globally-widest CI, and not just a promising fault.

    Standalone sibling; reuses our simulator/CRN/Jeffreys/scorer. GENUINELY different from ugape_fr/
    ugape_rank in two ways:
      1. CONSERVATIVE SIMULTANEOUS BOUNDS (not ugape's quadrature Lp +/- H):
             L-(f,r) = sum_g log l(f,r,g) ,  L+(f,r) = sum_g log u(f,r,g)   (Wilson l,u per gap)
             S-(f)   = max_r L-(f,r)       ,  S+(f)   = max_r L+(f,r)
         These are a valid simultaneous confidence region for 'could this fault's true score be X'.
      2. DECISION-CRITICAL TRIPLE selection across BOTH sides of the contested decision: for the
         highest still-ambiguous rank boundary (leader f* vs most-threatening challenger f_c, where
         S+(f_c) > S-(f*)), pool the triples
             { (f*, rate achieving S-(f*), g) for all g }   # confirm the leader: tighten its LOWER bound
           U { (f_c, rate achieving S+(f_c), g) for all g }  # challenge: tighten the rival's UPPER bound
         and sample the WIDEST-log-CI triple in that pool. ugape never samples the leader's pessimistic
         rate; COCI does -- it actively tries to CONFIRM the leader, not just chase optimism.

    Ranking-aware & non-eliminating: walks top-down to the highest unresolved boundary, so lower
    comparisons get resolved once the top is settled; no fault is ever eliminated. Fixed-budget:
    stops at B (if the whole order becomes confident early, it keeps refining the top contest).
    Budget env MG_COCI_B. Final scorer unchanged (max_r sum_g log jeff). NOTE: Wilson l floored at
    1e-12 is a pragmatic bound, not a formally time-uniform one -- fine for fixed-budget allocation.
    """
    import os as _os
    B = int(_os.environ.get("MG_COCI_B", "400000"))   # TOTAL simulation budget for this instance

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    F = len(faults)
    num_estimates = len(faults) * len(rates) * len(gaps)
    total_budget = B
    even_n = B / max(num_estimates, 1)
    init_per_estimate = max(1, min(30, round(0.5 * even_n)))   # same as ugape/ucb_fr_b
    batch = 100 if even_n >= 200 else 20

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def jeff(a):
        return (a["hits"] + 0.5) / (a["n"] + 1.0)

    def wilson(a):
        n = a["n"]
        if n == 0:
            return 1e-12, 1.0
        z = 1.96; phat = a["hits"] / n; denom = 1.0 + z * z / n
        center = (phat + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        return max(center - half, 1e-12), min(center + half, 1.0)

    def gap_logwidth(a):
        lo, hi = wilson(a)
        return math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12))

    # conservative simultaneous per-(f,r) bounds: point = sum log jeff; L- = sum log l; L+ = sum log u
    _pb = {}
    def pair_bounds(f, r):
        v = _pb.get((f, r))
        if v is not None:
            return v
        Lp = 0.0; Lm = 0.0; Lu = 0.0
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            Lp += math.log(jeff(a))
            lo, hi = wilson(a)
            Lm += math.log(max(lo, 1e-12))
            Lu += math.log(max(hi, 1e-12))
        v = (Lp, Lm, Lu); _pb[(f, r)] = v
        return v

    def fault_info(f):
        """-> (Shat, Sminus, Splus, rate_minus, rate_plus). Shat=max_r point; Sminus=max_r L-;
        Splus=max_r L+. rate_minus = rate achieving Sminus (leader's 'safely-best'); rate_plus =
        rate achieving Splus (rival's 'optimistically-best')."""
        Shat = -1e18; Sm = -1e18; Su = -1e18; r_m = rates[0]; r_p = rates[0]
        for r in rates:
            Lp, Lm, Lu = pair_bounds(f, r)
            if Lp > Shat: Shat = Lp
            if Lm > Sm: Sm = Lm; r_m = r
            if Lu > Su: Su = Lu; r_p = r
        return Shat, Sm, Su, r_m, r_p

    def pick_gap(f, r):
        return max((g["idx"] for g in gaps),
                   key=lambda gi: gap_logwidth(acc[(f, r, gi)]))

    # ---- init: seed every (fault, rate, gap); cap at remaining budget so init never exceeds B ----
    spent = 0
    for f in faults:
        for r in rates:
            for g in gaps:
                k0 = min(init_per_estimate, total_budget - spent)
                if k0 <= 0:
                    break
                sample(f, r, g["idx"], k0); spent += k0

    # ---- COCI loop: resolve the highest ambiguous decision boundary via its decision-critical triple
    picks = 0
    stop_reason = "no_gaps" if not gaps else "budget"
    while gaps and spent < total_budget:
        info = {f: fault_info(f) for f in faults}           # (Shat, Sminus, Splus, r_minus, r_plus)
        order = sorted(faults, key=lambda f: info[f][0], reverse=True)   # by point score Shat
        # highest-ranked boundary where someone below could still overtake (S+ of a lower > S- of fk)
        leader = order[0]; chall = order[1] if F > 1 else order[0]
        for k in range(len(order) - 1):
            fk = order[k]; below = order[k + 1:]
            cand = max(below, key=lambda f: info[f][2])      # most threatening from below (max S+)
            if info[cand][2] > info[fk][1]:                  # S+(cand) > S-(fk) => order still uncertain
                leader = fk; chall = cand; break
        r_lead = info[leader][3]     # leader's pessimistic-best rate (confirm the leader)
        r_chall = info[chall][4]     # challenger's optimistic-best rate (challenge the rival)
        # decision-critical pool = leader's lower-bound gaps + challenger's upper-bound gaps;
        # sample the single widest-CI triple among them
        pool = [(leader, r_lead, g["idx"]) for g in gaps] + [(chall, r_chall, g["idx"]) for g in gaps]
        tf, tr, tg = max(pool, key=lambda t: gap_logwidth(acc[t]))
        k = min(batch, total_budget - spent)
        if k <= 0:
            break
        sample(tf, tr, tg, k); spent += k; picks += 1
        _pb.pop((tf, tr), None)      # only this (f,r)'s counts changed; invalidate its cached bounds

    # ---- final ranking: point best-rate logL (same scorer as the other variants) ----
    log_prob_total_per_fault_and_rate = {
        f: {r: sum(math.log(jeff(acc[(f, r, g["idx"])])) for g in gaps) for r in rates}
        for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    total_traces = sum(a["n"] for a in acc.values())
    T = G

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}\n"

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "coci_total_traces": total_traces,
        "coci_total_budget": total_budget,
        "coci_num_faults": F,
        "coci_init_per_estimate": init_per_estimate,
        "coci_batch": batch,
        "coci_picks": picks,
        "coci_stop_reason": stop_reason,
        # total-budget fields (parity with the other variants)
        "budget_total_requested": B,
        "budget_split": "coci",
        "budget_per_estimate_n": init_per_estimate,
        "budget_num_estimates": num_estimates,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== COCI_FR_B done: B={B} init/est={init_per_estimate} picks={picks} "
          f"traces={total_traces}/{total_budget} winner={sorted_faults[0][0]} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_UGAPE_NO_INIT(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """TOTAL-BUDGET UGapE with NO init/warm-up (mg_method = 'ugape_no_init').

    Standalone sibling of ugape_fr (does NOT modify ugape_fr). IDENTICAL in every respect
    (non-eliminating interval machinery, gap-index J/challenger selection, within-fault optimistic-
    rate + widest-CI-gap pick, final max_r sum_g log jeff scorer, cache) EXCEPT it skips the uniform
    warm-up: init_per_estimate = 0, so the UGapE loop cold-starts from zero samples and allocates the
    whole budget purely through the gap-index selection. At the start every (f,r,g) has n=0 -> every
    fault has an identical, maximally-wide interval, so the loop explores via the challenger=argmax U_j
    mechanism (unsampled faults carry the widest upper bound) before it can exploit.

    Tests the 'ugape without init' meeting note. Budget via env MG_UGAPE_NO_INIT_B. Fixed-budget stop.
    """
    import os as _os
    B = int(_os.environ.get("MG_UGAPE_NO_INIT_B", "400000"))   # TOTAL simulation budget for this instance

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    F = len(faults)
    num_estimates = len(faults) * len(rates) * len(gaps)
    total_budget = B
    even_n = B / max(num_estimates, 1)
    init_per_estimate = 0                               # NO INIT -- the whole point of this variant
    batch = 100 if even_n >= 200 else 20                # same batch rule as ugape_fr

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def jeff(a):
        return (a["hits"] + 0.5) / (a["n"] + 1.0)

    def wilson(a):
        n = a["n"]
        if n == 0:
            return 1e-12, 1.0
        z = 1.96; phat = a["hits"] / n; denom = 1.0 + z * z / n
        center = (phat + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        return max(center - half, 1e-12), min(center + half, 1.0)

    def gap_logwidth(a):
        lo, hi = wilson(a)
        return math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12))

    def pair_interval(f, r):
        Lp = 0.0; sq = 0.0
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            Lp += math.log(jeff(a))
            lo, hi = wilson(a)
            h = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
            sq += h * h
        H = math.sqrt(sq)
        return Lp, Lp - H, Lp + H

    _pi_cache = {}
    def pi(f, r):
        v = _pi_cache.get((f, r))
        if v is None:
            v = pair_interval(f, r); _pi_cache[(f, r)] = v
        return v

    def fault_bounds(f):
        best_pt = -1e18; Lf = -1e18; Uf = -1e18; r_for_U = rates[0]
        for r in rates:
            pt, lo, hi = pi(f, r)
            if pt > best_pt: best_pt = pt
            if lo > Lf: Lf = lo
            if hi > Uf: Uf = hi; r_for_U = r
        return best_pt, Lf, Uf, r_for_U

    def pick_gap(f, r):
        return max((g["idx"] for g in gaps),
                   key=lambda gi: gap_logwidth(acc[(f, r, gi)]))

    def gap_index(f, bounds, Us):
        best_other = max((Us[j] for j in faults if j != f), default=-1e18)
        return best_other - bounds[f][1]

    # ---- NO INIT: skip the warm-up entirely (init_per_estimate == 0) ----
    spent = 0

    # ---- UGapE loop (cold-start): non-eliminating; resolve the contested top of the ranking ----
    picks = 0
    stop_reason = "no_gaps" if not gaps else "budget"
    while gaps and spent < total_budget:
        bounds = {f: fault_bounds(f) for f in faults}      # (point, L, U, r_for_U)
        Us = {f: bounds[f][2] for f in faults}
        J = min(faults, key=lambda f: gap_index(f, bounds, Us))
        challenger = max((j for j in faults if j != J), key=lambda j: Us[j]) if F > 1 else None
        target = (J if challenger is None or
                  (bounds[J][2] - bounds[J][1]) >= (bounds[challenger][2] - bounds[challenger][1])
                  else challenger)
        r_target = bounds[target][3]
        gidx = pick_gap(target, r_target)
        k = min(batch, total_budget - spent)
        if k <= 0:
            break
        sample(target, r_target, gidx, k); spent += k; picks += 1
        _pi_cache.pop((target, r_target), None)

    # ---- final ranking: point best-rate logL (same scorer as ugape_fr) ----
    log_prob_total_per_fault_and_rate = {
        f: {r: sum(math.log(jeff(acc[(f, r, g["idx"])])) for g in gaps) for r in rates}
        for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    total_traces = sum(a["n"] for a in acc.values())
    T = G

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}\n"

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "ugapeni_total_traces": total_traces,
        "ugapeni_total_budget": total_budget,
        "ugapeni_num_faults": F,
        "ugapeni_init_per_estimate": init_per_estimate,
        "ugapeni_batch": batch,
        "ugapeni_picks": picks,
        "ugapeni_stop_reason": stop_reason,
        "budget_total_requested": B,
        "budget_split": "ugape_noinit",
        "budget_per_estimate_n": init_per_estimate,
        "budget_num_estimates": num_estimates,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== UGAPE_NO_INIT done: B={B} init/est=0 picks={picks} "
          f"traces={total_traces}/{total_budget} winner={sorted_faults[0][0]} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_UCBV(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """UNKNOWN-fault-rate diagnosis by UCB over COARSE arms + wwmg-style within-arm spend (ucbv).

    The combine-wwmg-and-UCB idea: the ARM is a (fault, rate) -- NOT (fault, rate, gap). UCB chooses
    WHICH (fault, rate) to invest the next batch in; wwmg's own rule chooses WHICH GAP of that pair to
    spend it on. So the bandit focuses budget on the promising fault-rates (instead of wwmg spreading
    uniformly across every contended pair each round), while gap allocation stays wwmg-principled.

        UCB(arm) = geomean_g p_jeffreys(f,r,g)  +  C * sqrt( ln(all) / n_arm )
      * exploit  geomean over gaps of (hits+0.5)/(n+1)  -- a [0,1] reward (geometric mean of per-gap
                 Jeffreys hit-rates).
      * explore  C * sqrt(ln(all)/n_arm)  -- all = total sims, n_arm = sims over ALL of this arm's gaps.
    INIT seeds EVERY (fault, rate, gap) with init_batch (like wwmg) so every pair scores L over the SAME
    gaps -> fault scores stay comparable. Then each round pulls the max-UCB LIVE arm and adds a batch to
    ONE of its gaps chosen by MG_UCBV_GAPMODE:
      * "ci"     (default) -- the WIDEST-Wilson-CI gap in log-space, i.e. the pair's currently most
                              UNCERTAIN estimate. This is exactly wwmg's within-pair rule (put sims where
                              the estimate most limits the ranking).
      * "length" -- the longest hidden-span gap (fixed; ignores current uncertainty).
      * "even"   -- least-sampled gap (round-robin).
    FREEZE (default on) drops a rate that can't be its fault's best, and a fault confidently outside the
    top-K. Ranking (end): each fault's best-rate Jeffreys log-likelihood over ALL gaps, sorted -- IDENTICAL
    scoring to brute-force/wwmg, only the ALLOCATION differs. Total budget = N * faults * rates * gaps
    (equal to brute-force fixed-N), so comparisons are at equal budget.
    Knobs (env): MG_UCBV_C / MG_UCBV_N / MG_UCBV_INIT / MG_UCBV_INITFRAC / MG_UCBV_BATCH / MG_UCBV_FREEZE
                 / MG_UCBV_TOPK / MG_UCBV_GAPMODE / MG_UCBV_RECHECK."""
    import os as _os
    C = float(_os.environ.get("MG_UCBV_C", "1.4142"))
    budget_N = int(_os.environ.get("MG_UCBV_N", "100"))
    init_batch = int(_os.environ.get("MG_UCBV_INIT", "30"))
    # budget-scaled uniform FLOOR (graceful degradation to brute): every (f,r,gap) is seeded with
    # max(init_batch, init_frac*N) sims. At low N the floor is small (keeps the smart-allocation edge);
    # at high N the floor approaches brute's per-estimate N, so coverage -> uniform and ucbv can't lose
    # to brute at high budget. init_frac=0 recovers the old constant-init_batch behaviour.
    init_frac = float(_os.environ.get("MG_UCBV_INITFRAC", "0"))
    batch = int(_os.environ.get("MG_UCBV_BATCH", "20"))
    do_freeze = _os.environ.get("MG_UCBV_FREEZE", "1") == "1"
    topk = int(_os.environ.get("MG_UCBV_TOPK", "5"))
    recheck = int(_os.environ.get("MG_UCBV_RECHECK", "20"))
    gapmode = _os.environ.get("MG_UCBV_GAPMODE", "ci")

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i
    G = max(len(gaps), 1)
    gaps_by_width = sorted(gaps, key=lambda g: g["length"], reverse=True)
    n_arms = len(faults) * len(rates)
    # total budget matches brute-force fixed-N (which spends N per fault*rate*gap)
    total_budget = budget_N * len(faults) * len(rates) * len(gaps)

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def jeff(a):
        return (a["hits"] + 0.5) / (a["n"] + 1.0)

    def wilson(a):
        n = a["n"]
        if n == 0:
            return 1e-12, 1.0
        z = 1.96; phat = a["hits"] / n; denom = 1.0 + z * z / n
        center = (phat + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        return max(center - half, 1e-12), min(center + half, 1.0)

    def arm_reward(f, r):
        s = 0.0
        for g in gaps:
            s += math.log(jeff(acc[(f, r, g["idx"])]))
        return math.exp(s / G)

    def arm_total_n(f, r):
        return sum(acc[(f, r, g["idx"])]["n"] for g in gaps)

    def gap_logwidth(a):
        lo, hi = wilson(a)
        return math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12))

    def pick_gap(f, r):
        if gapmode == "ci":   # wwmg rule: widest Wilson CI (most uncertain) gap, log-space
            return max((g["idx"] for g in gaps),
                       key=lambda gi: gap_logwidth(acc[(f, r, gi)]))
        if gapmode == "length":   # longest hidden span (fixed)
            return gaps_by_width[0]["idx"]
        g = min(gaps, key=lambda g: acc[(f, r, g["idx"])]["n"])  # "even" round-robin
        return g["idx"]

    def pair_interval(f, r):
        # L point over ALL gaps (unsampled neutral at 0.5); CI width only from SAMPLED gaps, so
        # freeze stays meaningful even when "widest" mode leaves most gaps untouched.
        Lp = 0.0; sq = 0.0
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            Lp += math.log(jeff(a))
            if a["n"] > 0:
                lo, hi = wilson(a)
                h = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
                sq += h * h
        H = math.sqrt(sq)
        return Lp, Lp - H, Lp + H

    frozen_rates = set()
    frozen_faults = set()

    def refreeze():
        fault_best = {}
        for f in faults:
            live_r = [r for r in rates if (f, r) not in frozen_rates] or rates
            ivs = {r: pair_interval(f, r) for r in live_r}
            if len(live_r) > 1:
                best_low = max(ivs[r][1] for r in live_r)
                for r in live_r:
                    if ivs[r][2] < best_low:
                        frozen_rates.add((f, r))
            live_r2 = [r for r in rates if (f, r) not in frozen_rates] or rates
            br = max(live_r2, key=lambda r: pair_interval(f, r)[0])
            fault_best[f] = (br,) + pair_interval(f, br)
        lows = sorted((fault_best[f][2] for f in faults), reverse=True)
        thr = lows[min(topk, len(lows)) - 1] if lows else -1e18
        for f in faults:
            if fault_best[f][3] < thr:
                frozen_faults.add(f)
        return fault_best

    # ---- init: seed EVERY (fault, rate, gap) uniformly (like wwmg) so fault scores are comparable.
    #      Floor = max(init_batch, init_frac*N), capped at N -> graceful degradation to brute at high N. ----
    init_n = min(max(init_batch, int(round(init_frac * budget_N))), budget_N)
    for f in faults:
        for r in rates:
            for g in gaps:
                sample(f, r, g["idx"], init_n)
    spent = sum(a["n"] for a in acc.values())
    if do_freeze:
        refreeze()

    # ---- UCB loop over (fault, rate) arms ----
    picks = 0; stop_reason = "budget"
    while spent < total_budget:
        all_n = spent
        best_key = None; best_u = -1e18
        for f in faults:
            if do_freeze and f in frozen_faults:
                continue
            for r in rates:
                if do_freeze and (f, r) in frozen_rates:
                    continue
                an = arm_total_n(f, r)
                u = arm_reward(f, r) + C * math.sqrt(math.log(max(all_n, 2.0)) / max(an, 1))
                if u > best_u:
                    best_u = u; best_key = (f, r)
        if best_key is None:
            stop_reason = "all_frozen"; break
        k = min(batch, total_budget - spent)
        if k <= 0:
            break
        gidx = pick_gap(best_key[0], best_key[1])
        sample(best_key[0], best_key[1], gidx, k); spent += k; picks += 1
        if do_freeze and picks % recheck == 0:
            refreeze()

    # ---- rank by best-rate Jeffreys logL over all gaps (same scoring as brute-force/wwmg) ----
    def L_point(f, r):
        return sum(math.log(jeff(acc[(f, r, g["idx"])])) for g in gaps)
    log_prob_total_per_fault_and_rate = {f: {r: L_point(f, r) for r in rates} for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    total_traces = sum(a["n"] for a in acc.values())
    T = G

    extra_output = ""
    for fault, logL in sorted_faults:
        extra_output += f"Fault: {fault}, logL: {logL:.6f}, Best Estimated Rate: {best_rate_per_fault[fault]}\n"

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": extra_output,
        "total_simulations": total_traces,
        "ucbv_total_traces": total_traces,
        "ucbv_total_budget": total_budget,
        "ucbv_budget_N": budget_N,
        "ucbv_n_arms": n_arms,
        "ucbv_C": C,
        "ucbv_init_batch": init_batch,
        "ucbv_init_frac": init_frac,
        "ucbv_init_n": init_n,
        "ucbv_batch": batch,
        "ucbv_freeze": int(do_freeze),
        "ucbv_topk": topk,
        "ucbv_gapmode": gapmode,
        "ucbv_picks": picks,
        "ucbv_frozen_rates": len(frozen_rates),
        "ucbv_frozen_faults": len(frozen_faults),
        "ucbv_stop_reason": stop_reason,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== UCBV done: stop={stop_reason} mode={gapmode} C={C} N={budget_N} picks={picks} "
          f"traces={total_traces}/{total_budget} arms={n_arms} frozen_rates={len(frozen_rates)} "
          f"frozen_faults={len(frozen_faults)} =====")
    return output


def _v1_run(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations,
            candidate_fault_modes, fault_rate_candidates, epsilon,
            use_freeze, init_batch=40, round_batch=40, max_rounds=80):
    """v1 unknown-fault-rate diagnoser (MARGINAL confidence intervals; each pair judged on its OWN
    interval). Two modes share this body:
      * use_freeze=False -> fault_identification_..._V1        (no rate freezing)
      * use_freeze=True  -> fault_identification_..._V1_FREEZE (freeze rates that can't be a fault's best)

    Per (candidate_fault_mode, candidate_fault_rate, gap): estimate p_hat by Monte-Carlo, with the
    normal-approx margin (1.96*sqrt(p(1-p)/n)). Pair score L = sum_gaps log p_hat, with a LOOSE CI
    [sum log p_lo, sum log p_hi]. Fault score = L at its best rate. Rank faults by the point score;
    keep simulating only the faults whose adjacent score-intervals still OVERLAP (order not yet
    confident), stop when all adjacent orders are separated (lo[A] > hi[B]) or the budget runs out.
    FREEZE additionally drops, inside each fault, any rate whose interval high-end is below another
    live rate's low-end (it can never be that fault's best rate)."""
    # budget tunable at launch (no code edit): MG_V1_INIT / MG_V1_ROUND / MG_V1_ROUNDS
    import os as _os
    init_batch = int(_os.environ.get("MG_V1_INIT", init_batch))
    round_batch = int(_os.environ.get("MG_V1_ROUND", round_batch))
    max_rounds = int(_os.environ.get("MG_V1_ROUNDS", max_rounds))
    # per-(pair,gap) sample cap: once a gap is this well estimated, stop pouring budget into it
    # (mirrors full-ufr's per-estimate max_tries). Tunable via MG_V1_CAP.
    max_tries_cap = int(_os.environ.get("MG_V1_CAP", 1200))
    # PER-ESTIMATE epsilon adaptive stop (same rule as full-ufr's adaptive Monte-Carlo): an
    # individual (pair, gap) estimate is "settled" -- and gets no more traces -- once its margin
    # 1.96*sqrt(p(1-p)/n) < eps_stop, provided it has at least min_tries samples. This is what full
    # does for EVERY estimate; v1 applies it only to the gaps it chooses to refine (contended pairs),
    # so easy gaps stop cheaply. eps_stop defaults to the run's epsilon; min_tries mirrors full's 100.
    eps_stop = float(_os.environ.get("MG_V1_EPS", epsilon))
    min_tries = int(_os.environ.get("MG_V1_MIN", 100))
    # L-CI aggregation: "loose" sums the per-gap log half-widths (conservative, over-wide -- so
    # freezing/deciding rarely fire, and budget never concentrates on the best rate); "tight" uses
    # proper error propagation sqrt(sum half_g^2) (gaps independent), which is much narrower, lets
    # freezing actually prune losing rates, and concentrates budget on the discriminative best rate.
    ci_mode = _os.environ.get("MG_V1_CI", "loose")

    _Z = 1.96
    _Z2 = _Z * _Z

    def wilson(hits, n):
        """Wilson score interval (center, lo, hi) for a binomial proportion. Unlike the raw Wald
        margin 1.96*sqrt(p(1-p)/n), it stays NON-DEGENERATE at the boundaries: a 0-hit gap in n
        tries gets hi ~ z^2/n (≈0.04 at n=100), not a false zero-width point pinned at 0. `center`
        is a shrinkage point estimate, always strictly inside (0, 1)."""
        if n <= 0:
            return 1e-12, 1e-12, 1.0
        p = hits / n
        denom = 1.0 + _Z2 / n
        center = (p + _Z2 / (2 * n)) / denom
        half = (_Z / denom) * math.sqrt(p * (1.0 - p) / n + _Z2 / (4 * n * n))
        return center, max(center - half, 0.0), min(center + half, 1.0)

    def gap_settled(a):
        """True if this (pair,gap) estimate needs no more traces: at the hard cap, or already
        pinned to within eps_stop (past min_tries) -- the per-estimate epsilon adaptive stop."""
        n = a["n"]
        if n >= max_tries_cap:
            return True
        if n >= min_tries:
            _, lo, hi = wilson(a["hits"], n)
            if (hi - lo) / 2.0 < eps_stop:
                return True
        return False

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    # gaps: (start observed state, end observed state, hidden length, seed base for this gap)
    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}
    frozen = set()   # (f, r) rates proven not to be their fault's best (only used if use_freeze)

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def interval_of_pair(f, r):
        """(L_point, L_lo, L_hi) for a pair. L_point = sum_g log(center). The CI is either LOOSE
        (sum of per-gap log half-widths -- conservative) or TIGHT (sqrt of sum of squared half-widths
        -- proper independent-gap error propagation, much narrower). Wilson endpoints keep a 0-hit /
        all-hit gap from being falsely pinned with zero width."""
        Lp = 0.0
        loose = 0.0        # sum of half-widths
        sq = 0.0           # sum of squared half-widths
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            c, lo, hi = wilson(a["hits"], a["n"])
            Lp += math.log(max(c, 1e-12))
            h = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
            loose += h; sq += h * h
        H = math.sqrt(sq) if ci_mode == "tight" else loose
        return Lp, Lp - H, Lp + H

    def partial_interval(f, r, upto_gidx):
        """(L_point, L_lo, L_hi) over ONLY gaps 0..upto_gidx that have been sampled -- used for
        gap-incremental freezing (compare rates on the gaps seen so far)."""
        Lp = Llo = Lhi = 0.0
        for gi in range(upto_gidx + 1):
            a = acc[(f, r, gi)]; n = a["n"]
            if n == 0:
                continue
            ph = a["hits"] / n
            margin = 1.96 * math.sqrt(ph * (1.0 - ph) / n)
            plo = max(ph - margin, 1e-12); phi = min(max(ph + margin, 1e-12), 1.0)
            Lp += math.log(max(ph, 1e-12)); Llo += math.log(plo); Lhi += math.log(max(phi, 1e-12))
        return Lp, Llo, Lhi

    def fault_score(f):
        # A fault's score is max_r L(f, r) -- a MAXIMUM over its rates. The correct CI on that max is
        # (max point, max low-end, max high-end) over the live rates, NOT the single point-best rate's
        # interval: an under-sampled live rate has a wide interval whose high-end can exceed the
        # point-best rate's high-end, and using only best_r would UNDER-state the fault's upper
        # uncertainty -> declaring it "decided" prematurely while a wider live rate could still lift it
        # into overlap. Aggregating over all live rates keeps such a fault undecided until that rate is
        # narrowed by more sampling.
        live = [r for r in rates if (f, r) not in frozen] or rates
        ivs = {r: interval_of_pair(f, r) for r in live}
        best_r = max(live, key=lambda r: ivs[r][0])
        Lp = ivs[best_r][0]                         # point = best point score
        Llo = max(ivs[r][1] for r in live)          # low   = max of the low-ends
        Lhi = max(ivs[r][2] for r in live)          # high  = max of the high-ends
        return Lp, Llo, Lhi, best_r

    # ----- 0. initial small batch for every (pair, gap) -----
    for f in faults:
        for r in rates:
            for g in gaps:
                sample(f, r, g["idx"], init_batch)

    # ----- 1. adaptive rounds -----
    num_rounds = 0
    stop_reason = "decided"
    while True:
        # (a) FREEZE losing rates inside each fault (only in the freeze variant)
        if use_freeze:
            for f in faults:
                live = [r for r in rates if (f, r) not in frozen]
                if len(live) <= 1:
                    continue
                ivs = {r: interval_of_pair(f, r) for r in live}
                best_low = max(ivs[r][1] for r in live)
                for r in live:
                    if ivs[r][2] < best_low:          # high-end below best low-end -> can't win
                        frozen.add((f, r))

        # (b) score + interval per fault, then order by point score
        sc = {f: fault_score(f) for f in faults}
        order = sorted(faults, key=lambda f: sc[f][0], reverse=True)

        # (c) which ADJACENT pairs are not yet confidently ordered? (intervals overlap)
        undecided = set()
        for k in range(len(order) - 1):
            A, B = order[k], order[k + 1]
            if not (sc[A][1] > sc[B][2]):             # NOT (lo[A] > hi[B]) -> overlap
                undecided.add(A); undecided.add(B)

        if not undecided:
            stop_reason = "decided"; break
        if num_rounds >= max_rounds:
            stop_reason = "budget"; break

        # (d) spend more only on undecided faults, only on their LIVE (non-frozen) rates
        did_sample = False
        for f in undecided:
            for r in rates:
                if (f, r) in frozen:
                    continue
                widest_gidx, widest_w = None, -1.0
                for g in gaps:
                    a = acc[(f, r, g["idx"])]
                    if gap_settled(a):        # per-estimate epsilon stop: this gap needs no more
                        continue
                    _, lo, hi = wilson(a["hits"], a["n"])
                    res = 1.0 / (a["n"] + 1)
                    w = math.log(max(hi, res)) - math.log(max(lo, res))
                    if w > widest_w:
                        widest_w, widest_gidx = w, g["idx"]
                if widest_gidx is not None:
                    sample(f, r, widest_gidx, round_batch); did_sample = True
        if not did_sample:
            # every contended gap is settled (margin < eps_stop or at cap) yet the fault order still
            # overlaps -> a genuine near-tie no amount of extra sampling would break. Not budget.
            stop_reason = "settled"; break
        num_rounds += 1

    # ----- 2. build the standard output (same schema as the other ufr diagnosers) -----
    log_prob_total_per_fault_and_rate = {f: {r: interval_of_pair(f, r)[0] for r in rates} for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    T = max(len(gaps), 1)
    total_traces = sum(a["n"] for a in acc.values())

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": "",
        "v1_total_traces": total_traces,
        "v1_num_rounds": num_rounds,
        "v1_stop_reason": stop_reason,
        "v1_frozen_rate_pairs": len(frozen),
        "v1_use_freeze": use_freeze,
        "v1_eps_stop": eps_stop,
        "v1_min_tries": min_tries,
        "v1_ci_mode": ci_mode,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== V1{'-FREEZE' if use_freeze else ''} done: stop={stop_reason} rounds={num_rounds} "
          f"traces={total_traces} frozen_rates={len(frozen)}/{len(faults)*len(rates)} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_V1(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """v1, NO freezing: each fault judged by its own marginal-CI score; simulate undecided faults'
    ALL rates until adjacent orders separate (or budget). See _v1_run."""
    return _v1_run(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations,
                   candidate_fault_modes, fault_rate_candidates, epsilon, use_freeze=False)


def fault_identification_non_deterministic_PO_unknown_fault_rate_V1_FREEZE(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """v1 WITH freezing: same as V1, but each round also freezes (stops simulating) any rate that
    provably cannot be its fault's best rate, so budget is spent only on live rates. See _v1_run."""
    return _v1_run(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations,
                   candidate_fault_modes, fault_rate_candidates, epsilon, use_freeze=True)


def _v2_run(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations,
            candidate_fault_modes, fault_rate_candidates, epsilon,
            init_batch=50, min_tries=100, max_tries=2000, batch_size=50):
    """v2 unknown-fault-rate diagnoser -- the CONSERVATIVE "match brute-force, save time when safe"
    design.

    Goal: same fault rank as the full (brute-force) ufr diagnoser, only faster where it is safe.

    Key structure (fixes the earlier incomparable-partial-sums bug):
      0. INIT every (fault, rate, gap) with a small batch (init_batch). Now EVERY pair has an estimate
         for EVERY gap, so pair scores L = sum_gaps log p_hat are always summed over the SAME full gap
         set and are directly comparable. (Comparing sums over different gap subsets is what broke the
         first version: fewer gaps -> higher L -> less-sampled pairs spuriously won.)
      1. REFINE only the CONTENDED pairs toward epsilon (brute-force adaptive rule: keep sampling a
         gap until its Wald margin 1.96*sqrt(p(1-p)/n) < epsilon, capped at max_tries). Freezing gates
         which pairs get refined; it never removes a gap:
           * FREEZE RATES (v1 rule): a rate whose interval sits below another live rate's low end can't
             be its fault's best -> stop refining it (stays at init precision).
           * DECIDE FAULTS: a fault confidently separated from both neighbours has a fixed rank ->
             stop refining it (stays at current precision).
      2. RANK by each fault's best-rate score over all gaps.

    Time is saved because dominated rates and decided faults stay at the cheap init precision while the
    contenders (incl. the true fault) are driven to full's epsilon precision -> the ranking tracks full
    where it matters, and the coarse tail is where the savings come from."""
    import os as _os
    epsilon = float(_os.environ.get("MG_V2_EPS", epsilon))
    init_batch = int(_os.environ.get("MG_V2_INIT", init_batch))
    min_tries = int(_os.environ.get("MG_V2_MIN", min_tries))
    max_tries = int(_os.environ.get("MG_V2_MAX", max_tries))
    batch_size = int(_os.environ.get("MG_V2_BATCH", batch_size))
    # L-CI aggregation: "tight" = proper quadrature sqrt(sum half_g^2) (narrow -> freezing/deciding
    # fire more); "loose" = sum of half-widths (conservative). gap order: "spread" = most-
    # discriminative gaps first (scheme A: variance across faults of the fault's best log-reproduce
    # prob), "natural" = trajectory order. Ordering only affects speed, never the final rank.
    ci_mode = _os.environ.get("MG_V2_CI", "tight")
    gap_order_mode = _os.environ.get("MG_V2_GAPORDER", "spread")

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}
    frozen_rates = set()      # (f, r) rates proven not to be their fault's best -> stop refining
    decided_faults = set()    # faults whose rank is fixed -> stop refining

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def gap_ci(a):
        """Wald p_hat + interval (the brute-force computation): (p, p_lo, p_hi)."""
        n = a["n"]
        p = a["hits"] / n if n else 1e-12
        m = 1.96 * math.sqrt(p * (1.0 - p) / n) if n else 1.0
        return p, max(p - m, 1e-12), min(max(p + m, 1e-12), 1.0)

    def gap_settled(a):
        """Per-estimate epsilon stop (brute-force rule): Wald margin < epsilon (past min_tries), or at
        the max_tries cap."""
        n = a["n"]
        if n >= max_tries:
            return True
        if n >= min_tries:
            p = a["hits"] / n
            if 1.96 * math.sqrt(p * (1.0 - p) / n) < epsilon:
                return True
        return False

    def pair_interval(f, r):
        """(L_point, L_lo, L_hi) over ALL gaps (every pair has all gaps -> scores comparable). The
        half-width is TIGHT (proper quadrature sqrt(sum half_g^2)) by default, or LOOSE (sum half_g)
        under MG_V2_CI=loose. Tight is much narrower, so freezing/deciding fire more."""
        Lp = 0.0; loose = 0.0; sq = 0.0
        for g in gaps:
            p, plo, phi = gap_ci(acc[(f, r, g["idx"])])
            Lp += math.log(max(p, 1e-12))
            h = 0.5 * (math.log(max(phi, 1e-12)) - math.log(max(plo, 1e-12)))
            loose += h; sq += h * h
        H = math.sqrt(sq) if ci_mode == "tight" else loose
        return Lp, Lp - H, Lp + H

    def fault_score(f):
        live = [r for r in rates if (f, r) not in frozen_rates] or rates
        ivs = {r: pair_interval(f, r) for r in live}
        best_r = max(live, key=lambda r: ivs[r][0])
        Lp = ivs[best_r][0]
        Llo = max(ivs[r][1] for r in live)
        Lhi = max(ivs[r][2] for r in live)
        return Lp, Llo, Lhi, best_r

    # ----- 0. INIT: seed every (pair, gap) so all pair scores are summed over the SAME full gap set
    for f in faults:
        for r in rates:
            for g in gaps:
                sample(f, r, g["idx"], init_batch)

    def refreeze_decide():
        """Freeze rates that can't be their fault's best, and mark faults whose rank is now fixed as
        decided. Returns the still-undecided fault set. Uses the full-gap (tight) intervals."""
        for f in faults:
            if f in decided_faults:
                continue
            live = [r for r in rates if (f, r) not in frozen_rates]
            if len(live) <= 1:
                continue
            ivs = {r: pair_interval(f, r) for r in live}
            best_low = max(ivs[r][1] for r in live)
            for r in live:
                if ivs[r][2] < best_low:
                    frozen_rates.add((f, r))
        sc = {f: fault_score(f) for f in faults}
        order = sorted(faults, key=lambda f: sc[f][0], reverse=True)
        undec = set()
        for k in range(len(order) - 1):
            A, B = order[k], order[k + 1]
            if not (sc[A][1] > sc[B][2]):
                undec.add(A); undec.add(B)
        for f in faults:
            if f not in undec:
                decided_faults.add(f)
        return undec

    # ----- gap ORDER (scheme A): most-discriminative first = variance across faults of the fault's
    # best log-reproduce-prob on the gap, from the init batch. Ordering only affects speed.
    def gap_spread(gidx):
        vals = []
        for f in faults:
            a_best = max((acc[(f, r, gidx)] for r in rates), key=lambda a: (a["hits"] / a["n"] if a["n"] else 0.0))
            p = a_best["hits"] / a_best["n"] if a_best["n"] else 1e-12
            vals.append(math.log(max(p, 1e-12)))
        mu = sum(vals) / len(vals)
        return sum((v - mu) ** 2 for v in vals) / len(vals)
    gidx_all = [g["idx"] for g in gaps]
    gap_order = sorted(gidx_all, key=gap_spread, reverse=True) if gap_order_mode == "spread" else gidx_all

    # ----- 1. REFINE gap-by-gap in decisiveness order; re-freeze/decide after each gap so a pair that
    # dies on a decisive gap skips refinement of the remaining (less decisive) gaps -----
    num_rounds = 0
    stop_reason = "settled"
    undecided = refreeze_decide()
    for gidx in gap_order:
        if not undecided:
            stop_reason = "decided"; break
        # drive THIS gap to epsilon for the still-contended pairs, re-checking freezing as it tightens
        while True:
            did = False
            for f in list(undecided):
                for r in rates:
                    if (f, r) in frozen_rates:
                        continue
                    a = acc[(f, r, gidx)]
                    if gap_settled(a):
                        continue
                    sample(f, r, gidx, batch_size); did = True
            num_rounds += 1
            undecided = refreeze_decide()
            if not did or not undecided:
                break

    # ----- 2. build output (same schema family as the other ufr diagnosers) -----
    log_prob_total_per_fault_and_rate = {f: {r: pair_interval(f, r)[0] for r in rates} for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    T = max(len(gaps), 1)
    total_traces = sum(a["n"] for a in acc.values())

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": "",
        "v2_total_traces": total_traces,
        "v2_num_rounds": num_rounds,
        "v2_init_batch": init_batch,
        "v2_frozen_rate_pairs": len(frozen_rates),
        "v2_decided_faults": len(decided_faults),
        "v2_stop_reason": stop_reason,
        "v2_epsilon": epsilon,
        "v2_ci_mode": ci_mode,
        "v2_gap_order": gap_order_mode,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== V2 done: stop={stop_reason} rounds={num_rounds} traces={total_traces} "
          f"frozen_rates={len(frozen_rates)}/{len(faults)*len(rates)} decided_faults={len(decided_faults)}/{len(faults)} "
          f"ci={ci_mode} gaporder={gap_order_mode} =====")
    return output


def fault_identification_non_deterministic_PO_unknown_fault_rate_V2(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """v2: conservative "match brute-force, save time when safe" diagnoser. Every computed estimate is
    epsilon-precise (full's adaptive MC); time is saved only by freezing rates/faults that provably
    cannot change the ranking. See _v2_run."""
    return _v2_run(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations,
                   candidate_fault_modes, fault_rate_candidates, epsilon)


def fault_identification_non_deterministic_PO_unknown_fault_rate_WWMG(
        debug_print, render_mode, instance_seed, ml_model_name, domain_name,
        observations, candidate_fault_modes, fault_rate_candidates, epsilon):
    """WWMG (Widest-Wilson-Margin-Gap) -- dedicated, HARDCODED smart-allocation diagnoser
    (mg_method = 'wwmg'; formerly 'v2b'). SIMS-STUDY variant: "same total simulation budget as
    brute-force fixed-N, spend it smarter."

    The comparison axis is TOTAL simulations. Brute-force fixed-N spends exactly N sims on EVERY
    (fault, rate, gap) estimate -> B = N * pairs * gaps. wwmg is given the SAME budget B and tries to
    reach a better real-fault rank by allocating those sims non-uniformly:

      0. INIT every (fault, rate, gap) with a small uniform batch (init_batch, default 30 -- respects
         the ~20-30 floor CI theory needs). This equalises gap counts (every pair scores L over the
         SAME gaps -> comparable) and gives a first rough CI.
      1. Spend the REMAINING budget R = B - init_batch*pairs*gaps in rounds. Each round gives a batch
         to the WIDEST-Wilson-CI gap (in log-space) of every still-CONTENDED pair, so sims flow to the
         estimates that most limit the ranking. Between rounds:
           * FREEZE RATES: a rate whose L interval sits below another live rate's low end can't be its
             fault's best -> stop refining it (frees its budget for contenders).
           * DECIDE FAULTS: a fault confidently separated from both ranking neighbours is fixed ->
             stop refining it.
         Stop when the budget B is exhausted (spend it all, like brute force) OR the ranking is fully
         settled early (then wwmg lands at FEWER sims than brute-force-N -- an even stronger result).
      2. RANK by each fault's best-rate JEFFREYS score over all gaps -- the SAME point estimator as
         brute-force fixed-N, so the only thing that differs between wwmg and brute force is the
         ALLOCATION, never the scoring. That is what makes the rank-vs-total-sims comparison fair.

    Two estimator roles, deliberately separate:
      * RANKING score  -> Jeffreys point p=(hits+0.5)/(n+1)   (matches brute force; boundary-safe).
      * PRUNING interval (freeze/decide/widest-gap) -> Wilson score interval (boundary-safe; a 0-hit
        does NOT collapse to a false-certain 0 the way Wald does).
    No Wald anywhere, no 1e-12 floor in the ranking."""
    import os as _os
    # --- the only tunable: the study variable swept on the cluster ---
    budget_N = int(_os.environ.get("MG_WWMG_N", "100"))
    # --- hardcoded method constants (fixed for the comparison; NOT env-tunable) ---
    init_batch = 30        # uniform warm-up sims per (fault,rate,gap)
    batch_size = 20        # per-round batch added to a contended pair's widest-CI gap
    ci_mode = "tight"      # L-interval half-width: quadrature (sqrt of sum of squared gap half-widths)
    use_jeffreys = True    # rank by Jeffreys point estimate (matches brute-force)

    diagnosis_seed = instance_seed + SIMULATION_OFFSET
    policy = load_trained_model(domain_name, ml_model_name)
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)
    assert comparators[domain_name](observations[0], initial_obs)
    comparator = comparators[domain_name]
    t0 = time.time()

    faults = list(candidate_fault_modes.keys())
    rates = list(fault_rate_candidates)

    gaps = []
    last = 0
    for i in range(1, len(observations)):
        if observations[i] is None:
            continue
        gaps.append({"idx": len(gaps), "start": observations[last], "end": observations[i],
                     "length": i - last, "seed": diagnosis_seed + last})
        last = i

    n_pairs = len(faults) * len(rates)
    n_gaps = max(len(gaps), 1)
    total_budget = budget_N * n_pairs * len(gaps)   # match brute-force fixed-N total sims

    acc = {(f, r, g["idx"]): {"hits": 0, "n": 0} for f in faults for r in rates for g in gaps}
    frozen_rates = set()
    decided_faults = set()

    def sample(f, r, gidx, k):
        a = acc[(f, r, gidx)]; g = gaps[gidx]; fm = candidate_fault_modes[f]
        base = g["seed"]; rng = random.Random()
        for i in range(a["n"], a["n"] + k):
            s = base + i * MAX_STATES
            rng.seed(s)
            nxt = execute_one_trace(g["start"], g["length"], fm, r, domain_name, s, rng,
                                    simulator, policy, False)
            if comparator(nxt, g["end"]):
                a["hits"] += 1
            a["n"] += 1

    def point(a):
        """RANKING point estimate: Jeffreys (hits+0.5)/(n+1), else Wald with a 1e-12 floor."""
        n = a["n"]
        if n == 0:
            return 1e-12
        if use_jeffreys:
            return (a["hits"] + 0.5) / (n + 1.0)
        return max(a["hits"] / n, 1e-12)

    def wilson(a):
        """PRUNING interval: 95% Wilson score interval (p_lo, p_hi), boundary-safe."""
        n = a["n"]
        if n == 0:
            return 1e-12, 1.0
        z = 1.96
        phat = a["hits"] / n
        denom = 1.0 + z * z / n
        center = (phat + z * z / (2.0 * n)) / denom
        half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
        return max(center - half, 1e-12), min(center + half, 1.0)

    def gap_logwidth(a):
        lo, hi = wilson(a)
        return math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12))

    def pair_interval(f, r):
        """(L_point, L_lo, L_hi) over ALL gaps. L_point uses the Jeffreys point; the half-width uses
        the Wilson interval, combined TIGHT (quadrature: sqrt of sum of squared per-gap half-widths)."""
        Lp = 0.0; loose = 0.0; sq = 0.0
        for g in gaps:
            a = acc[(f, r, g["idx"])]
            Lp += math.log(max(point(a), 1e-12))
            lo, hi = wilson(a)
            h = 0.5 * (math.log(max(hi, 1e-12)) - math.log(max(lo, 1e-12)))
            loose += h; sq += h * h
        H = math.sqrt(sq) if ci_mode == "tight" else loose
        return Lp, Lp - H, Lp + H

    def fault_score(f):
        live = [r for r in rates if (f, r) not in frozen_rates] or rates
        ivs = {r: pair_interval(f, r) for r in live}
        best_r = max(live, key=lambda r: ivs[r][0])
        Lp = ivs[best_r][0]
        Llo = max(ivs[r][1] for r in live)
        Lhi = max(ivs[r][2] for r in live)
        return Lp, Llo, Lhi, best_r

    def refreeze_decide():
        """Freeze dominated rates; decide faults whose rank is fixed. Returns the undecided fault set."""
        for f in faults:
            if f in decided_faults:
                continue
            live = [r for r in rates if (f, r) not in frozen_rates]
            if len(live) <= 1:
                continue
            ivs = {r: pair_interval(f, r) for r in live}
            best_low = max(ivs[r][1] for r in live)
            for r in live:
                if ivs[r][2] < best_low:
                    frozen_rates.add((f, r))
        sc = {f: fault_score(f) for f in faults}
        order = sorted(faults, key=lambda f: sc[f][0], reverse=True)
        undec = set()
        for k in range(len(order) - 1):
            A, B = order[k], order[k + 1]
            if not (sc[A][1] > sc[B][2]):
                undec.add(A); undec.add(B)
        for f in faults:
            if f not in undec:
                decided_faults.add(f)
        return undec

    # ----- 0. INIT (uniform), capped by the budget in the degenerate case -----
    for f in faults:
        for r in rates:
            for g in gaps:
                sample(f, r, g["idx"], min(init_batch, budget_N))
    spent = sum(a["n"] for a in acc.values())

    # ----- 1. spend the remaining budget on the widest-CI gap of each contended pair -----
    num_rounds = 0
    stop_reason = "budget"
    undecided = refreeze_decide()
    while spent < total_budget and undecided:
        did = False
        for f in list(undecided):
            if f in decided_faults:
                continue
            for r in rates:
                if (f, r) in frozen_rates:
                    continue
                # widest-Wilson-CI gap for this pair (log-space)
                gidx = max((g["idx"] for g in gaps),
                           key=lambda gi: gap_logwidth(acc[(f, r, gi)]))
                k = min(batch_size, total_budget - spent)
                if k <= 0:
                    break
                sample(f, r, gidx, k); spent += k; did = True
                if spent >= total_budget:
                    break
            if spent >= total_budget:
                break
        num_rounds += 1
        undecided = refreeze_decide()
        if not did:
            stop_reason = "no_live_pairs"; break
    if not undecided and stop_reason == "budget":
        stop_reason = "settled"

    # ----- 2. rank by best-rate Jeffreys score over all gaps -----
    log_prob_total_per_fault_and_rate = {f: {r: pair_interval(f, r)[0] for r in rates} for f in faults}
    best_rate_per_fault = {}; best_logL_per_fault = {}
    for f in faults:
        br = max(rates, key=lambda r: log_prob_total_per_fault_and_rate[f][r])
        best_rate_per_fault[f] = br
        best_logL_per_fault[f] = log_prob_total_per_fault_and_rate[f][br]
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    T = max(len(gaps), 1)
    total_traces = sum(a["n"] for a in acc.values())

    output = {
        "diagnosis_time_sec": time.time() - t0,
        "diagnosis_time_ms": (time.time() - t0) * 1000,
        "avg_gap_time": 0.0,
        "num_gaps": len(gaps),
        "sorted_faults": sorted_faults,
        "sorted_faults_with_exp_val": [(f, math.exp(L / T)) for f, L in sorted_faults],
        "best_rate_per_fault": best_rate_per_fault,
        "log_prob_total_per_fault_and_rate": log_prob_total_per_fault_and_rate,
        "fault_rate_candidates": fault_rate_candidates,
        "observations": observations,
        "observations_len": len(observations),
        "extra_output": "",
        "total_simulations": total_traces,
        "wwmg_total_traces": total_traces,
        "wwmg_total_budget": total_budget,
        "wwmg_budget_N": budget_N,
        "wwmg_init_batch": init_batch,
        "wwmg_batch_size": batch_size,
        "wwmg_num_rounds": num_rounds,
        "wwmg_frozen_rate_pairs": len(frozen_rates),
        "wwmg_decided_faults": len(decided_faults),
        "wwmg_stop_reason": stop_reason,
        "wwmg_jeffreys": use_jeffreys,
        "wwmg_ci_mode": ci_mode,
        "adaptive_total_calls": len(acc),
        "adaptive_avg_real_tries": total_traces / len(acc) if acc else 0,
        "sims_avg": total_traces / len(acc) if acc else 0,
    }
    print(f"\n===== WWMG done: stop={stop_reason} N={budget_N} sims={total_traces}/{total_budget} "
          f"rounds={num_rounds} frozen_rates={len(frozen_rates)}/{n_pairs} "
          f"decided_faults={len(decided_faults)}/{len(faults)} jeffreys={use_jeffreys} ci={ci_mode} =====")
    return output


def fault_identification_non_deterministic_PO(
        debug_print, render_mode,

        instance_seed, ml_model_name,
        domain_name, observations,
        candidate_fault_modes, epsilon, fault_rate = None):

    diagnosis_seed = instance_seed + SIMULATION_OFFSET

    # load trained model as policy
    policy = load_trained_model(domain_name, ml_model_name)

    # load the environment as simulator
    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed)  # instance_seed IS the block base (slot 0)
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # MC seeding needs every gap-start index < MAX_STATES (the seed stride) so gaps stay on
    # distinct residue classes mod MAX_STATES; guarantee the trajectory fits.
    assert len(observations) <= MAX_STATES, (
        f"trajectory length {len(observations)} exceeds MAX_STATES {MAX_STATES}; "
        f"raise MAX_STATES in h_consts.")

    # initialize time counting
    diagnosis_time_sec_start = time.time()
    fault_prob_hat_for_step = {}

    last_observed_index = 0
    gap_times = []
    num_gaps = 0
    num_of_observed_states = 1
    adaptive_stats = []


    for i in range(1, len(observations)):
        if debug_print:
            print(f"DEBUG: iteration {i}")


        if observations[i] is None:
            continue

        fault_prob_hat_for_step[i] = {}

        num_of_observed_states+=1
        current_gap_length = i - last_observed_index

        min_tries = 100 + 10 * current_gap_length
        batch_size = 50
        # min_tries = 20
        # batch_size = 10
        scale = max(1.0, (0.025 / epsilon) ** 2)

        base_max = int(2500 * scale)
        gap_bonus = int(150 * current_gap_length * scale)
        max_tries = base_max + gap_bonus

        current_gap_seed = diagnosis_seed + last_observed_index
        top_seed_offset_during_iterations = (max_tries + 50) * MAX_STATES

        assert current_gap_seed + top_seed_offset_during_iterations  < instance_seed + SEED_BLOCK, (
            f"MC seeds overflow this instance's block: top offset {current_gap_seed + top_seed_offset_during_iterations} >= "
            f"SEED_BLOCK {instance_seed + SEED_BLOCK} (epsilon={epsilon}, max_tries={max_tries}, "
            f"MAX_STATES={MAX_STATES}). Increase SEED_BLOCK (e.g. 10_000_000).")

        # print(f"epsilon1 ={epsilon}, gap length ={current_gap_length} so max_tries = {max_tries}")

        gap_start_time = time.time()
        for curr_fault_key in candidate_fault_modes:

            res = simulate_m_traces_adaptive_monte_carlo(observations[last_observed_index],
                                                   observations[i],
                                                   current_gap_length,
                                                   candidate_fault_modes[curr_fault_key],
                                                   fault_rate,
                                                   domain_name,
                                                   current_gap_seed,  # gap residue class; per-trace stride = MAX_STATES
                                                   simulator,
                                                   policy,
                                                   comparators[domain_name],
                                                   debug_print,
                                                   min_tries=min_tries,
                                                   max_tries=max_tries,
                                                   batch_size=batch_size,
                                                   epsilon=epsilon)

            p_hat = max(res["p_hat"], 1e-12)
            fault_prob_hat_for_step[i][curr_fault_key] = p_hat
            adaptive_stats.append(res)

            if res["stop_reason"] == "max_tries":
                print(f"MAX HIT | gap={res['trace_length']} "
                      f"tries={res['num_of_tries']} "
                      f"p={res['p_hat']:.4f} "
                      f"margin={res['margin']}"
                      f"curr_fault_key={curr_fault_key}")
            else:
                pass
                """
                lower = max(0.0, res["p_hat"] - res["margin"])
                upper = min(1.0, res["p_hat"] + res["margin"])

                print(f"CONF STOP | gap={res['trace_length']} "
                      f"tries={res['num_of_tries']} "
                      f"p_hat={res['p_hat']:.4f} "
                      f"95% CI=[{lower:.4f}, {upper:.4f}] "
                      f"(±{res['margin']:.4f}) "
                      f"curr_fault_key={curr_fault_key}")
                """


        gap_end_time = time.time()
        gap_times.append(gap_end_time - gap_start_time)
        num_gaps += 1

        last_observed_index = i

    log_prob_total_per_fault = {}

    # step 1
    for f in candidate_fault_modes:
        log_prob = 0.0
        for i in range(1, len(observations)):
            if observations[i] is None:
                continue
            p = fault_prob_hat_for_step[i][f]
            log_prob += math.log(p)
        log_prob_total_per_fault[f] = log_prob

    # step 3 (same logic, just naming)
    best_logL_per_fault = {}
    best_rate_per_fault = {}

    for f in candidate_fault_modes:
        best_rate_per_fault[f] = fault_rate
        best_logL_per_fault[f] = log_prob_total_per_fault[f]

    # Sort faults by log-likelihood (descending)
    sorted_faults = sorted(best_logL_per_fault.items(), key=lambda x: x[1], reverse=True)
    T = num_of_observed_states - 1

    # sorted_faults: List[Tuple[fault_key, logL]]
    sorted_faults_geo = [(fault, math.exp(logL / T)) for fault, logL in sorted_faults]

    print("Fault scores (higher is better):")
    extra_output = ""
    for fault, logL in sorted_faults:
        rate = best_rate_per_fault[fault]
        curr_output = (f"Fault: {fault}, logL: {logL:.6f}, "
                       f"Exp of LogL: {math.exp(logL):.6f}, "
                       f"Normalized LogL: {(logL / T):.6f}, "
                       f"Exp of Normalized LogL: {math.exp(logL / T):.6f}, "
                       f"Best Rate: {rate}")

        print(curr_output)
        extra_output += curr_output
        extra_output += "\n"

    diagnosis_time_sec_end = time.time()
    diagnosis_time_sec = diagnosis_time_sec_end - diagnosis_time_sec_start
    diagnosis_time_ms = diagnosis_time_sec * 1000

    avg_gap_time = sum(gap_times) / len(gap_times) if gap_times else 0.0

    output = {}
    output["diagnosis_time_sec"] = diagnosis_time_sec
    output["diagnosis_time_ms"] = diagnosis_time_ms

    output["avg_gap_time"] = avg_gap_time
    output["num_gaps"] = num_gaps

    output["sorted_faults"] = sorted_faults
    output["sorted_faults_with_exp_val"] = sorted_faults_geo
    output["observations"] = observations
    output["observations_len"] = len(observations)
    output["extra_output"] = extra_output

    total_calls = len(adaptive_stats)
    adaptive_total_real_tries = sum(
        s["num_of_tries"]
        for s in adaptive_stats
    )
    avg_tries = adaptive_total_real_tries / total_calls
    adaptive_max_tries_avg = sum(s["max_tries"] for s in adaptive_stats) / total_calls
    adaptive_min_tries_avg = sum(s["min_tries"] for s in adaptive_stats) / total_calls
    max_hits = sum(1 for s in adaptive_stats if s["stop_reason"] == "max_tries")
    conf_hits = total_calls - max_hits

    margins = [
        s["margin"]
        for s in adaptive_stats
        if s["margin"] is not None
    ]

    avg_margin = sum(margins) / len(margins) if margins else None

    avg_p_hat = (
        sum(s["p_hat"] for s in adaptive_stats) / len(adaptive_stats)
        if adaptive_stats else None
    )

    output["adaptive_total_calls"] = total_calls
    output["adaptive_avg_real_tries"] = avg_tries
    output["adaptive_total_real_tries"] = adaptive_total_real_tries
    output["adaptive_max_tries_avg"] = adaptive_max_tries_avg
    output["adaptive_min_tries_avg"] = adaptive_min_tries_avg
    output["adaptive_max_stops"] = max_hits
    output["adaptive_conf_stops"] = conf_hits
    output["adaptive_max_stop_rate"] = max_hits / total_calls
    output["adaptive_ever_hit_max"] = bool(max_hits > 0)
    output["adaptive_avg_margin"] = avg_margin
    output["adaptive_avg_p_hat"] = avg_p_hat

    print("\n========= ADAPTIVE MC DEBUG =========")
    print(f"Total calls: {total_calls}")
    print(f"Avg tries: {avg_tries:.2f}")
    print(f"Confidence stops: {conf_hits}")
    print(f"Max stops: {max_hits}")
    print(f"Max stop rate: {max_hits / total_calls:.3f}")


    return output



def SIF(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy

    policy = load_trained_model(domain_name, ml_model_name)

    # load the environment as simulator

    simulator = make_wrapped_env(domain_name, render_mode)
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize maximum size of G
    G_max_size = 0

    # initialize unique ID's for each fault mode in order to represent different branchings
    I = {}
    for key_j in candidate_fault_modes:
        I[key_j] = 0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        A_j = []
        G[key_j + f'_{I[key_j]}'] = [candidate_fault_modes[key_j], A_j, S_0]
        I[key_j] = I[key_j] + 1
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    for i in range(1, len(observations)):
        ts1 = time.time()
        irrelevant_keys = []
        new_relevant_keys = {}
        for key_j in G.keys():
            a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
            a_gag_i = int(a_gag_i)
            a_gag_i_j = G[key_j][0](a_gag_i)

            # apply the normal and the faulty action on the reconstructed states, respectively
            simulator.set_state(G[key_j][2])
            S_gag_i, reward, done, trunc, info = simulator.step(a_gag_i)
            simulator.set_state(G[key_j][2])
            S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
            if observations[i] is not None:
                # the case where there is an observation that can be checked
                S_gag_i_eq_S_i = comparators[domain_name](S_gag_i, observations[i])
                S_gag_i_j_eq_S_i = comparators[domain_name](S_gag_i_j, observations[i])
                if S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                    # a_gag_i not changed, f_j cannot change a_gag_i
                    if debug_print:
                        print(f'case 1: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1].append(int(a_gag_i))
                    G[key_j][2] = S_gag_i
                elif S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                    # a_gag_i not changed, f_j can    change a_gag_i
                    if debug_print:
                        print(f'case 2: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1].append(int(a_gag_i))
                    G[key_j][2] = S_gag_i
                elif not S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                    # a_gag_i     changed, f_j cannot change a_gag_i
                    if debug_print:
                        print(f'case 3: kicking                     (a_gag_i     changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    irrelevant_keys.append(key_j)
                elif not S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                    # a_gag_i     changed, f_j can    change a_gag_i
                    if debug_print:
                        print(f'case 4: adding a_gag_i_j, S_gag_i_j (a_gag_i     changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1].append(int(a_gag_i_j))
                    G[key_j][2] = S_gag_i_j
            else:
                # the case where there is no observation to be checked - insert the normal action and state to the original key
                if debug_print:
                    print(f'case 5: adding a_gag_i, S_gag_i     (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                G[key_j][1].append(int(a_gag_i))
                G[key_j][2] = S_gag_i
                if a_gag_i != a_gag_i_j:
                    # if the action was changed - create new trajectory and insert it as well
                    if debug_print:
                        print(f'case 6: adding a_gag_i_j, S_gag_i_j (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    A_j_to_fault = copy.deepcopy(G[key_j][1])
                    A_j_to_fault[-1] = a_gag_i_j
                    k_j = key_j.split('_')[0]
                    new_relevant_keys[k_j + f'_{I[k_j]}'] = [candidate_fault_modes[k_j],  A_j_to_fault, S_gag_i_j]
                    I[k_j] = I[k_j] + 1
        # add new relevant fault modes
        for key in new_relevant_keys:
            G[key] = new_relevant_keys[key]
        # remove the irrelevant fault modes
        for key in irrelevant_keys:
            G.pop(key)
        te1 = time.time()
        diagnosis_runtime_sec += te1 - ts1

        # filter out similar trajectories (applies to taxi only)
        if domain_name == "Taxi_v3":
            FG = {}
            for key in G.keys():
                key_raw = key.split('_')[0]
                state = G[key][2]
                if not fm_and_state_in_set(key_raw, state, FG):
                    FG[key] = G[key]
            G = FG

        # update the maximum size of G
        G_max_size = max(G_max_size, len(G))

        if debug_print:
            if observations[i] is not None:
                print(f'STEP {i}/{len(observations)}: OBSERVED')
            else:
                print(f'STEP {i}/{len(observations)}: HIDDEN')
            print(f'STEP {i}/{len(observations)}: ADDED   {len(new_relevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(new_relevant_keys.keys()))}')
            print(f'STEP {i}/{len(observations)}: KICKED  {len(irrelevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')
            print(f'STEP {i}/{len(observations)}: G         \t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(G.keys()))}\n')

        if len(G) == 1:
            if debug_print:
                print(f"i broke at {i}")
            break

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": G_max_size
    }

    return raw_output


def SIFU(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize maximum size of G
    G_max_size = 0

    # initialize unique ID's for each fault mode in order to represent different branchings
    I = {}
    for key_j in candidate_fault_modes:
        I[key_j] = 0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        G[key_j + f'_{I[key_j]}'] = [candidate_fault_modes[key_j], [None] * (len(observations)-1), None]
        I[key_j] = I[key_j] + 1
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    # compute index queue (the computed is of the form: [(b1,e1), (b2,e2), ..., (bm,em)]  )
    ts1 = time.time()
    index_pairs = {}
    i = 0
    for j in range(1, len(observations)):
        if observations[j] is None:
            continue
        else:
            i_s = str(i).zfill(3)
            j_s = str(j).zfill(3)
            index_pairs[f"{i_s}_{j_s}"] = j - i
            i = j
    sorted_index_pairs = sorted(index_pairs.keys(), key=lambda k: (index_pairs[k], k))
    index_queue = [(int(item.split("_")[0]), int(item.split("_")[1])) for item in sorted_index_pairs]
    te1 = time.time()
    initialization_runtime_sec += te1 - ts1

    for irk in index_queue:
        if len(G) == 1:
            break
        for key in G.keys():
            G[key][2] = observations[irk[0]]
        for i in range(irk[0]+1, irk[1]+1):
            ts2 = time.time()
            irrelevant_keys = []
            new_relevant_keys = {}
            for key_j in G.keys():
                a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
                a_gag_i = int(a_gag_i)
                a_gag_i_j = G[key_j][0](a_gag_i)

                # apply the normal and the faulty action on the reconstructed states, respectively
                simulator.set_state(G[key_j][2])
                S_gag_i, reward, done, trunc, info = simulator.step(a_gag_i)
                simulator.set_state(G[key_j][2])
                S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
                if observations[i] is not None:
                    # the case where there is an observation that can be checked
                    S_gag_i_eq_S_i = comparators[domain_name](S_gag_i, observations[i])
                    S_gag_i_j_eq_S_i = comparators[domain_name](S_gag_i_j, observations[i])
                    if S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 1: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 2: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif not S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 3: kicking                     (a_gag_i     changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        irrelevant_keys.append(key_j)
                    elif not S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 4: adding a_gag_i_j, S_gag_i_j (a_gag_i     changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i_j)
                        G[key_j][2] = S_gag_i_j
                else:
                    # the case where there is no observation to be checked - insert the normal action and state to the original key
                    if debug_print:
                        print(f'case 5: adding a_gag_i, S_gag_i     (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1][i-1] = int(a_gag_i)
                    G[key_j][2] = S_gag_i
                    if a_gag_i != a_gag_i_j:
                        # if the action was changed - create new trajectory and insert it as well
                        if debug_print:
                            print(f'case 6: adding a_gag_i_j, S_gag_i_j (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        A_j_to_fault = copy.deepcopy(G[key_j][1])
                        A_j_to_fault[i-1] = a_gag_i_j
                        k_j = key_j.split('_')[0]
                        new_relevant_keys[k_j + f'_{I[k_j]}'] = [candidate_fault_modes[k_j],  A_j_to_fault, S_gag_i_j]
                        I[k_j] = I[k_j] + 1
            # add new relevant fault modes
            for key in new_relevant_keys:
                G[key] = new_relevant_keys[key]
            # remove the irrelevant fault modes
            for key in irrelevant_keys:
                G.pop(key)
            te2 = time.time()
            diagnosis_runtime_sec += te2 - ts2

            # filter out similar trajectories (applies to taxi only)
            if domain_name == "Taxi_v3":
                FG = {}
                for key in G.keys():
                    key_raw = key.split('_')[0]
                    state = G[key][2]
                    if not fm_and_state_in_set(key_raw, state, FG):
                        FG[key] = G[key]
                G = FG

            # update the maximum size of G
            G_max_size = max(G_max_size, len(G))

            if debug_print:
                if observations[i] is not None:
                    print(f'STEP {i}/{len(observations)}: OBSERVED')
                else:
                    print(f'STEP {i}/{len(observations)}: HIDDEN')
                print(f'STEP {i}/{len(observations)}: ADDED   {len(new_relevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(new_relevant_keys.keys()))}')
                print(f'STEP {i}/{len(observations)}: KICKED  {len(irrelevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')
                print(f'STEP {i}/{len(observations)}: G         \t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(G.keys()))}\n')

            if len(G) == 1:
                if debug_print:
                    print(f"i broke at {i}")
                break

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": G_max_size
    }

    return raw_output


def SIFU2(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize maximum size of G
    G_max_size = 0

    # initialize unique ID's for each fault mode in order to represent different branchings
    I = {}
    for key_j in candidate_fault_modes:
        I[key_j] = 0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        G[key_j + f'_{I[key_j]}'] = [candidate_fault_modes[key_j], [None] * (len(observations)-1), None]
        I[key_j] = I[key_j] + 1
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    # compute index queue (the computed is of the form: [(b1,e1), (b2,e2), ..., (bm,em)]  )
    ts1 = time.time()
    index_pairs = {}
    i = 0
    for j in range(1, len(observations)):
        if observations[j] is None:
            continue
        else:
            i_s = str(i).zfill(3)
            j_s = str(j).zfill(3)
            index_pairs[f"{i_s}_{j_s}"] = j - i
            i = j
    useful_index_pairs = {}
    for pair in index_pairs:
        b = int(pair.split("_")[0])
        e = int(pair.split("_")[1])
        S = observations[b]
        simulator.set_state(S)
        for i in range(e - b):
            a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
            a = int(a)
            S, reward, done, trunc, info = simulator.step(a)
        if not comparators[domain_name](observations[e], S):
            useful_index_pairs[pair] = index_pairs[pair]
    sorted_useful_index_pairs = sorted(useful_index_pairs.keys(), key=lambda k: (useful_index_pairs[k], k))
    index_queue = [(int(item.split("_")[0]), int(item.split("_")[1])) for item in sorted_useful_index_pairs]
    te1 = time.time()
    initialization_runtime_sec += te1 - ts1

    for irk in index_queue:
        if len(G) == 1:
            break
        for key in G.keys():
            G[key][2] = observations[irk[0]]
        for i in range(irk[0]+1, irk[1]+1):
            ts2 = time.time()
            irrelevant_keys = []
            new_relevant_keys = {}
            for key_j in G.keys():
                a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
                a_gag_i = int(a_gag_i)
                a_gag_i_j = G[key_j][0](a_gag_i)

                # apply the normal and the faulty action on the reconstructed states, respectively
                simulator.set_state(G[key_j][2])
                S_gag_i, reward, done, trunc, info = simulator.step(a_gag_i)
                simulator.set_state(G[key_j][2])
                S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
                if observations[i] is not None:
                    # the case where there is an observation that can be checked
                    S_gag_i_eq_S_i = comparators[domain_name](S_gag_i, observations[i])
                    S_gag_i_j_eq_S_i = comparators[domain_name](S_gag_i_j, observations[i])
                    if S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 1: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 2: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif not S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 3: kicking                     (a_gag_i     changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        irrelevant_keys.append(key_j)
                    elif not S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 4: adding a_gag_i_j, S_gag_i_j (a_gag_i     changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i_j)
                        G[key_j][2] = S_gag_i_j
                else:
                    # the case where there is no observation to be checked - insert the normal action and state to the original key
                    if debug_print:
                        print(f'case 5: adding a_gag_i, S_gag_i     (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1][i-1] = int(a_gag_i)
                    G[key_j][2] = S_gag_i
                    if a_gag_i != a_gag_i_j:
                        # if the action was changed - create new trajectory and insert it as well
                        if debug_print:
                            print(f'case 6: adding a_gag_i_j, S_gag_i_j (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        A_j_to_fault = copy.deepcopy(G[key_j][1])
                        A_j_to_fault[i-1] = a_gag_i_j
                        k_j = key_j.split('_')[0]
                        new_relevant_keys[k_j + f'_{I[k_j]}'] = [candidate_fault_modes[k_j],  A_j_to_fault, S_gag_i_j]
                        I[k_j] = I[k_j] + 1
            # add new relevant fault modes
            for key in new_relevant_keys:
                G[key] = new_relevant_keys[key]
            # remove the irrelevant fault modes
            for key in irrelevant_keys:
                G.pop(key)
            te2 = time.time()
            diagnosis_runtime_sec += te2 - ts2

            # filter out similar trajectories (applies to taxi only)
            if domain_name == "Taxi_v3":
                FG = {}
                for key in G.keys():
                    key_raw = key.split('_')[0]
                    state = G[key][2]
                    if not fm_and_state_in_set(key_raw, state, FG):
                        FG[key] = G[key]
                G = FG

            # update the maximum size of G
            G_max_size = max(G_max_size, len(G))

            if debug_print:
                if observations[i] is not None:
                    print(f'STEP {i}/{len(observations)}: OBSERVED')
                else:
                    print(f'STEP {i}/{len(observations)}: HIDDEN')
                print(f'STEP {i}/{len(observations)}: ADDED   {len(new_relevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(new_relevant_keys.keys()))}')
                print(f'STEP {i}/{len(observations)}: KICKED  {len(irrelevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')
                print(f'STEP {i}/{len(observations)}: G         \t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(G.keys()))}\n')

            if len(G) == 1:
                if debug_print:
                    print(f"i broke at {i}")
                break

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": G_max_size
    }

    return raw_output


def SIFU3(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize maximum size of G
    G_max_size = 0

    # initialize unique ID's for each fault mode in order to represent different branchings
    I = {}
    for key_j in candidate_fault_modes:
        I[key_j] = 0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        G[key_j + f'_{I[key_j]}'] = [candidate_fault_modes[key_j], [None] * (len(observations)-1), None]
        I[key_j] = I[key_j] + 1
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    # compute index queue (the computed is of the form: [(b1,e1), (b2,e2), ..., (bm,em)]  )
    # at the same time, collect the action types to be tested
    ts1 = time.time()
    index_pairs = {}
    i = 0
    for j in range(1, len(observations)):
        if observations[j] is None:
            continue
        else:
            i_s = str(i).zfill(3)
            j_s = str(j).zfill(3)
            index_pairs[f"{i_s}_{j_s}"] = [j - i, None]
            i = j
    index_pairs_failed = {}
    for pair in index_pairs:
        b = int(pair.split("_")[0])
        e = int(pair.split("_")[1])
        S = observations[b]
        simulator.set_state(S)
        for i in range(e - b):
            a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
            a = int(a)
            # print(f'i {b + i}: a {a}')
            S, reward, done, trunc, info = simulator.step(a)
        if not comparators[domain_name](observations[e], S):
            index_pairs_failed[pair] = [index_pairs[pair][0], set()]
            # index_pairs[pair][1] = 'FAIL'
            # print(f'pair {pair}: FAIL\n')
        # else:
        #     index_pairs[pair][1] = '  OK'
        # print(f'pair {pair}: OK\n')
    index_pairs_failed_sorted = {k: v for k, v in sorted(index_pairs_failed.items(), key=lambda item: (item[1][0], -len(item[1][1]), item[0]))}
    index_pairs_failed_sorted_useful = {}
    action_types_combined = set()
    for pair in index_pairs_failed_sorted:
        b = int(pair.split("_")[0])
        e = int(pair.split("_")[1])
        S = observations[b]
        simulator.set_state(S)
        for i in range(e - b):
            a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
            a = int(a)
            # print(f'i {b+i}: a {a}')
            index_pairs_failed_sorted[pair][1].add(a)
            S, reward, done, trunc, info = simulator.step(a)
        if len(index_pairs_failed_sorted[pair][1].difference(action_types_combined)) != 0:
            index_pairs_failed_sorted_useful[pair] = [index_pairs_failed_sorted[pair][0], index_pairs_failed_sorted[pair][1]]
            action_types_combined.update(index_pairs_failed_sorted[pair][1])
    index_queue = [(int(item.split("_")[0]), int(item.split("_")[1])) for item in index_pairs_failed_sorted_useful.keys()]
    te1 = time.time()
    initialization_runtime_sec += te1 - ts1

    for irk in index_queue:
        if len(G) == 1:
            break
        for key in G.keys():
            G[key][2] = observations[irk[0]]
        for i in range(irk[0]+1, irk[1]+1):
            ts2 = time.time()
            irrelevant_keys = []
            new_relevant_keys = {}
            for key_j in G.keys():
                a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
                a_gag_i = int(a_gag_i)
                a_gag_i_j = G[key_j][0](a_gag_i)

                # apply the normal and the faulty action on the reconstructed states, respectively
                simulator.set_state(G[key_j][2])
                S_gag_i, reward, done, trunc, info = simulator.step(a_gag_i)
                simulator.set_state(G[key_j][2])
                S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
                if observations[i] is not None:
                    # the case where there is an observation that can be checked
                    S_gag_i_eq_S_i = comparators[domain_name](S_gag_i, observations[i])
                    S_gag_i_j_eq_S_i = comparators[domain_name](S_gag_i_j, observations[i])
                    if S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 1: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 2: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif not S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 3: kicking                     (a_gag_i     changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        irrelevant_keys.append(key_j)
                    elif not S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 4: adding a_gag_i_j, S_gag_i_j (a_gag_i     changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i_j)
                        G[key_j][2] = S_gag_i_j
                else:
                    # the case where there is no observation to be checked - insert the normal action and state to the original key
                    if debug_print:
                        print(f'case 5: adding a_gag_i, S_gag_i     (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1][i-1] = int(a_gag_i)
                    G[key_j][2] = S_gag_i
                    if a_gag_i != a_gag_i_j:
                        # if the action was changed - create new trajectory and insert it as well
                        if debug_print:
                            print(f'case 6: adding a_gag_i_j, S_gag_i_j (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        A_j_to_fault = copy.deepcopy(G[key_j][1])
                        A_j_to_fault[i-1] = a_gag_i_j
                        k_j = key_j.split('_')[0]
                        new_relevant_keys[k_j + f'_{I[k_j]}'] = [candidate_fault_modes[k_j],  A_j_to_fault, S_gag_i_j]
                        I[k_j] = I[k_j] + 1
            # add new relevant fault modes
            for key in new_relevant_keys:
                G[key] = new_relevant_keys[key]
            # remove the irrelevant fault modes
            for key in irrelevant_keys:
                G.pop(key)
            te2 = time.time()
            diagnosis_runtime_sec += te2 - ts2

            # filter out similar trajectories (applies to taxi only)
            if domain_name == "Taxi_v3":
                FG = {}
                for key in G.keys():
                    key_raw = key.split('_')[0]
                    state = G[key][2]
                    if not fm_and_state_in_set(key_raw, state, FG):
                        FG[key] = G[key]
                G = FG

            # update the maximum size of G
            G_max_size = max(G_max_size, len(G))

            if debug_print:
                if observations[i] is not None:
                    print(f'STEP {i}/{len(observations)}: OBSERVED')
                else:
                    print(f'STEP {i}/{len(observations)}: HIDDEN')
                print(f'STEP {i}/{len(observations)}: ADDED   {len(new_relevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(new_relevant_keys.keys()))}')
                print(f'STEP {i}/{len(observations)}: KICKED  {len(irrelevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')
                print(f'STEP {i}/{len(observations)}: G         \t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(G.keys()))}\n')

            if len(G) == 1:
                if debug_print:
                    print(f"i broke at {i}")
                break

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": G_max_size
    }

    return raw_output


def SIFU4(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize maximum size of G
    G_max_size = 0

    # initialize unique ID's for each fault mode in order to represent different branchings
    I = {}
    for key_j in candidate_fault_modes:
        I[key_j] = 0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        G[key_j + f'_{I[key_j]}'] = [candidate_fault_modes[key_j], [None] * (len(observations)-1), None]
        I[key_j] = I[key_j] + 1
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    # compute index queue (the computed is of the form: [(b1,e1), (b2,e2), ..., (bm,em)]  )
    # at the same time, collect the action types to be tested
    ts1 = time.time()
    index_pairs = {}
    i = 0
    for j in range(1, len(observations)):
        if observations[j] is None:
            continue
        else:
            i_s = str(i).zfill(3)
            j_s = str(j).zfill(3)
            index_pairs[f"{i_s}_{j_s}"] = [j - i, None]
            i = j
    index_pairs_failed = {}
    for pair in index_pairs:
        b = int(pair.split("_")[0])
        e = int(pair.split("_")[1])
        S = observations[b]
        simulator.set_state(S)
        for i in range(e - b):
            a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
            a = int(a)
            # print(f'i {b + i}: a {a}')
            S, reward, done, trunc, info = simulator.step(a)
        if not comparators[domain_name](observations[e], S):
            index_pairs_failed[pair] = [index_pairs[pair][0], set()]
            # index_pairs[pair][1] = 'FAIL'
            # print(f'pair {pair}: FAIL\n')
        # else:
        #     index_pairs[pair][1] = '  OK'
        # print(f'pair {pair}: OK\n')
    index_pairs_failed_sorted = {k: v for k, v in sorted(index_pairs_failed.items(), key=lambda item: (item[1][0], -len(item[1][1]), item[0]))}
    index_pairs_failed_sorted_useful = {}
    action_types_combined = set()
    for pair in index_pairs_failed_sorted:
        b = int(pair.split("_")[0])
        e = int(pair.split("_")[1])
        S = observations[b]
        simulator.set_state(S)
        for i in range(e - b):
            a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
            a = int(a)
            # print(f'i {b+i}: a {a}')
            index_pairs_failed_sorted[pair][1].add(a)
            S, reward, done, trunc, info = simulator.step(a)
        if len(index_pairs_failed_sorted[pair][1].difference(action_types_combined)) != 0:
            index_pairs_failed_sorted_useful[pair] = [index_pairs_failed_sorted[pair][0], index_pairs_failed_sorted[pair][1]]
            action_types_combined.update(index_pairs_failed_sorted[pair][1])
    index_queue = [(int(item.split("_")[0]), int(item.split("_")[1])) for item in index_pairs_failed_sorted_useful.keys()]
    # filter fault modes that are not compatible with the healthy registered actions
    for pair in index_pairs_failed_sorted_useful.keys():
        actions = index_pairs_failed_sorted_useful[pair][1]
        fms_to_remove = []
        for fm in G.keys():
            fm_raw = fm.split('_')[0]
            fm_list = eval(fm_raw)
            to_remove = True
            for a in actions:
                if fm_list[a] != a:
                    to_remove = False
            if to_remove:
                fms_to_remove.append(fm)
        for fm in fms_to_remove:
            G.pop(fm)
    te1 = time.time()
    initialization_runtime_sec += te1 - ts1

    for irk in index_queue:
        if len(G) == 1:
            break
        for key in G.keys():
            G[key][2] = observations[irk[0]]
        for i in range(irk[0]+1, irk[1]+1):
            ts2 = time.time()
            irrelevant_keys = []
            new_relevant_keys = {}
            for key_j in G.keys():
                a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
                a_gag_i = int(a_gag_i)
                a_gag_i_j = G[key_j][0](a_gag_i)

                # apply the normal and the faulty action on the reconstructed states, respectively
                simulator.set_state(G[key_j][2])
                S_gag_i, reward, done, trunc, info = simulator.step(a_gag_i)
                simulator.set_state(G[key_j][2])
                S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
                if observations[i] is not None:
                    # the case where there is an observation that can be checked
                    S_gag_i_eq_S_i = comparators[domain_name](S_gag_i, observations[i])
                    S_gag_i_j_eq_S_i = comparators[domain_name](S_gag_i_j, observations[i])
                    if S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 1: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 2: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif not S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 3: kicking                     (a_gag_i     changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        irrelevant_keys.append(key_j)
                    elif not S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 4: adding a_gag_i_j, S_gag_i_j (a_gag_i     changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i_j)
                        G[key_j][2] = S_gag_i_j
                else:
                    # the case where there is no observation to be checked - insert the normal action and state to the original key
                    if debug_print:
                        print(f'case 5: adding a_gag_i, S_gag_i     (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1][i-1] = int(a_gag_i)
                    G[key_j][2] = S_gag_i
                    if a_gag_i != a_gag_i_j:
                        # if the action was changed - create new trajectory and insert it as well
                        if debug_print:
                            print(f'case 6: adding a_gag_i_j, S_gag_i_j (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        A_j_to_fault = copy.deepcopy(G[key_j][1])
                        A_j_to_fault[i-1] = a_gag_i_j
                        k_j = key_j.split('_')[0]
                        new_relevant_keys[k_j + f'_{I[k_j]}'] = [candidate_fault_modes[k_j],  A_j_to_fault, S_gag_i_j]
                        I[k_j] = I[k_j] + 1
            # add new relevant fault modes
            for key in new_relevant_keys:
                G[key] = new_relevant_keys[key]
            # remove the irrelevant fault modes
            for key in irrelevant_keys:
                G.pop(key)
            te2 = time.time()
            diagnosis_runtime_sec += te2 - ts2

            # filter out similar trajectories (applies to taxi only)
            if domain_name == "Taxi_v3":
                FG = {}
                for key in G.keys():
                    key_raw = key.split('_')[0]
                    state = G[key][2]
                    if not fm_and_state_in_set(key_raw, state, FG):
                        FG[key] = G[key]
                G = FG

            # update the maximum size of G
            G_max_size = max(G_max_size, len(G))

            if debug_print:
                if observations[i] is not None:
                    print(f'STEP {i}/{len(observations)}: OBSERVED')
                else:
                    print(f'STEP {i}/{len(observations)}: HIDDEN')
                print(f'STEP {i}/{len(observations)}: ADDED   {len(new_relevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(new_relevant_keys.keys()))}')
                print(f'STEP {i}/{len(observations)}: KICKED  {len(irrelevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')
                print(f'STEP {i}/{len(observations)}: G         \t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(G.keys()))}\n')

            if len(G) == 1:
                if debug_print:
                    print(f"i broke at {i}")
                break

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": G_max_size
    }

    return raw_output


def SIFU5(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize maximum size of G
    G_max_size = 0

    # initialize unique ID's for each fault mode in order to represent different branchings
    I = {}
    for key_j in candidate_fault_modes:
        I[key_j] = 0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        G[key_j + f'_{I[key_j]}'] = [candidate_fault_modes[key_j], [None] * (len(observations)-1), None]
        I[key_j] = I[key_j] + 1
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    # compute index queue (the computed is of the form: [(b1,e1), (b2,e2), ..., (bm,em)]  )
    # at the same time, collect the action types to be tested
    ts1 = time.time()
    index_pairs = {}
    i = 0
    for j in range(1, len(observations)):
        if observations[j] is None:
            continue
        else:
            i_s = str(i).zfill(3)
            j_s = str(j).zfill(3)
            index_pairs[f"{i_s}_{j_s}"] = [j - i, None]
            i = j
    # compute the conflicts - that is, the index pairs that failed
    index_pairs_failed = {}
    for pair in index_pairs:
        action_types_pair = set()
        b = int(pair.split("_")[0])
        e = int(pair.split("_")[1])
        S = observations[b]
        simulator.set_state(S)
        for i in range(e - b):
            a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
            a = int(a)
            # print(f'i {b + i}: a {a}')
            action_types_pair.add(a)
            S, reward, done, trunc, info = simulator.step(a)
        if not comparators[domain_name](observations[e], S):
            index_pairs_failed[pair] = [index_pairs[pair][0], action_types_pair]
            # index_pairs[pair][1] = 'FAIL'
            # print(f'pair {pair}: FAIL\n')
        # else:
        #     index_pairs[pair][1] = '  OK'
        # print(f'pair {pair}: OK\n')
    # sort the pairs that failed according to length
    index_pairs_failed_sorted = {k: v for k, v in sorted(index_pairs_failed.items(), key=lambda item: (item[1][0], -len(item[1][1]), item[0]))}
    index_queue = [(int(item.split("_")[0]), int(item.split("_")[1])) for item in index_pairs_failed_sorted.keys()]
    # filter fault modes that are not compatible with the healthy registered actions
    for pair in index_pairs_failed_sorted.keys():
        actions = index_pairs_failed_sorted[pair][1]
        fms_to_remove = []
        for fm in G.keys():
            fm_raw = fm.split('_')[0]
            fm_list = eval(fm_raw)
            to_remove = True
            for a in actions:
                if fm_list[a] != a:
                    to_remove = False
            if to_remove:
                fms_to_remove.append(fm)
        for fm in fms_to_remove:
            G.pop(fm)
    te1 = time.time()
    initialization_runtime_sec += te1 - ts1

    for irk in index_queue:
        if len(G) == 1:
            break
        for key in G.keys():
            G[key][2] = observations[irk[0]]
        for i in range(irk[0]+1, irk[1]+1):
            ts2 = time.time()
            irrelevant_keys = []
            new_relevant_keys = {}
            for key_j in G.keys():
                a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
                a_gag_i = int(a_gag_i)
                a_gag_i_j = G[key_j][0](a_gag_i)

                # apply the normal and the faulty action on the reconstructed states, respectively
                simulator.set_state(G[key_j][2])
                S_gag_i, reward, done, trunc, info = simulator.step(a_gag_i)
                simulator.set_state(G[key_j][2])
                S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
                if observations[i] is not None:
                    # the case where there is an observation that can be checked
                    S_gag_i_eq_S_i = comparators[domain_name](S_gag_i, observations[i])
                    S_gag_i_j_eq_S_i = comparators[domain_name](S_gag_i_j, observations[i])
                    if S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 1: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 2: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif not S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 3: kicking                     (a_gag_i     changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        irrelevant_keys.append(key_j)
                    elif not S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 4: adding a_gag_i_j, S_gag_i_j (a_gag_i     changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i_j)
                        G[key_j][2] = S_gag_i_j
                else:
                    # the case where there is no observation to be checked - insert the normal action and state to the original key
                    if debug_print:
                        print(f'case 5: adding a_gag_i, S_gag_i     (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1][i-1] = int(a_gag_i)
                    G[key_j][2] = S_gag_i
                    if a_gag_i != a_gag_i_j:
                        # if the action was changed - create new trajectory and insert it as well
                        if debug_print:
                            print(f'case 6: adding a_gag_i_j, S_gag_i_j (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        A_j_to_fault = copy.deepcopy(G[key_j][1])
                        A_j_to_fault[i-1] = a_gag_i_j
                        k_j = key_j.split('_')[0]
                        new_relevant_keys[k_j + f'_{I[k_j]}'] = [candidate_fault_modes[k_j],  A_j_to_fault, S_gag_i_j]
                        I[k_j] = I[k_j] + 1
            # add new relevant fault modes
            for key in new_relevant_keys:
                G[key] = new_relevant_keys[key]
            # remove the irrelevant fault modes
            for key in irrelevant_keys:
                G.pop(key)
            te2 = time.time()
            diagnosis_runtime_sec += te2 - ts2

            # filter out similar trajectories (applies to taxi only)
            if domain_name == "Taxi_v3":
                FG = {}
                for key in G.keys():
                    key_raw = key.split('_')[0]
                    state = G[key][2]
                    if not fm_and_state_in_set(key_raw, state, FG):
                        FG[key] = G[key]
                G = FG

            # update the maximum size of G
            G_max_size = max(G_max_size, len(G))

            if debug_print:
                if observations[i] is not None:
                    print(f'STEP {i}/{len(observations)}: OBSERVED')
                else:
                    print(f'STEP {i}/{len(observations)}: HIDDEN')
                print(f'STEP {i}/{len(observations)}: ADDED   {len(new_relevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(new_relevant_keys.keys()))}')
                print(f'STEP {i}/{len(observations)}: KICKED  {len(irrelevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')
                print(f'STEP {i}/{len(observations)}: G         \t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(G.keys()))}\n')

            if len(G) == 1:
                if debug_print:
                    print(f"i broke at {i}")
                break

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": G_max_size
    }

    return raw_output


def SIFU6(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize maximum size of G
    G_max_size = 0

    # initialize unique ID's for each fault mode in order to represent different branchings
    I = {}
    for key_j in candidate_fault_modes:
        I[key_j] = 0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        G[key_j + f'_{I[key_j]}'] = [candidate_fault_modes[key_j], [None] * (len(observations)-1), None]
        I[key_j] = I[key_j] + 1
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    # compute index queue (the computed is of the form: [(b1,e1), (b2,e2), ..., (bm,em)]  )
    # at the same time, collect the action types to be tested
    ts1 = time.time()
    index_pairs = {}
    i = 0
    for j in range(1, len(observations)):
        if observations[j] is None:
            continue
        else:
            i_s = str(i).zfill(3)
            j_s = str(j).zfill(3)
            index_pairs[f"{i_s}_{j_s}"] = [j - i, None]
            i = j
    # compute the conflicts - that is, the index pairs that failed
    index_pairs_failed = {}
    for pair in index_pairs:
        action_types_pair = set()
        b = int(pair.split("_")[0])
        e = int(pair.split("_")[1])
        S = observations[b]
        simulator.set_state(S)
        for i in range(e - b):
            a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
            a = int(a)
            # print(f'i {b + i}: a {a}')
            action_types_pair.add(a)
            S, reward, done, trunc, info = simulator.step(a)
        if not comparators[domain_name](observations[e], S):
            index_pairs_failed[pair] = [index_pairs[pair][0], action_types_pair]
            # index_pairs[pair][1] = 'FAIL'
            # print(f'pair {pair}: FAIL\n')
        # else:
        #     index_pairs[pair][1] = '  OK'
        # print(f'pair {pair}: OK\n')
    # sort the pairs that failed according to length
    index_pairs_failed_sorted = {k: v for k, v in sorted(index_pairs_failed.items(), key=lambda item: (item[1][0], -len(item[1][1]), item[0]))}
    # filter fault modes that are not compatible with the healthy registered actions
    for pair in index_pairs_failed_sorted.keys():
        actions = index_pairs_failed_sorted[pair][1]
        fms_to_remove = []
        for fm in G.keys():
            fm_raw = fm.split('_')[0]
            fm_list = eval(fm_raw)
            to_remove = True
            for a in actions:
                if fm_list[a] != a:
                    to_remove = False
            if to_remove:
                fms_to_remove.append(fm)
        for fm in fms_to_remove:
            G.pop(fm)
    # filter unuseful failed pairs (this can be done here after we filtered the fault modes)
    index_pairs_failed_sorted_useful = {}
    pairs_unique_action_sets = []
    for pair in index_pairs_failed_sorted:
        if index_pairs_failed_sorted[pair][1] not in pairs_unique_action_sets:
            index_pairs_failed_sorted_useful[pair] = [index_pairs_failed_sorted[pair][0], index_pairs_failed_sorted[pair][1]]
            pairs_unique_action_sets.append(index_pairs_failed_sorted[pair][1])
    index_queue = [(int(item.split("_")[0]), int(item.split("_")[1])) for item in index_pairs_failed_sorted_useful.keys()]
    te1 = time.time()
    initialization_runtime_sec += te1 - ts1

    for irk in index_queue:
        if len(G) == 1:
            break
        for key in G.keys():
            G[key][2] = observations[irk[0]]
        for i in range(irk[0]+1, irk[1]+1):
            ts2 = time.time()
            irrelevant_keys = []
            new_relevant_keys = {}
            for key_j in G.keys():
                a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
                a_gag_i = int(a_gag_i)
                a_gag_i_j = G[key_j][0](a_gag_i)

                # apply the normal and the faulty action on the reconstructed states, respectively
                simulator.set_state(G[key_j][2])
                S_gag_i, reward, done, trunc, info = simulator.step(a_gag_i)
                simulator.set_state(G[key_j][2])
                S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
                if observations[i] is not None:
                    # the case where there is an observation that can be checked
                    S_gag_i_eq_S_i = comparators[domain_name](S_gag_i, observations[i])
                    S_gag_i_j_eq_S_i = comparators[domain_name](S_gag_i_j, observations[i])
                    if S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 1: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 2: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif not S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 3: kicking                     (a_gag_i     changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        irrelevant_keys.append(key_j)
                    elif not S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 4: adding a_gag_i_j, S_gag_i_j (a_gag_i     changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i_j)
                        G[key_j][2] = S_gag_i_j
                else:
                    # the case where there is no observation to be checked - insert the normal action and state to the original key
                    if debug_print:
                        print(f'case 5: adding a_gag_i, S_gag_i     (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1][i-1] = int(a_gag_i)
                    G[key_j][2] = S_gag_i
                    if a_gag_i != a_gag_i_j:
                        # if the action was changed - create new trajectory and insert it as well
                        if debug_print:
                            print(f'case 6: adding a_gag_i_j, S_gag_i_j (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        A_j_to_fault = copy.deepcopy(G[key_j][1])
                        A_j_to_fault[i-1] = a_gag_i_j
                        k_j = key_j.split('_')[0]
                        new_relevant_keys[k_j + f'_{I[k_j]}'] = [candidate_fault_modes[k_j],  A_j_to_fault, S_gag_i_j]
                        I[k_j] = I[k_j] + 1
            # add new relevant fault modes
            for key in new_relevant_keys:
                G[key] = new_relevant_keys[key]
            # remove the irrelevant fault modes
            for key in irrelevant_keys:
                G.pop(key)
            te2 = time.time()
            diagnosis_runtime_sec += te2 - ts2

            # filter out similar trajectories (applies to taxi only)
            if domain_name == "Taxi_v3":
                FG = {}
                for key in G.keys():
                    key_raw = key.split('_')[0]
                    state = G[key][2]
                    if not fm_and_state_in_set(key_raw, state, FG):
                        FG[key] = G[key]
                G = FG

            # update the maximum size of G
            G_max_size = max(G_max_size, len(G))

            if debug_print:
                if observations[i] is not None:
                    print(f'STEP {i}/{len(observations)}: OBSERVED')
                else:
                    print(f'STEP {i}/{len(observations)}: HIDDEN')
                print(f'STEP {i}/{len(observations)}: ADDED   {len(new_relevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(new_relevant_keys.keys()))}')
                print(f'STEP {i}/{len(observations)}: KICKED  {len(irrelevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')
                print(f'STEP {i}/{len(observations)}: G         \t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(G.keys()))}\n')

            if len(G) == 1:
                if debug_print:
                    print(f"i broke at {i}")
                break

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": G_max_size
    }

    return raw_output


def SIFU7(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize maximum size of G
    G_max_size = 0

    # initialize unique ID's for each fault mode in order to represent different branchings
    I = {}
    for key_j in candidate_fault_modes:
        I[key_j] = 0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        G[key_j + f'_{I[key_j]}'] = [candidate_fault_modes[key_j], [None] * (len(observations)-1), None]
        I[key_j] = I[key_j] + 1
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    # compute index queue (the computed is of the form: [(b1,e1), (b2,e2), ..., (bm,em)]  )
    # at the same time, collect the action types to be tested
    ts1 = time.time()
    index_pairs = {}
    i = 0
    for j in range(1, len(observations)):
        if observations[j] is None:
            continue
        else:
            i_s = str(i).zfill(3)
            j_s = str(j).zfill(3)
            index_pairs[f"{i_s}_{j_s}"] = [j - i, None]
            i = j
    # compute the conflicts - that is, the index pairs that failed
    index_pairs_failed = {}
    for pair in index_pairs:
        action_types_pair = set()
        b = int(pair.split("_")[0])
        e = int(pair.split("_")[1])
        S = observations[b]
        simulator.set_state(S)
        for i in range(e - b):
            a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
            a = int(a)
            # print(f'i {b + i}: a {a}')
            action_types_pair.add(a)
            S, reward, done, trunc, info = simulator.step(a)
        if not comparators[domain_name](observations[e], S):
            index_pairs_failed[pair] = [index_pairs[pair][0], action_types_pair]
            # index_pairs[pair][1] = 'FAIL'
            # print(f'pair {pair}: FAIL\n')
        # else:
        #     index_pairs[pair][1] = '  OK'
        # print(f'pair {pair}: OK\n')
    index_queue = [(int(item.split("_")[0]), int(item.split("_")[1])) for item in index_pairs_failed.keys()]
    te1 = time.time()
    initialization_runtime_sec += te1 - ts1

    for irk in index_queue:
        if len(G) == 1:
            break
        for key in G.keys():
            G[key][2] = observations[irk[0]]
        for i in range(irk[0]+1, irk[1]+1):
            ts2 = time.time()
            irrelevant_keys = []
            new_relevant_keys = {}
            for key_j in G.keys():
                a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
                a_gag_i = int(a_gag_i)
                a_gag_i_j = G[key_j][0](a_gag_i)

                # apply the normal and the faulty action on the reconstructed states, respectively
                simulator.set_state(G[key_j][2])
                S_gag_i, reward, done, trunc, info = simulator.step(a_gag_i)
                simulator.set_state(G[key_j][2])
                S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
                if observations[i] is not None:
                    # the case where there is an observation that can be checked
                    S_gag_i_eq_S_i = comparators[domain_name](S_gag_i, observations[i])
                    S_gag_i_j_eq_S_i = comparators[domain_name](S_gag_i_j, observations[i])
                    if S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 1: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 2: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif not S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 3: kicking                     (a_gag_i     changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        irrelevant_keys.append(key_j)
                    elif not S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 4: adding a_gag_i_j, S_gag_i_j (a_gag_i     changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i_j)
                        G[key_j][2] = S_gag_i_j
                else:
                    # the case where there is no observation to be checked - insert the normal action and state to the original key
                    if debug_print:
                        print(f'case 5: adding a_gag_i, S_gag_i     (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1][i-1] = int(a_gag_i)
                    G[key_j][2] = S_gag_i
                    if a_gag_i != a_gag_i_j:
                        # if the action was changed - create new trajectory and insert it as well
                        if debug_print:
                            print(f'case 6: adding a_gag_i_j, S_gag_i_j (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        A_j_to_fault = copy.deepcopy(G[key_j][1])
                        A_j_to_fault[i-1] = a_gag_i_j
                        k_j = key_j.split('_')[0]
                        new_relevant_keys[k_j + f'_{I[k_j]}'] = [candidate_fault_modes[k_j],  A_j_to_fault, S_gag_i_j]
                        I[k_j] = I[k_j] + 1
            # add new relevant fault modes
            for key in new_relevant_keys:
                G[key] = new_relevant_keys[key]
            # remove the irrelevant fault modes
            for key in irrelevant_keys:
                G.pop(key)
            te2 = time.time()
            diagnosis_runtime_sec += te2 - ts2

            # filter out similar trajectories (applies to taxi only)
            if domain_name == "Taxi_v3":
                FG = {}
                for key in G.keys():
                    key_raw = key.split('_')[0]
                    state = G[key][2]
                    if not fm_and_state_in_set(key_raw, state, FG):
                        FG[key] = G[key]
                G = FG

            # update the maximum size of G
            G_max_size = max(G_max_size, len(G))

            if debug_print:
                if observations[i] is not None:
                    print(f'STEP {i}/{len(observations)}: OBSERVED')
                else:
                    print(f'STEP {i}/{len(observations)}: HIDDEN')
                print(f'STEP {i}/{len(observations)}: ADDED   {len(new_relevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(new_relevant_keys.keys()))}')
                print(f'STEP {i}/{len(observations)}: KICKED  {len(irrelevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')
                print(f'STEP {i}/{len(observations)}: G         \t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(G.keys()))}\n')

            if len(G) == 1:
                if debug_print:
                    print(f"i broke at {i}")
                break

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": G_max_size
    }

    return raw_output


def SIFU8(debug_print, render_mode, instance_seed, ml_model_name, domain_name, observations, candidate_fault_modes):
    # load trained model as policy
    models_dir = f"environments/{domain_name}/models/{ml_model_name}"
    model_path = f"{models_dir}/{domain_name}__{ml_model_name}.zip"
    policy = models[ml_model_name].load(model_path)

    # load the environment as simulator
    simulator = wrappers[domain_name](gym.make(domain_name.replace('_', '-'), render_mode=render_mode))
    initial_obs, _ = simulator.reset(seed=instance_seed * SEED_BLOCK)  # trajectory block base
    S_0 = initial_obs  # use the seeded reset's start (no second, unseeded reset)
    assert comparators[domain_name](observations[0], S_0)

    # initialize time counting
    initialization_runtime_sec = 0.0
    diagnosis_runtime_sec = 0.0

    # initialize maximum size of G
    G_max_size = 0

    # initialize unique ID's for each fault mode in order to represent different branchings
    I = {}
    for key_j in candidate_fault_modes:
        I[key_j] = 0

    # initialize G
    ts0 = time.time()
    G = {}
    for key_j in candidate_fault_modes:
        G[key_j + f'_{I[key_j]}'] = [candidate_fault_modes[key_j], [None] * (len(observations)-1), None]
        I[key_j] = I[key_j] + 1
    te0 = time.time()
    initialization_runtime_sec += te0 - ts0

    # compute index queue (the computed is of the form: [(b1,e1), (b2,e2), ..., (bm,em)]  )
    # at the same time, collect the action types to be tested
    ts1 = time.time()
    index_pairs = {}
    i = 0
    for j in range(1, len(observations)):
        if observations[j] is None:
            continue
        else:
            i_s = str(i).zfill(3)
            j_s = str(j).zfill(3)
            index_pairs[f"{i_s}_{j_s}"] = [j - i, None]
            i = j
    # compute the conflicts - that is, the index pairs that failed
    index_pairs_failed = {}
    for pair in index_pairs:
        action_types_pair = set()
        b = int(pair.split("_")[0])
        e = int(pair.split("_")[1])
        S = observations[b]
        simulator.set_state(S)
        for i in range(e - b):
            a, _ = policy.predict(refiners[domain_name](S), deterministic=DETERMINISTIC)
            a = int(a)
            # print(f'i {b + i}: a {a}')
            action_types_pair.add(a)
            S, reward, done, trunc, info = simulator.step(a)
        if not comparators[domain_name](observations[e], S):
            index_pairs_failed[pair] = [index_pairs[pair][0], action_types_pair]
            # index_pairs[pair][1] = 'FAIL'
            # print(f'pair {pair}: FAIL\n')
        # else:
        #     index_pairs[pair][1] = '  OK'
        # print(f'pair {pair}: OK\n')
    index_queue = [(int(item.split("_")[0]), int(item.split("_")[1])) for item in index_pairs_failed.keys()]
    # filter fault modes that are not compatible with the healthy registered actions
    for pair in index_pairs_failed.keys():
        actions = index_pairs_failed[pair][1]
        fms_to_remove = []
        for fm in G.keys():
            fm_raw = fm.split('_')[0]
            fm_list = eval(fm_raw)
            to_remove = True
            for a in actions:
                if fm_list[a] != a:
                    to_remove = False
            if to_remove:
                fms_to_remove.append(fm)
        for fm in fms_to_remove:
            G.pop(fm)
    te1 = time.time()
    initialization_runtime_sec += te1 - ts1

    for irk in index_queue:
        if len(G) == 1:
            break
        for key in G.keys():
            G[key][2] = observations[irk[0]]
        for i in range(irk[0]+1, irk[1]+1):
            ts2 = time.time()
            irrelevant_keys = []
            new_relevant_keys = {}
            for key_j in G.keys():
                a_gag_i, _ = policy.predict(refiners[domain_name](G[key_j][2]), deterministic=DETERMINISTIC)
                a_gag_i = int(a_gag_i)
                a_gag_i_j = G[key_j][0](a_gag_i)

                # apply the normal and the faulty action on the reconstructed states, respectively
                simulator.set_state(G[key_j][2])
                S_gag_i, reward, done, trunc, info = simulator.step(a_gag_i)
                simulator.set_state(G[key_j][2])
                S_gag_i_j, reward, done, trunc, info = simulator.step(a_gag_i_j)
                if observations[i] is not None:
                    # the case where there is an observation that can be checked
                    S_gag_i_eq_S_i = comparators[domain_name](S_gag_i, observations[i])
                    S_gag_i_j_eq_S_i = comparators[domain_name](S_gag_i_j, observations[i])
                    if S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 1: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i not changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 2: adding a_gag_i, S_gag_i     (a_gag_i not changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i)
                        G[key_j][2] = S_gag_i
                    elif not S_gag_i_eq_S_i and not S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j cannot change a_gag_i
                        if debug_print:
                            print(f'case 3: kicking                     (a_gag_i     changed, f_j cannot change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        irrelevant_keys.append(key_j)
                    elif not S_gag_i_eq_S_i and S_gag_i_j_eq_S_i:
                        # a_gag_i     changed, f_j can    change a_gag_i
                        if debug_print:
                            print(f'case 4: adding a_gag_i_j, S_gag_i_j (a_gag_i     changed, f_j can    change a_gag_i) (a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        G[key_j][1][i-1] = int(a_gag_i_j)
                        G[key_j][2] = S_gag_i_j
                else:
                    # the case where there is no observation to be checked - insert the normal action and state to the original key
                    if debug_print:
                        print(f'case 5: adding a_gag_i, S_gag_i     (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                    G[key_j][1][i-1] = int(a_gag_i)
                    G[key_j][2] = S_gag_i
                    if a_gag_i != a_gag_i_j:
                        # if the action was changed - create new trajectory and insert it as well
                        if debug_print:
                            print(f'case 6: adding a_gag_i_j, S_gag_i_j (no observation, a_gag_i: {a_gag_i}, a_gag_i_j: {a_gag_i_j}) [fault model: {key_j}]')
                        A_j_to_fault = copy.deepcopy(G[key_j][1])
                        A_j_to_fault[i-1] = a_gag_i_j
                        k_j = key_j.split('_')[0]
                        new_relevant_keys[k_j + f'_{I[k_j]}'] = [candidate_fault_modes[k_j],  A_j_to_fault, S_gag_i_j]
                        I[k_j] = I[k_j] + 1
            # add new relevant fault modes
            for key in new_relevant_keys:
                G[key] = new_relevant_keys[key]
            # remove the irrelevant fault modes
            for key in irrelevant_keys:
                G.pop(key)
            te2 = time.time()
            diagnosis_runtime_sec += te2 - ts2

            # filter out similar trajectories (applies to taxi only)
            if domain_name == "Taxi_v3":
                FG = {}
                for key in G.keys():
                    key_raw = key.split('_')[0]
                    state = G[key][2]
                    if not fm_and_state_in_set(key_raw, state, FG):
                        FG[key] = G[key]
                G = FG

            # update the maximum size of G
            G_max_size = max(G_max_size, len(G))

            if debug_print:
                if observations[i] is not None:
                    print(f'STEP {i}/{len(observations)}: OBSERVED')
                else:
                    print(f'STEP {i}/{len(observations)}: HIDDEN')
                print(f'STEP {i}/{len(observations)}: ADDED   {len(new_relevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(new_relevant_keys.keys()))}')
                print(f'STEP {i}/{len(observations)}: KICKED  {len(irrelevant_keys)}\t ({len(G)}) at time {diagnosis_runtime_sec}: {str(irrelevant_keys)}')
                print(f'STEP {i}/{len(observations)}: G         \t ({len(G)}) at time {diagnosis_runtime_sec}: {str(list(G.keys()))}\n')

            if len(G) == 1:
                if debug_print:
                    print(f"i broke at {i}")
                break

    # finilizing the runtime in ms
    initialization_runtime_ms = initialization_runtime_sec * 1000
    diagnosis_runtime_ms = diagnosis_runtime_sec * 1000

    raw_output = {
        "diagnoses": G,
        "init_rt_sec": initialization_runtime_sec,
        "init_rt_ms": initialization_runtime_ms,
        "diag_rt_sec": diagnosis_runtime_sec,
        "diag_rt_ms": diagnosis_runtime_ms,
        "totl_rt_sec": initialization_runtime_sec + diagnosis_runtime_sec,
        "totl_rt_ms": initialization_runtime_ms + diagnosis_runtime_ms,
        "G_max_size": G_max_size
    }

    return raw_output


diagnosers = {
    # new fault models
    "W": W,
    "SN": SN,
    "SIF": SIF,
    "SIFU": SIFU,
    "SIFU2": SIFU2,
    "SIFU3": SIFU3,
    "SIFU4": SIFU4,
    "SIFU5": SIFU5,
    "SIFU6": SIFU6,
    "SIFU7": SIFU7,
    "SIFU8": SIFU8
}
