import math
import os as _os
import random
import sys as _sys
from datetime import datetime, timedelta

# hard_taxi_data lives under experiments_scripts/ — put it on sys.path so the import below resolves.
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "experiments_scripts"))

import h_rl_models
from frozen_lake_benchmark import load_pairs_from_json, print_map_and_policy
from h_consts import SEED_BLOCK
from h_fault_model_generator import FaultModelGeneratorDiscrete
from h_wrappers import DOMAIN_KWARGS
from hard_taxi_data import benchmark_seeds, get_instance
from hard_taxi_benchmark_v2 import build_benchmark
from p_diagnosers import diagnosers
from p_executor import execute_manual
from p_pipeline import run_SIF_single_experiment, run_SN_single_experiment, run_W_single_experiment, \
    run_SIFU_single_experiment, run_SIFU2_single_experiment, run_SIFU3_single_experiment, run_SIFU4_single_experiment, \
    run_SIFU5_single_experiment, run_SIFU6_single_experiment, run_SIFU7_single_experiment, run_SIFU8_single_experiment, \
    separate_trajectory, calculate_largest_hidden_gap, mask_states, rank_diagnoses_WFM, rank_diagnoses_SFM, \
    prepare_record, write_records_to_excel, exper_100_write_records_to_excel, run_NON_DETERMINSTIC_single_experiment_FO, \
    exper_write_records_to_excel_ind, run_NON_DETERMINSTIC_single_experiment_PO, domain_results_dir


# =================================================================================================
# ============================================ manual =============================================
# =================================================================================================
def single_experiment_manual():
    domain_name = "CartPole_v1"
    ml_model_name = "PPO"  # "PPO", "DQN"
    render_mode = "rgb_array"  # "human", "rgb_array"
    debug_print = False
    execution_fault_mode_name = "[0,0]"
    instance_seed = 6
    fault_probability = 0.4
    percent_visible_states = 30

    # ###########################
    faulty_actions_indices = [7, 20, 21, 23, 25, 27, 31, 32, 36, 39, 40, 41]
    execution_length = 40
    observation_mask = [0, 4, 6, 7, 9, 10, 15, 17, 32, 33, 37, 39, 40]
    diagnoser_name = "SIFU3"
    candidate_fault_modes_names = [
        '[0,0]',
        '[1,0]'
    ]
    # ###########################

    fault_mode_generator = FaultModelGeneratorDiscrete()
    trajectory_execution, faulty_actions_indices = execute_manual(domain_name,
                                                                  debug_print,
                                                                  execution_fault_mode_name,
                                                                  instance_seed,
                                                                  fault_probability,
                                                                  render_mode,
                                                                  ml_model_name,
                                                                  fault_mode_generator,
                                                                  execution_length,
                                                                  faulty_actions_indices)
    registered_actions, observations = separate_trajectory(trajectory_execution)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    masked_observations = mask_states(observations, observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    candidate_fault_modes = {}
    for fmn in candidate_fault_modes_names:
        fm = fault_mode_generator.generate_fault_model(fmn)
        candidate_fault_modes[fmn] = fm

    diagnoser = diagnosers[diagnoser_name]

    raw_output = diagnoser(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    if diagnoser_name == "W":
        output = rank_diagnoses_WFM(raw_output, registered_actions, debug_print)
    else:
        output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    records = []
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, candidate_fault_modes_names, len(candidate_fault_modes_names),
                            render_mode, ml_model_name, execution_length, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, diagnoser_name, longest_hidden_state_sequence)
    records.append(record)
    write_records_to_excel(records, f"single_experiment_manual_{domain_name.split('_')[0]}_{diagnoser_name}")

    print(f'duration in ms: {raw_output["diag_rt_ms"]}')




# =================================================================================================
# ========================================== LunerLander ==========================================
# =================================================================================================
def single_experiment_LunarLander_W():
    # changable test settings - weak fault model (W)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "LunarLander_v2"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = []
        num_candidate_fault_modes = 0
        diagnosis_runtime_ms = run_W_single_experiment(domain_name=domain_name,
                                                       ml_model_name=ml_model_name,
                                                       render_mode=render_mode,
                                                       max_exec_len=max_exec_len,
                                                       debug_print=debug_print,
                                                       execution_fault_mode_name=execution_fault_mode_name,
                                                       instance_seed=instance_seed,
                                                       fault_probability=fault_probability,
                                                       percent_visible_states=percent_visible_states,
                                                       possible_fault_mode_names=possible_fault_mode_names,
                                                       num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_LunarLander_SN():
    # changable test settings - strong fault model non-intermittent faults (SN)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "LunarLander_v2"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3]",  # shutting down jets
            "[0,1,0,3]",
            "[0,1,2,0]",
            "[0,0,0,3]",
            "[0,0,2,0]",
            "[0,1,0,0]",
            "[0,0,0,0]",
            "[0,3,2,1]",  # swapping jets
            "[0,2,1,3]",
            "[0,1,3,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SN_single_experiment(domain_name=domain_name,
                                                        ml_model_name=ml_model_name,
                                                        render_mode=render_mode,
                                                        max_exec_len=max_exec_len,
                                                        debug_print=debug_print,
                                                        execution_fault_mode_name=execution_fault_mode_name,
                                                        instance_seed=instance_seed,
                                                        fault_probability=fault_probability,
                                                        percent_visible_states=percent_visible_states,
                                                        possible_fault_mode_names=possible_fault_mode_names,
                                                        num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_LunarLander_SIF():
    # changable test settings - strong fault model intermittent faults (SIF)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "LunarLander_v2"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3]",  # shutting down jets
            "[0,1,0,3]",
            "[0,1,2,0]",
            "[0,0,0,3]",
            "[0,0,2,0]",
            "[0,1,0,0]",
            "[0,0,0,0]",
            "[0,3,2,1]",  # swapping jets
            "[0,2,1,3]",
            "[0,1,3,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIF_single_experiment(domain_name=domain_name,
                                                         ml_model_name=ml_model_name,
                                                         render_mode=render_mode,
                                                         max_exec_len=max_exec_len,
                                                         debug_print=debug_print,
                                                         execution_fault_mode_name=execution_fault_mode_name,
                                                         instance_seed=instance_seed,
                                                         fault_probability=fault_probability,
                                                         percent_visible_states=percent_visible_states,
                                                         possible_fault_mode_names=possible_fault_mode_names,
                                                         num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


# =================================================================================================
# ============================================ Acrobot ============================================
# =================================================================================================
def single_experiment_Acrobot_W():
    # changable test settings - weak fault model (W)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = []
        num_candidate_fault_modes = 0
        diagnosis_runtime_ms = run_W_single_experiment(domain_name=domain_name,
                                                       ml_model_name=ml_model_name,
                                                       render_mode=render_mode,
                                                       max_exec_len=max_exec_len,
                                                       debug_print=debug_print,
                                                       execution_fault_mode_name=execution_fault_mode_name,
                                                       instance_seed=instance_seed,
                                                       fault_probability=fault_probability,
                                                       percent_visible_states=percent_visible_states,
                                                       possible_fault_mode_names=possible_fault_mode_names,
                                                       num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Acrobot_SN():
    # changable test settings - strong fault model non-intermittent faults (SN)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SN_single_experiment(domain_name=domain_name,
                                                        ml_model_name=ml_model_name,
                                                        render_mode=render_mode,
                                                        max_exec_len=max_exec_len,
                                                        debug_print=debug_print,
                                                        execution_fault_mode_name=execution_fault_mode_name,
                                                        instance_seed=instance_seed,
                                                        fault_probability=fault_probability,
                                                        percent_visible_states=percent_visible_states,
                                                        possible_fault_mode_names=possible_fault_mode_names,
                                                        num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')

import math
import numpy as np
import matplotlib.pyplot as plt

def _extract_T_and_rank(records):
    """Return list of (T_steps, rank) for valid records."""
    out = []
    for r in records:
        rank = r.get("real_fault_rank", None)
        obs_len = r.get("observations_len", None)
        if rank is None or obs_len is None:
            continue
        T = int(obs_len) - 1  # steps
        if T <= 0:
            continue
        out.append((T, float(rank)))
    return out

def plot_sorted_lengths_running_avg(records, window=None, title="Rank vs trajectory length (sorted)"):
    """
    Plot 1 (your idea):
      - sort experiments by trajectory length
      - scatter (T, rank)
      - running average line:
          * cumulative mean if window=None
          * rolling mean with given window otherwise
    """

    data = _extract_T_and_rank(records)
    if not data:
        raise ValueError("No valid (observations_len, real_fault_rank) pairs found.")

    data.sort(key=lambda x: x[0])
    T = np.array([t for t, _ in data], dtype=float)
    R = np.array([r for _, r in data], dtype=float)

    plt.figure()
    plt.scatter(T, R, s=18)

    if window is None:
        # cumulative average
        running_avg = np.cumsum(R) / np.arange(1, len(R) + 1)
        plt.plot(T, running_avg)
        plt.legend(["running avg (cumulative)", "points"])
    else:
        # rolling average (centered)
        w = int(window)
        if w < 2:
            raise ValueError("window must be >= 2")
        kernel = np.ones(w) / w
        rolling = np.convolve(R, kernel, mode="valid")
        T_mid = T[w-1:]  # align to end (simple alignment)
        plt.plot(T_mid, rolling)
        plt.legend([f"running avg (window={w})", "points"])

    plt.xlabel("Trajectory length (steps)")
    plt.ylabel("Real fault rank (lower is better)")
    plt.title(title)
    plt.grid(True)

def plot_binned_avg_rank(records, bin_size=20, max_steps=200, title="Average rank vs trajectory length (binned)", show_errorbars=True):
    """
    Plot 2:
      - bin by trajectory length
      - average rank in each bin
      - optionally show std error bars and counts
    """
    data = _extract_T_and_rank(records)
    if not data:
        raise ValueError("No valid (observations_len, real_fault_rank) pairs found.")

    bins = list(range(0, max_steps + bin_size, bin_size))
    xs, ys, errs, ns = [], [], [], []

    for b0, b1 in zip(bins[:-1], bins[1:]):
        ranks = [rank for (t, rank) in data if b0 <= t < b1]
        if not ranks:
            continue
        ranks = np.array(ranks, dtype=float)
        xs.append((b0 + b1) / 2.0)
        ys.append(float(np.mean(ranks)))
        ns.append(int(len(ranks)))

        if show_errorbars:
            # standard error of the mean (SEM)
            sem = float(np.std(ranks, ddof=1) / math.sqrt(len(ranks))) if len(ranks) > 1 else 0.0
            errs.append(sem)

    plt.figure()
    if show_errorbars:
        plt.errorbar(xs, ys, yerr=errs, fmt="o-")
    else:
        plt.plot(xs, ys, "o-")

    plt.xlabel("Trajectory length bin center (steps)")
    plt.ylabel("Average real fault rank (lower is better)")
    plt.title(title)
    plt.grid(True)

    # optional: annotate counts above points
    for x, y, n in zip(xs, ys, ns):
        plt.annotate(str(n), (x, y), textcoords="offset points", xytext=(0, 6), ha="center")


import matplotlib.pyplot as plt

def plot_rank_vs_fault_occurrences_scatter(records, title="Rank vs fault occurrences (scatter)"):
    xs, ys = [], []
    for r in records:
        x = r.get("faulty_actions_indices_len", None)
        y = r.get("real_fault_rank", None)
        if x is None or y is None:
            continue
        xs.append(int(x))
        ys.append(float(y))

    plt.figure()
    plt.scatter(xs, ys, s=20)
    plt.xlabel("Fault occurrences (trigger count)")
    plt.ylabel("Real fault rank (lower is better)")
    plt.title(title)
    plt.grid(True)

import numpy as np
import matplotlib.pyplot as plt

def plot_avg_rank_vs_fault_rate(records, title="Average rank vs fault rate"):
    # collect ranks per fault rate
    rates_to_ranks = {}
    for r in records:
        rate = r.get("real_fault_prob", None)
        rank = r.get("real_fault_rank", None)
        if rate is None or rank is None:
            continue
        rates_to_ranks.setdefault(float(rate), []).append(float(rank))

    rates = sorted(rates_to_ranks.keys())
    avg_rank = [float(np.mean(rates_to_ranks[rt])) for rt in rates]
    counts = [len(rates_to_ranks[rt]) for rt in rates]

    plt.figure()
    plt.plot(rates, avg_rank, "o-")
    plt.xlabel("Fault rate (real_fault_prob)")
    plt.ylabel("Average real fault rank (lower is better)")
    plt.title(title)
    plt.grid(True)

    # annotate sample sizes
    for x, y, n in zip(rates, avg_rank, counts):
        plt.annotate(str(n), (x, y), textcoords="offset points", xytext=(0, 6), ha="center")

import numpy as np
import matplotlib.pyplot as plt
import math


def plot_rank_vs_visibility_rate(records, title="Rank vs visibility rate"):
    xs, ys = [], []

    for r in records:
        x = r.get("percent_visible_states", None)
        y = r.get("real_fault_rank", None)
        if x is None or y is None:
            continue
        xs.append(float(x))
        ys.append(float(y))

    if not xs:
        raise ValueError("No valid data for percent_visible_states vs real_fault_rank.")

    plt.figure()
    plt.scatter(xs, ys, s=20)
    plt.xlabel("Visibility rate (%)")
    plt.ylabel("Real fault rank (lower is better)")
    plt.title(title)
    plt.grid(True)

def plot_avg_rank_vs_visibility_rate(records, title="Average rank vs visibility rate"):
    vis_to_ranks = {}

    for r in records:
        vis = r.get("percent_visible_states", None)
        rank = r.get("real_fault_rank", None)
        if vis is None or rank is None:
            continue
        vis = float(vis)
        vis_to_ranks.setdefault(vis, []).append(float(rank))

    if not vis_to_ranks:
        raise ValueError("No valid data for percent_visible_states vs real_fault_rank.")

    xs = sorted(vis_to_ranks.keys())
    ys = [float(np.mean(vis_to_ranks[x])) for x in xs]
    counts = [len(vis_to_ranks[x]) for x in xs]

    plt.figure()
    plt.plot(xs, ys, "o-")
    plt.xticks(xs)
    plt.xlabel("Visibility rate (%)")
    plt.ylabel("Average real fault rank (lower is better)")
    plt.title(title)
    plt.grid(True)

    for x, y, n in zip(xs, ys, counts):
        plt.annotate(str(n), (x, y), textcoords="offset points", xytext=(0, 6), ha="center")


def plot_avg_time_vs_visibility_rate(records, title="Average diagnosis time vs visibility rate"):
    vis_to_times = {}

    for r in records:
        vis = r.get("percent_visible_states", None)
        t = r.get("diagnosis_time_sec", None)
        if vis is None or t is None:
            continue
        vis = float(vis)
        vis_to_times.setdefault(vis, []).append(float(t))

    if not vis_to_times:
        raise ValueError("No valid data for percent_visible_states vs diagnosis_time_sec.")

    xs = sorted(vis_to_times.keys())
    ys = [float(np.mean(vis_to_times[x])) for x in xs]
    counts = [len(vis_to_times[x]) for x in xs]

    plt.figure()
    plt.plot(xs, ys, "o-")
    plt.xticks(xs)
    plt.xlabel("Visibility rate (%)")
    plt.ylabel("Average diagnosis time (sec)")
    plt.title(title)
    plt.grid(True)

    for x, y, n in zip(xs, ys, counts):
        plt.annotate(str(n), (x, y), textcoords="offset points", xytext=(0, 6), ha="center")

def plot_rank_vs_num_observed_states(records, title="Rank vs number of observed states"):
    xs, ys = [], []

    for r in records:
        x = r.get("num_observed_states", None)
        y = r.get("real_fault_rank", None)
        if x is None or y is None:
            continue
        xs.append(int(x))
        ys.append(float(y))

    if not xs:
        raise ValueError("No valid data for num_observed_states vs real_fault_rank.")

    plt.figure()
    plt.scatter(xs, ys, s=20)
    plt.xlabel("Number of observed states")
    plt.ylabel("Real fault rank (lower is better)")
    plt.title(title)
    plt.grid(True)

def plot_rank_vs_largest_gap(records, title="Rank vs largest hidden gap"):
    xs, ys = [], []

    for r in records:
        x = r.get("largest_gap", None)
        y = r.get("real_fault_rank", None)
        if x is None or y is None:
            continue
        xs.append(int(x))          # ensure integer
        ys.append(float(y))

    if not xs:
        raise ValueError("No valid data for largest_gap vs real_fault_rank.")

    plt.figure()
    plt.scatter(xs, ys, s=20)

    # force integer ticks on x-axis
    min_x, max_x = min(xs), max(xs)
    plt.xticks(range(min_x, max_x + 1))

    plt.xlabel("Largest hidden gap")
    plt.ylabel("Real fault rank (lower is better)")
    plt.title(title)
    plt.grid(True)

def save_all_plots(prefix="rank_plots"):
    for i, fig_num in enumerate(plt.get_fignums(), start=1):
        fig = plt.figure(fig_num)
        fig.savefig(f"{prefix}_{i}.png", dpi=200, bbox_inches="tight")

# ---- Example usage ----
# records = ... (your list of dicts)

# Plot 1: sorted lengths + cumulative average
# plot_sorted_lengths_running_avg(records, window=None)

# Plot 1 alternative: sorted lengths + rolling avg window=30
# plot_sorted_lengths_running_avg(records, window=30)

# Plot 2: binned (bin size 20)
# plot_binned_avg_rank(records, bin_size=20, max_steps=200, show_errorbars=True)

# plt.show()
# save_all_plots("frozenlake_rank")


def multiple_experiment_FrozenLake_NON_DETERMINSTIC_FO():

    global HARD_CODED_POLICY
    loaded = load_pairs_from_json("frozenlake_maps_8x8_slippery.json")
    diagnosis_runtimes_ms = []
    records = []
    NUM_TRIES = 49

    for i in range(NUM_TRIES):

        map_desc, hardcoded_policy = loaded[i]
        DOMAIN_KWARGS["FrozenLake_v1"]["desc"] = map_desc
        DOMAIN_KWARGS["FrozenLake_v1"]["is_slippery"] = True
        h_rl_models.HARD_CODED_POLICY = hardcoded_policy
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')

        domain_name = "FrozenLake_v1"
        ml_model_name = "PPO"                               # "PPO", "DQN"
        render_mode = "rgb_array"                           # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False

        instance_seed = 10+i
        num_candidate_fault_modes = 10

        rng = random.Random(instance_seed)
        percent_visible_states = 100
        possible_fault_mode_names = [
                "[0,0,2,3]",
                "[0,3,2,3]",
                "[0,1,0,3]",
                "[0,1,3,3]",
                "[0,2,2,3]",

                "[0,3,0,3]",
                "[0,3,3,3]",
                "[0,0,0,3]",
                "[0,0,3,3]",
                "[0,2,1,3]",

                "[0,0,0,0]",
                "[1,1,1,1]",
                "[2,2,2,2]",
                "[3,3,3,3]"
              ]

        execution_fault_mode_name = rng.choice(possible_fault_mode_names)

        # 1.0 mean Non-intermittent fault - faults always occur
        fault_rate_list = [0.5, 0.8]
        for fault_rate in fault_rate_list:
            output = run_NON_DETERMINSTIC_single_experiment_FO( domain_name=domain_name,
                                                             ml_model_name=ml_model_name,
                                                             render_mode=render_mode,
                                                             max_exec_len=max_exec_len,
                                                             debug_print=debug_print,
                                                             execution_fault_mode_name=execution_fault_mode_name,
                                                             instance_seed=instance_seed * SEED_BLOCK,  # pass the block base; run_FO derives all offsets
                                                             fault_probability=fault_rate,
                                                             percent_visible_states=percent_visible_states,
                                                             possible_fault_mode_names=possible_fault_mode_names,
                                                             num_candidate_fault_modes=num_candidate_fault_modes)
            if not output:
                continue

            output["experiment_num"] = i + 1
            output["real_fault_prob"] = fault_rate
            output["map_desc"] = map_desc
            output["hardcoded_policy"] = hardcoded_policy
            output["domain_name"] = domain_name

            records.append(output)

        """
            output["sorted_faults"] = sorted_faults
            output["sorted_faults_with_exp_val"] = sorted_faults_geo
            output["observations"] = observations
            output["observations_len"] = len(observations)
            output["extra_output"] = extra_output
            output["execution_fault_in_top1"] = execution_fault_in_top1
            output["execution_fault_in_top2"] = execution_fault_in_top2
            output["execution_fault_in_top3"] = execution_fault_in_top3
            output["faulty_actions_indices"] = faulty_actions_indices
            output["faulty_actions_indices_len"] = len(faulty_actions_indices)
            output["faulty_actions_indices_not_zero"] = bool(len(faulty_actions_indices) > 0)
        """
    exper_write_records_to_excel_ind(records, "frozen_lake_non_deterministic")


    plot_sorted_lengths_running_avg(records, window=None)
    plot_binned_avg_rank(records, bin_size=20, max_steps=200, show_errorbars=True)
    plot_rank_vs_fault_occurrences_scatter(records)
    plot_avg_rank_vs_fault_rate(records)

    save_all_plots("frozenlake_rank")
    plt.show()

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))



def plot_avg_gap_time_vs_visibility_rate(records, title="Average gap time vs visibility rate"):
    vis_to_times = {}

    for r in records:
        vis = r.get("percent_visible_states", None)
        t = r.get("avg_gap_time", None)
        if vis is None or t is None:
            continue
        vis = float(vis)
        vis_to_times.setdefault(vis, []).append(float(t))

    if not vis_to_times:
        raise ValueError("No valid data for percent_visible_states vs avg_gap_time.")

    xs = sorted(vis_to_times.keys())
    ys = [float(np.mean(vis_to_times[x])) for x in xs]
    counts = [len(vis_to_times[x]) for x in xs]

    plt.figure()
    plt.plot(xs, ys, "o-")
    plt.xticks(xs)
    plt.xlabel("Visibility rate (%)")
    plt.ylabel("Average time per gap (sec)")
    plt.title(title)
    plt.grid(True)

    for x, y, n in zip(xs, ys, counts):
        plt.annotate(str(n), (x, y), textcoords="offset points", xytext=(0, 6), ha="center")

def plot_num_gaps_vs_visibility_rate(records, title="Number of gaps vs visibility rate"):
    vis_to_num_gaps = {}

    for r in records:
        vis = r.get("percent_visible_states", None)
        num_gaps = r.get("num_gaps", None)
        if vis is None or num_gaps is None:
            continue
        vis = float(vis)
        vis_to_num_gaps.setdefault(vis, []).append(float(num_gaps))

    if not vis_to_num_gaps:
        raise ValueError("No valid data for percent_visible_states vs num_gaps.")

    xs = sorted(vis_to_num_gaps.keys())
    ys = [float(np.mean(vis_to_num_gaps[x])) for x in xs]
    counts = [len(vis_to_num_gaps[x]) for x in xs]

    plt.figure()
    plt.plot(xs, ys, "o-")
    plt.xticks(xs)
    plt.xlabel("Visibility rate (%)")
    plt.ylabel("Average number of gaps")
    plt.title(title)
    plt.grid(True)

    for x, y, n in zip(xs, ys, counts):
        plt.annotate(str(n), (x, y), textcoords="offset points", xytext=(0, 6), ha="center")

def multiple_experiment_FrozenLake_NON_DETERMINSTIC_PO(epsilon=0.03, unknown_fault_rate=False, maps_num=49, run_folder=None):

    global HARD_CODED_POLICY
    loaded = load_pairs_from_json("frozenlake_maps_8x8_slippery.json")
    diagnosis_runtimes_ms = []
    records = []

    if unknown_fault_rate:
        fault_rate_candidates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        fault_rate_candidates = [0.1, 0.3, 0.5, 0.7, 0.8]
    else:
        fault_rate_candidates = None



    NUM_MAPS = maps_num

    msg = (
        f"Running PO diagnosis | "
        f"epsilon={epsilon} | "
        f"unknown_fault_rate={unknown_fault_rate} | "
        f"num_maps={NUM_MAPS}"
    )

    if fault_rate_candidates is not None:
        msg += f" | fault_rate_candidates={fault_rate_candidates}"

    print(msg+ "\n\n")

    for i in range(NUM_MAPS):

        map_desc, hardcoded_policy = loaded[i]
        DOMAIN_KWARGS["FrozenLake_v1"]["desc"] = map_desc
        DOMAIN_KWARGS["FrozenLake_v1"]["is_slippery"] = True
        h_rl_models.HARD_CODED_POLICY = hardcoded_policy
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'================================= {dt_string}: MAP {i+1}/{NUM_MAPS} START =================================')

        domain_name = "FrozenLake_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = True

        instance_seed = 10+i
        num_candidate_fault_modes = 10

        rng = random.Random(instance_seed)
        possible_fault_mode_names = [
                "[0,0,2,3]",
                "[0,3,2,3]",
                "[0,1,0,3]",
                "[0,1,3,3]",
                "[0,2,2,3]",

                "[0,3,0,3]",
                "[0,3,3,3]",
                "[0,0,0,3]",
                "[0,0,3,3]",
                "[0,2,1,3]",

                "[0,0,0,0]",
                "[1,1,1,1]",
                "[2,2,2,2]",
                "[3,3,3,3]"
              ]

        execution_fault_mode_name = rng.choice(possible_fault_mode_names)

        # 1.0 mean Non-intermittent fault - faults always occur
        fault_rate_list = [0.5, 0.8]
        percent_visible_states_list = [20, 40, 60, 80, 100]

        for percent_visible_states in percent_visible_states_list:
            for fault_rate in fault_rate_list:

                print(f'======================= START SINGLE EXPERIMENT MAP {i + 1}/{NUM_MAPS} with FR={fault_rate}, VR={percent_visible_states} =======================')

                output = run_NON_DETERMINSTIC_single_experiment_PO( domain_name=domain_name,
                                                                 ml_model_name=ml_model_name,
                                                                 render_mode=render_mode,
                                                                 max_exec_len=max_exec_len,
                                                                 debug_print=debug_print,
                                                                 execution_fault_mode_name=execution_fault_mode_name,
                                                                 instance_seed=instance_seed * SEED_BLOCK,  # pass the block base; run_PO derives all offsets
                                                                 fault_probability=fault_rate,
                                                                 percent_visible_states=percent_visible_states,
                                                                 possible_fault_mode_names=possible_fault_mode_names,
                                                                 num_candidate_fault_modes=num_candidate_fault_modes,
                                                                 epsilon = epsilon,
                                                                 unknown_fault_rate=unknown_fault_rate,
                                                                 fault_rate_candidates=fault_rate_candidates)
                if not output:
                    continue

                output["epsilon"] = epsilon
                output["experiment_num"] = i + 1
                output["real_fault_prob"] = fault_rate
                output["map_desc"] = map_desc
                output["hardcoded_policy"] = hardcoded_policy
                output["domain_name"] = domain_name

                records.append(output)


                print(f'=========================== END SINGLE EXPERIMENT MAP {i + 1}/{NUM_MAPS} with FR={fault_rate}, VR{percent_visible_states} ===========================')

        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'======================================= {dt_string}: MAP {i+1}/{NUM_MAPS} END =======================================')


    from datetime import timedelta

    total_diagnosis_time_sec = sum(
        r["diagnosis_time_sec"]
        for r in records
    )

    avg_diagnosis_time_sec = (
            total_diagnosis_time_sec / len(records)
    )

    print(f"\nNumber of diagnosis runs: {len(records)}")

    # timedelta prints 5:42:17 -> 5h, 42 min, 17 sec
    print(
        f"Total diagnosis time: "
        f"{timedelta(seconds=int(total_diagnosis_time_sec))} "
        f"({total_diagnosis_time_sec:.2f} sec)"
    )

    print(
        f"Average diagnosis time: "
        f"{timedelta(seconds=int(avg_diagnosis_time_sec))} "
        f"({avg_diagnosis_time_sec:.2f} sec)"
    )

    file_suffix = str(epsilon).replace(".", "_")

    if unknown_fault_rate:
        method_suffix = "UN_known_fr"
    else:
        method_suffix = "known_fr"

    file_path = f"frozen_lake_non_deterministic_PO_{method_suffix}_epsilon_{file_suffix}_MAPS_{maps_num}"

    output_dir = domain_results_dir("FrozenLake_v1", run_folder)
    exper_write_records_to_excel_ind(
        records,
        file_path,
        output_dir=output_dir
    )
    print(f"file was written at: {output_dir}/{file_path}.xlsx")

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))

"""
def single_experiment_Taxi_SIFU():
    # changable test settings - strong fault model intermittent faults (SIFS)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU_single_experiment(domain_name=domain_name,
                                                          ml_model_name=ml_model_name,
                                                          render_mode=render_mode,
                                                          max_exec_len=max_exec_len,
                                                          debug_print=debug_print,
                                                          execution_fault_mode_name=execution_fault_mode_name,
                                                          instance_seed=instance_seed,
                                                          fault_probability=fault_probability,
                                                          percent_visible_states=percent_visible_states,
                                                          possible_fault_mode_names=possible_fault_mode_names,
                                                          num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')

"""



def single_experiment_stochastic_FrozenLake(run_folder=None):


    global HARD_CODED_POLICY
    loaded = load_pairs_from_json("frozenlake_maps_8x8_slippery.json")

    epsilon = 0.03
    unknown_fault_rate = False
    fault_rate_candidates = None
    records = []

    print("Running single_experiment_stochastic_FrozenLake"+ "\n\n")
    i = 1


    map_desc, hardcoded_policy = loaded[i]
    DOMAIN_KWARGS["FrozenLake_v1"]["desc"] = map_desc
    DOMAIN_KWARGS["FrozenLake_v1"]["is_slippery"] = True
    h_rl_models.HARD_CODED_POLICY = hardcoded_policy
    now = datetime.now()
    dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
    print(f'==================== {dt_string}: START ========================')

    domain_name = "FrozenLake_v1"
    ml_model_name = "PPO"                         # "PPO", "DQN"
    render_mode = "rgb_array"                     # "human", "rgb_array"
    max_exec_len = 200
    debug_print = True

    instance_seed = 42
    num_candidate_fault_modes = 10
    possible_fault_mode_names = [
        "[0,0,2,3]",
        "[0,3,2,3]",
        "[0,1,0,3]",
        "[0,1,3,3]",
        "[0,2,2,3]",

        "[0,3,0,3]",
        "[0,3,3,3]",
        "[0,0,0,3]",
        "[0,0,3,3]",
        "[0,2,1,3]",

        "[0,0,0,0]",
        "[1,1,1,1]",
        "[2,2,2,2]",
        "[3,3,3,3]"
        ]

    fault_rate = 0.5
    percent_visible_states = 100

    execution_fault_mode_name = "[0,0,2,3]"
    output = run_NON_DETERMINSTIC_single_experiment_PO(
        domain_name=domain_name,
        ml_model_name=ml_model_name,
        render_mode=render_mode,
        max_exec_len=max_exec_len,
        debug_print=debug_print,
        execution_fault_mode_name=execution_fault_mode_name,
        instance_seed=instance_seed * SEED_BLOCK,  # pass the block base; run_PO derives all offsets
        fault_probability=fault_rate,
        percent_visible_states=percent_visible_states,
        possible_fault_mode_names=possible_fault_mode_names,
        num_candidate_fault_modes=num_candidate_fault_modes,
        epsilon=epsilon,
        unknown_fault_rate=unknown_fault_rate,
        fault_rate_candidates=fault_rate_candidates)
    if not output:
        print("output is empty")
        exit(9)

    output["epsilon"] = epsilon
    output["real_fault_prob"] = fault_rate
    output["domain_name"] = domain_name
    records.append(output)

    dt_string = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    print(f'=========================== {dt_string}: END ===========================')

    total_diagnosis_time_sec = output["diagnosis_time_sec"]
    # timedelta prints 5:42:17 -> 5h, 42 min, 17 sec
    print(f"Total diagnosis time: "
          f"{timedelta(seconds=int(total_diagnosis_time_sec))} "
          f"({total_diagnosis_time_sec:.2f} sec)"
          )

    file_suffix = str(epsilon).replace(".", "_")
    method_suffix = "known_fr"
    file_path = f"frozen_lake_single_exper_{method_suffix}_epsilon_{file_suffix}"

    output_dir = domain_results_dir(domain_name, run_folder)
    exper_write_records_to_excel_ind(
        records,
        file_path,
        output_dir=output_dir
    )
    print(f"file was written at: {output_dir}/{file_path}.xlsx")

def single_experiment_stochastic_Taxi_v4(run_folder=None):

    epsilon = 0.03
    unknown_fault_rate = False
    fault_rate_candidates = None
    records = []

    print("Running single_experiment_stochastic_Taxi_v4\n\n")
    dt_string = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    print(f'====================== {dt_string}: START ======================')

    domain_name = "Taxi_v4"
    ml_model_name = "PPO"   # "PPO", "DQN"
    render_mode = "rgb_array"   # "human", "rgb_array"
    max_exec_len = 200
    debug_print = True
    instance_seed = 42
    # Taxi action ids (fixed by Gymnasium). On the grid:
    #   0 = South  -> move DOWN
    #   1 = North  -> move UP
    #   2 = East   -> move RIGHT
    #   3 = West   -> move LEFT
    #   4 = Pickup passenger
    #   5 = Dropoff passenger
    #
    # A fault mode is a 6-length action map: position = action the policy COMMANDS,
    # value = action that actually EXECUTES. The healthy (no-fault) map is [0,1,2,3,4,5].
    # Values may repeat (an action can collapse onto another), so it need not be a permutation.
    # Example: "[0,0,2,3,4,5]" -> position 1 holds 0, so a commanded 1 (UP) executes as 0 (DOWN).
    execution_fault_mode_name = "[0,0,2,3,4,5]"
    fault_rate = 0.5
    percent_visible_states = 100
    possible_fault_mode_names = [
        "[0,0,2,3,4,5]",   # UP    -> DOWN
        "[0,1,0,3,4,5]",   # RIGHT -> DOWN
        "[0,1,2,0,4,5]",   # LEFT  -> DOWN
        "[0,1,2,3,0,5]",   # Pickup  -> DOWN
        "[0,1,2,3,4,0]",   # Dropoff -> DOWN
        "[0,2,1,3,4,5]",   # swap UP<->RIGHT
        "[0,3,2,1,4,5]",   # swap UP<->LEFT
        "[0,4,2,3,1,5]",   # swap UP<->Pickup
        "[0,5,2,3,4,1]",   # swap UP<->Dropoff
        "[1,0,2,3,4,5]"    # swap DOWN<->UP
    ]
    num_candidate_fault_modes = 10


    output = run_NON_DETERMINSTIC_single_experiment_PO(
            domain_name=domain_name,
            ml_model_name=ml_model_name,
            render_mode=render_mode,
            max_exec_len=max_exec_len,
            debug_print=debug_print,
            execution_fault_mode_name=execution_fault_mode_name,
            instance_seed=instance_seed * SEED_BLOCK,  # pass the block base; run_PO derives all offsets
            fault_probability=fault_rate,
            percent_visible_states=percent_visible_states,
            possible_fault_mode_names=possible_fault_mode_names,
            num_candidate_fault_modes=num_candidate_fault_modes,
            epsilon = epsilon,
            unknown_fault_rate=unknown_fault_rate,
            fault_rate_candidates=fault_rate_candidates)
    if not output:
        print("output is empty")
        exit(9)

    output["epsilon"] = epsilon
    output["real_fault_prob"] = fault_rate
    output["domain_name"] = domain_name
    records.append(output)

    dt_string = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
    print(f'=========================== {dt_string}: END ===========================')


    total_diagnosis_time_sec = output["diagnosis_time_sec"]
    # timedelta prints 5:42:17 -> 5h, 42 min, 17 sec
    print(f"Total diagnosis time: "
    f"{timedelta(seconds=int(total_diagnosis_time_sec))} "
    f"({total_diagnosis_time_sec:.2f} sec)"
    )

    file_suffix = str(epsilon).replace(".", "_")
    method_suffix = "known_fr"
    file_path = f"taxi_v4_single_exper_non_deterministic_PO_{method_suffix}_epsilon_{file_suffix}"

    output_dir = domain_results_dir(domain_name, run_folder)
    exper_write_records_to_excel_ind(
        records,
        file_path,
        output_dir=output_dir
    )
    print(f"file was written at: {output_dir}/{file_path}.xlsx")


def multiple_experiment_Taxi_v4_NON_DETERMINSTIC_PO(epsilon=0.03, unknown_fault_rate=False, num_seeds=5, run_folder=None):
    """Taxi-v4 sweep, mirroring multiple_experiment_FrozenLake_NON_DETERMINSTIC_PO.

    Taxi has ONE fixed map and ONE policy, so the variation source is the SEED:
    each seed yields a different start (taxi cell, passenger, destination) -> a
    different trajectory. For each seed we sweep fault_rate x visibility, with one
    random execution fault per seed. Trajectory creation can fail under a fault
    (taxi never completes) -> we skip and count those.
    """
    records = []
    skipped = 0

    if unknown_fault_rate:
        fault_rate_candidates = [0.1, 0.3, 0.5, 0.7, 0.8]
    else:
        fault_rate_candidates = None

    domain_name = "Taxi_v4"
    ml_model_name = "PPO"
    render_mode = "rgb_array"
    max_exec_len = 200
    debug_print = False
    num_candidate_fault_modes = 10

    # Each seed's execution fault and 10-candidate set come from the frozen hard benchmark
    # (hard_taxi_data). The first num_seeds good seeds are used.
    seeds = benchmark_seeds()[:num_seeds]

    fault_rate_list = [0.5, 0.8]
    percent_visible_states_list = [20, 40, 60, 80, 100]

    msg = (
        f"Running Taxi-v4 PO diagnosis (HARD benchmark) | epsilon={epsilon} | "
        f"unknown_fault_rate={unknown_fault_rate} | num_seeds={len(seeds)}"
    )
    if fault_rate_candidates is not None:
        msg += f" | fault_rate_candidates={fault_rate_candidates}"
    print(msg + "\n\n")

    for i, instance_seed in enumerate(seeds):
        execution_fault_mode_name, candidate_fault_modes = get_instance(instance_seed)

        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'================= {dt_string}: SEED {instance_seed} ({i+1}/{len(seeds)}), '
              f'fault={execution_fault_mode_name} START =================')

        for percent_visible_states in percent_visible_states_list:
            for fault_rate in fault_rate_list:
                print(f'===== SEED {instance_seed} | FR={fault_rate} | VR={percent_visible_states} =====')

                output = run_NON_DETERMINSTIC_single_experiment_PO(
                    domain_name=domain_name,
                    ml_model_name=ml_model_name,
                    render_mode=render_mode,
                    max_exec_len=max_exec_len,
                    debug_print=debug_print,
                    execution_fault_mode_name=execution_fault_mode_name,
                    instance_seed=instance_seed * SEED_BLOCK,  # pass the block base; run_PO derives all offsets
                    fault_probability=fault_rate,
                    percent_visible_states=percent_visible_states,
                    possible_fault_mode_names=candidate_fault_modes,
                    num_candidate_fault_modes=num_candidate_fault_modes,
                    epsilon=epsilon,
                    unknown_fault_rate=unknown_fault_rate,
                    fault_rate_candidates=fault_rate_candidates,
                    fixed_candidate_fault_modes=candidate_fault_modes)

                if not output:
                    skipped += 1
                    continue

                output["epsilon"] = epsilon
                output["experiment_num"] = i + 1
                output["real_fault_prob"] = fault_rate
                output["map_desc"] = f"seed_{instance_seed}"
                output["hardcoded_policy"] = f"{domain_name}_{ml_model_name}"
                output["domain_name"] = domain_name

                records.append(output)

        dt_string = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        print(f'================= {dt_string}: SEED {instance_seed} END =================')

    if not records:
        print("No successful Taxi experiments produced (all trajectories failed).")
        return

    total_diagnosis_time_sec = sum(r["diagnosis_time_sec"] for r in records)
    avg_diagnosis_time_sec = total_diagnosis_time_sec / len(records)
    print(f"\nNumber of diagnosis runs: {len(records)} (skipped {skipped})")
    print(f"Total diagnosis time: {timedelta(seconds=int(total_diagnosis_time_sec))} "
          f"({total_diagnosis_time_sec:.2f} sec)")
    print(f"Average diagnosis time: {timedelta(seconds=int(avg_diagnosis_time_sec))} "
          f"({avg_diagnosis_time_sec:.2f} sec)")

    file_suffix = str(epsilon).replace(".", "_")
    method_suffix = "UN_known_fr" if unknown_fault_rate else "known_fr"
    file_path = f"taxi_v4_non_deterministic_PO_{method_suffix}_epsilon_{file_suffix}_SEEDS_{num_seeds}"

    output_dir = domain_results_dir(domain_name, run_folder)
    exper_write_records_to_excel_ind(records, file_path, output_dir=output_dir)
    print(f"file was written at: {output_dir}/{file_path}.xlsx")


def multiple_experiment_Taxi_v4_hard_class2_PO(epsilon=0.03, num_seeds=100, run_folder=None,
                                               unknown_fault_rate=False, use_racing=False,
                                               unit_start=0, unit_end=None, ufr_variant=None,
                                               results_root=None, taxi_benchmark="hard_v2"):
    """Taxi-v4 HARD class-2 epsilon experiment (the "second experiment").

    Mirrors multiple_experiment_Taxi_v4_NON_DETERMINSTIC_PO, but the instances come from
    the v2 hard benchmark (hard_taxi_benchmark_v2.build_benchmark, CLASS 2 = least-used
    commanded action a* with count >= 2) instead of the frozen v1 data, and the injected
    fault rate is FIXED at 0.3 (only visibility is swept). Each instance is
    (main_seed, base, class, a*, execution_fault E, [10 candidate maps]).

    unknown_fault_rate:
        False (default) -> the diagnoser is TOLD the fault rate (0.3): known-rate diagnoser
                           fault_identification_non_deterministic_PO. Output file: '..._known_fr_...'.
        True            -> the diagnoser does NOT know the rate; it scores every candidate over
                           fault_rate_candidates = 0.1..1.0 step 0.1 and picks the best per fault
                           (fault_identification_non_deterministic_PO_unknown_fault_rate). Output
                           file: '..._unknown_fr_...' (distinct name -> never overwrites known runs).
                           WARNING: runs len(fault_rate_candidates)=10x more Monte-Carlo
                           simulations, so ~10x slower per epsilon.

    One epsilon per call -> one xlsx (cluster-array friendly: run once per epsilon value).
    Trajectory creation can fail when the fault never fires -> we skip and count those.
    """
    records = []
    skipped = 0

    domain_name = "Taxi_v4"
    ml_model_name = "PPO"
    render_mode = "rgb_array"
    max_exec_len = 200
    debug_print = False
    num_candidate_fault_modes = 10

    # unify experimental ufr diagnosers: racing | v1 | v1_freeze (any implies unknown fault rate)
    _variant = "racing" if use_racing else ufr_variant
    if _variant is not None:
        unknown_fault_rate = True
    fault_rate_list = [0.3]                              # FIXED injected rate
    percent_visible_states_list = [20, 40, 60, 80, 100]
    # Rate grid the UNKNOWN-rate diagnoser searches over (unused when the rate is known).
    fault_rate_candidates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] if unknown_fault_rate else None
    fr_token = "unknown_fr" if unknown_fault_rate else "known_fr"
    if _variant is not None:
        fr_token = "unknown_fr_" + _variant

    # Build the instances. Default "hard_v2" = v2 HARD class-2 (least-used a*, near-twin candidates).
    # taxi_benchmark="v3_easy" -> the taxi-v3-easy benchmark (SAME seeds, but most-used a* +
    # distinguishable candidates; see experiments_scripts/taxi_v3_easy_benchmark.py).
    if taxi_benchmark == "v3_easy":
        from taxi_v3_easy_benchmark import build_benchmark as _build_easy_taxi
        instances = _build_easy_taxi(seeds_per_class=num_seeds, verbose=False)
    else:
        bench = build_benchmark(seeds_per_class=num_seeds, classes=(2,), verbose=False)
        instances = [inst for inst in bench if inst[2] == 2][:num_seeds]

    # Flat work-unit list (seed_idx, visibility, fault_rate) so the run can be split across a SLURM
    # array (like the MiniGrid benchmark). Each task diagnoses only its window -> full parallelism.
    UNITS = [(si, vis, fr) for si in range(len(instances))
             for vis in percent_visible_states_list for fr in fault_rate_list]
    total_units = len(UNITS)
    if unit_end is None:
        unit_end = total_units
    unit_start = max(0, unit_start); unit_end = min(unit_end, total_units)
    my_units = UNITS[unit_start:unit_end]

    print(f"Running Taxi-v4 PO diagnosis (HARD class-2, {fr_token}) | epsilon={epsilon} | "
          f"num_seeds={len(instances)} | injected_fault_rate={fault_rate_list} | "
          f"fault_rate_candidates={fault_rate_candidates} | visibility={percent_visible_states_list} | "
          f"units={total_units} window=[{unit_start},{unit_end}) ({len(my_units)})\n\n")

    for (si, percent_visible_states, fault_rate) in my_units:
        (main_seed, base, _cid, a_star, execution_fault_mode_name, candidate_fault_modes) = instances[si]
        i = si
        if True:
            if True:
                print(f'===== SEED {main_seed} (idx {si}) | FR={fault_rate} | VR={percent_visible_states} =====')

                output = run_NON_DETERMINSTIC_single_experiment_PO(
                    domain_name=domain_name,
                    ml_model_name=ml_model_name,
                    render_mode=render_mode,
                    max_exec_len=max_exec_len,
                    debug_print=debug_print,
                    execution_fault_mode_name=execution_fault_mode_name,
                    instance_seed=base,  # build_benchmark already returns base = main_seed * SEED_BLOCK
                    fault_probability=fault_rate,
                    percent_visible_states=percent_visible_states,
                    possible_fault_mode_names=candidate_fault_modes,
                    num_candidate_fault_modes=num_candidate_fault_modes,
                    epsilon=epsilon,
                    unknown_fault_rate=unknown_fault_rate,
                    fault_rate_candidates=fault_rate_candidates,
                    fixed_candidate_fault_modes=candidate_fault_modes,
                    use_racing=(_variant == "racing"),
                    ufr_variant=(_variant if _variant in ("v1", "v1_freeze", "v2", "wwmg", "ucb", "ucb_frg", "ucb_fr", "race", "ucbv", "brute_even", "brute_length", "ucb_fr_b", "bai_fr", "ugape_fr", "ucb_fr_b_noinit", "ugape_rank", "coci_fr_b", "ugape_no_init", "brute_even_mis", "brute_even_mis_sub", "adaptive_ess", "adaptive_sumlik") else None))

                if not output:
                    skipped += 1
                    continue

                output["epsilon"] = epsilon
                output["experiment_num"] = i + 1
                output["real_fault_prob"] = fault_rate
                output["map_desc"] = f"seed_{main_seed}"
                output["a_star"] = a_star
                output["hardcoded_policy"] = f"{domain_name}_{ml_model_name}"
                output["domain_name"] = domain_name

                records.append(output)

        dt_string = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        print(f'================= {dt_string}: SEED {main_seed} END =================')

    if not records:
        print("No successful Taxi experiments produced (all trajectories failed).")
        return

    total_diagnosis_time_sec = sum(r["diagnosis_time_sec"] for r in records)
    avg_diagnosis_time_sec = total_diagnosis_time_sec / len(records)
    print(f"\nNumber of diagnosis runs: {len(records)} (skipped {skipped})")
    print(f"Total diagnosis time: {timedelta(seconds=int(total_diagnosis_time_sec))} "
          f"({total_diagnosis_time_sec:.2f} sec)")
    print(f"Average diagnosis time: {timedelta(seconds=int(avg_diagnosis_time_sec))} "
          f"({avg_diagnosis_time_sec:.2f} sec)")

    file_suffix = str(epsilon).replace(".", "_")
    bench_tag = "v3_easy" if taxi_benchmark == "v3_easy" else "hard_class2"
    file_path = (f"taxi_v4_{bench_tag}_PO_{fr_token}_epsilon_{file_suffix}_SEEDS_{num_seeds}"
                 f"_UNITS_{unit_start}-{unit_end}")

    _results_root = results_root if results_root is not None else ("ufr_experiments" if _variant is not None else "experimental results")
    output_dir = _os.path.join(domain_results_dir(domain_name, run_folder, results_root=_results_root), "xlsx")
    _os.makedirs(output_dir, exist_ok=True)
    exper_write_records_to_excel_ind(records, file_path, output_dir=output_dir)
    print(f"file was written at: {output_dir}/{file_path}.xlsx")




def multiple_experiment_FrozenLake_fault_benchmark(epsilon=0.03, unknown_fault_rate=False,
                                                   fault_rate_list=(0.5, 0.8), maps_num=100,
                                                   run_folder=None, unit_start=0, unit_end=None,
                                                   ufr_variant=None, results_root=None):
    """FrozenLake WAY-2 fault-diagnosis benchmark (the only way we use; see
    experimental results/FrozenLake_v1/BENCHMARK_WAYS.md).

    Per map (from frozenlake_maps_8x8_slippery.json): profile the healthy policy -> command
    counts -> build_way2 -> a*, execution fault E, and 10 DISTINGUISHABLE candidate fault modes.
    Then sweep injected fault rate x visibility and diagnose.

    Parametrized like multiple_experiment_Taxi_v4_hard_class2_PO:
      fault_rate_list:     injected fault rate(s) to sweep (default (0.5, 0.8)); pass [0.3] for the
                           0.3 runs. Encoded into the output filename so runs never overwrite.
      unknown_fault_rate:  False (default) -> diagnoser is TOLD the rate (known_fr).
                           True -> diagnoser searches fault_rate_candidates = 0.1..1.0 step 0.1
                           (same grid as Taxi) and picks the best per fault (unknown_fr); ~10x slower.
      map_start, map_end:  half-open window of map indices to run, [map_start, map_end). Lets a
                           SLURM job array split the 100 maps into groups (e.g. 10 tasks x 10 maps).
                           map_end=None -> maps_num. The window is encoded into the output filename
                           (MAPS_<start>-<end>) so groups never overwrite each other; merge the
                           per-group xlsx afterwards.

    One epsilon per call -> one xlsx (cluster-array friendly).
    """
    global HARD_CODED_POLICY
    from collections import Counter
    from p_executor import execute
    from h_fault_model_generator import FaultModelGeneratorDiscrete
    from frozen_lake_fault_modes import build_way2

    loaded = load_pairs_from_json("frozenlake_maps_8x8_slippery.json")
    records = []
    skipped = 0

    fault_rate_list = list(fault_rate_list)
    # An experimental ufr variant (v1/v1_freeze/v2/racing) implies unknown fault rate and lands in its
    # own ufr_experiments folder so it never clobbers the full-ufr / known runs.
    _variant = ufr_variant
    if _variant is not None:
        unknown_fault_rate = True
    # Rate grid the UNKNOWN-rate diagnoser searches over (same as Taxi); unused when rate is known.
    fault_rate_candidates = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] if unknown_fault_rate else None
    fr_token = "unknown_fr" if unknown_fault_rate else "known_fr"
    if _variant is not None:
        fr_token = "unknown_fr_" + _variant

    NUM_MAPS = min(maps_num, len(loaded))
    fault_mode_generator = FaultModelGeneratorDiscrete()

    domain_name = "FrozenLake_v1"
    ml_model_name = "PPO"                         # "PPO", "DQN"
    render_mode = "rgb_array"                     # "human", "rgb_array"
    max_exec_len = 200
    debug_print = False
    num_candidate_fault_modes = 10
    percent_visible_states_list = [20, 40, 60, 80, 100]

    # Flat work-units: ONE diagnosis each = (map index, visibility, injected fault rate). A SLURM
    # array can then split to one diagnosis per task (full parallelism, like MiniGrid/Taxi). The
    # expensive per-map way-2 setup (healthy rollout -> build_way2) is cached so contiguous units of
    # the same map don't recompute it.
    all_units = [(mi, vis, fr) for mi in range(NUM_MAPS)
                 for vis in percent_visible_states_list for fr in fault_rate_list]
    if unit_end is None:
        unit_end = len(all_units)
    unit_start = max(0, unit_start); unit_end = min(unit_end, len(all_units))
    my_units = all_units[unit_start:unit_end]
    _map_cache = {}

    msg = (
        f"Running FrozenLake PO diagnosis (way2, {fr_token}) | "
        f"epsilon={epsilon} | injected_fault_rate={fault_rate_list} | "
        f"fault_rate_candidates={fault_rate_candidates} | num_maps={NUM_MAPS} | "
        f"unit_window=[{unit_start},{unit_end}) of {len(all_units)}"
    )
    print(msg + "\n\n")

    for (i, percent_visible_states, fault_rate) in my_units:

        if i not in _map_cache:
            map_desc, hardcoded_policy = loaded[i]
            instance_seed = 10 + i
            # the healthy rollout below reads these globals too -> set them BEFORE execute()
            DOMAIN_KWARGS["FrozenLake_v1"]["desc"] = map_desc
            DOMAIN_KWARGS["FrozenLake_v1"]["is_slippery"] = True
            h_rl_models.HARD_CODED_POLICY = hardcoded_policy
            # way 2: profile the healthy policy at the instance seed -> command counts -> a* + candidates.
            healthy_trajectory, _ = execute(domain_name, False, "[0,1,2,3]", instance_seed * SEED_BLOCK, 0.0,
                                            render_mode, ml_model_name, fault_mode_generator, max_exec_len, fault_seed_offset=0)
            counts = Counter(int(a) for a in healthy_trajectory[1::2])
            a_star, e_target, execution_fault_mode_name, possible_fault_mode_names = build_way2(counts, seed=instance_seed)
            _map_cache[i] = (map_desc, hardcoded_policy, instance_seed, a_star,
                             execution_fault_mode_name, possible_fault_mode_names)

        (map_desc, hardcoded_policy, instance_seed, a_star,
         execution_fault_mode_name, possible_fault_mode_names) = _map_cache[i]
        # set the globals the diagnoser reads for THIS map
        DOMAIN_KWARGS["FrozenLake_v1"]["desc"] = map_desc
        DOMAIN_KWARGS["FrozenLake_v1"]["is_slippery"] = True
        h_rl_models.HARD_CODED_POLICY = hardcoded_policy

        print(f'======= MAP {i+1}/{NUM_MAPS} FR={fault_rate} VR={percent_visible_states} START =======')
        output = run_NON_DETERMINSTIC_single_experiment_PO( domain_name=domain_name,
                                                         ml_model_name=ml_model_name,
                                                         render_mode=render_mode,
                                                         max_exec_len=max_exec_len,
                                                         debug_print=debug_print,
                                                         execution_fault_mode_name=execution_fault_mode_name,
                                                         instance_seed=instance_seed * SEED_BLOCK,  # block base; run_PO derives offsets
                                                         fault_probability=fault_rate,
                                                         percent_visible_states=percent_visible_states,
                                                         possible_fault_mode_names=possible_fault_mode_names,
                                                         num_candidate_fault_modes=num_candidate_fault_modes,
                                                         epsilon = epsilon,
                                                         unknown_fault_rate=unknown_fault_rate,
                                                         fault_rate_candidates=fault_rate_candidates,
                                                         fixed_candidate_fault_modes=possible_fault_mode_names,
                                                         use_racing=(_variant == "racing"),
                                                         ufr_variant=(_variant if _variant in ("v1", "v1_freeze", "v2", "wwmg", "ucb", "ucb_frg", "ucb_fr", "race", "ucbv", "brute_even", "brute_length", "ucb_fr_b", "bai_fr", "ugape_fr", "ucb_fr_b_noinit", "ugape_rank", "coci_fr_b", "ugape_no_init", "brute_even_mis", "brute_even_mis_sub", "adaptive_ess", "adaptive_sumlik") else None))
        if not output:
            skipped += 1
            continue

        output["epsilon"] = epsilon
        output["experiment_num"] = i + 1
        output["real_fault_prob"] = fault_rate
        output["map_desc"] = map_desc
        output["hardcoded_policy"] = f"{domain_name}_{ml_model_name}"
        output["domain_name"] = domain_name
        output["benchmark_way"] = "way2"
        output["a_star"] = a_star
        output["execution_fault"] = execution_fault_mode_name
        records.append(output)
        print(f'======= MAP {i+1}/{NUM_MAPS} FR={fault_rate} VR={percent_visible_states} END =======')

    if not records:
        print("No successful FrozenLake experiments produced (all trajectories failed).")
        return

    from datetime import timedelta

    total_diagnosis_time_sec = sum(
        r["diagnosis_time_sec"]
        for r in records
    )

    avg_diagnosis_time_sec = (
            total_diagnosis_time_sec / len(records)
    )

    print(f"\nNumber of diagnosis runs: {len(records)} (skipped {skipped})")

    # timedelta prints 5:42:17 -> 5h, 42 min, 17 sec
    print(
        f"Total diagnosis time: "
        f"{timedelta(seconds=int(total_diagnosis_time_sec))} "
        f"({total_diagnosis_time_sec:.2f} sec)"
    )

    print(
        f"Average diagnosis time: "
        f"{timedelta(seconds=int(avg_diagnosis_time_sec))} "
        f"({avg_diagnosis_time_sec:.2f} sec)"
    )

    file_suffix = str(epsilon).replace(".", "_")
    # Injected fault rate(s) go into the filename so e.g. the fr=0.3 and fr=[0.5,0.8] runs
    # never overwrite each other. [0.5, 0.8] -> "0_5-0_8"; [0.3] -> "0_3".
    injfr_token = "-".join(str(fr).replace(".", "_") for fr in fault_rate_list)

    # Unit window in the filename so job-array groups never overwrite each other.
    file_path = (f"frozenlake_way2_PO_{fr_token}_epsilon_{file_suffix}"
                 f"_INJFR_{injfr_token}_UNITS_{unit_start}-{unit_end}")

    if results_root is not None:
        # study mode: caller-chosen root; xlsx go in their own subfolder (logs sit alongside)
        import os as _os
        output_dir = _os.path.join(domain_results_dir("FrozenLake_v1", run_folder, results_root=results_root), "xlsx")
    else:
        _results_root = "ufr_experiments" if _variant is not None else "experimental results"
        output_dir = domain_results_dir("FrozenLake_v1", run_folder, results_root=_results_root)
    exper_write_records_to_excel_ind(
        records,
        file_path,
        output_dir=output_dir
    )
    print(f"file was written at: {output_dir}/{file_path}.xlsx")


# ===================== MiniGrid fault benchmark (item 5) — fault space & candidates =========
# A fault corrupts action EXECUTION for the 3 navigation actions (0=left, 1=right, 2=forward)
# and maps ONLY within {0,1,2} (no no-op/`done` targets). That is every function {0,1,2}->{0,1,2}:
# 3^3 = 27 of them; dropping the identity ("no fault") leaves the 26 INJECTED faults. Actions 3-6
# are unused no-ops (kept as identity in the spec string).
import random as _mg_random
from itertools import product as _mg_product

_MG_IDENTITY = (0, 1, 2)

def _mg_spec(m):
    """(f0,f1,f2) -> a FaultModelGeneratorDiscrete spec string."""
    return "{0:%d,1:%d,2:%d,3:3,4:4,5:5,6:6}" % (int(m[0]), int(m[1]), int(m[2]))

_MG_ALL_MAPS = [m for m in _mg_product((0, 1, 2), repeat=3)]
MINIGRID_FAULTS = [m for m in _MG_ALL_MAPS if m != _MG_IDENTITY]   # 26 injected faults (tuples)
MINIGRID_IDENTITY_SPEC = _mg_spec(_MG_IDENTITY)                    # candidate-only ("no fault")
MINIGRID_VISIBILITIES = [20, 40, 60, 80, 100]

def _mg_distance(a, b):
    return sum(a[i] != b[i] for i in range(3))

def build_minigrid_candidate_sets(seed=42, size=10):
    """Static, frozen per-fault candidate sets (as SPEC STRINGS). For each injected fault T the
    candidate set (size 10) is ALWAYS {T, identity}, then filled with the HARDEST others by
    Hamming distance to T (all distance-1 faults, then a SEEDED-RANDOM choice among distance-2).
    'Hardest' = maps the fewest of the 3 actions differently -> nearly identical trajectory.
    The metric is static (no policy/noise), so the candidate sets are FIXED across every run.
    Deterministic given (seed, fault enumeration order). Returns {spec(T): [10 candidate specs]}."""
    rng = _mg_random.Random(seed)
    sets = {}
    for T in MINIGRID_FAULTS:
        must = [T, _MG_IDENTITY]                         # T is never identity here
        need = size - len(must)
        buckets = {}
        for C in _MG_ALL_MAPS:
            if C in must:
                continue
            buckets.setdefault(_mg_distance(T, C), []).append(C)
        fill = []
        for d in sorted(buckets):                        # distance 1, then 2, then 3
            b = sorted(buckets[d]); rng.shuffle(b)       # seeded random within a distance class
            fill.extend(b)
        chosen = must + fill[:need]                      # 10 tuples: T, identity, + 8 hardest
        sets[_mg_spec(T)] = [_mg_spec(m) for m in chosen]
    return sets

# spec(true fault) -> its frozen 10-candidate set (spec strings; always contains T and identity)
MINIGRID_CANDIDATE_SETS = build_minigrid_candidate_sets()


def build_minigrid_candidate_sets_easy(n3=4, n2=4, n1=0, seed=42):
    """EASY / MEDIUM per-fault candidate sets (the tunable-difficulty counterpart of the HARD
    build_minigrid_candidate_sets).

    For each injected fault T the size-(2+n1+n2+n3) set is ALWAYS {T, identity}, then filled with
    n1 maps at Hamming distance 1 + n2 at distance 2 + n3 at distance 3 from T. Distance measures
    how many of the 3 nav actions a candidate maps differently from T:
      * distance-1 = NEAR-TWINS (agree with T on 2 of 3 actions -> nearly identical trajectory -> HARD),
      * distance-2 = moderate (differ on 2 of 3 -> mild contest),
      * distance-3 = maximally different (trivial to reject -> easy).
    n1 is the difficulty knob: n1=0 => "easy" (no near-twins); n1>0 => "medium" (a few near-twins
    reintroduced so the problem is not trivially solved and adaptive allocation has room to win).

    Defaults n3=n2=4, n1=0 (size-10 easy set). Bucket sizes to any T are 6 @dist1, 12 @dist2,
    8 @dist3 (minus identity if it lands in a bucket), so e.g. 2/4/2 and 0/4/4 and 5/3/0 all fit.
    Deterministic given (seed, n1, n2, n3); SAME fault enumeration + distance metric as the hard set,
    so instances match 1:1 -- only the distractors change. Returns {spec(T): [(2+n1+n2+n3) specs]}."""
    size = 2 + n1 + n2 + n3
    rng = _mg_random.Random(seed)
    sets = {}
    for T in MINIGRID_FAULTS:
        must = [T, _MG_IDENTITY]
        buckets = {1: [], 2: [], 3: []}
        for C in _MG_ALL_MAPS:
            if C in must:
                continue
            buckets[_mg_distance(T, C)].append(C)
        for d in buckets:                                   # seeded-random order within a distance class
            b = sorted(buckets[d]); rng.shuffle(b); buckets[d] = b
        fill = buckets[1][:n1] + buckets[2][:n2] + buckets[3][:n3]   # n1 near-twin + n2 moderate + n3 far
        if len(fill) < n1 + n2 + n3:                        # safety top-up (e.g. identity ate a slot)
            leftovers = buckets[3][n3:] + buckets[2][n2:] + buckets[1][n1:]
            fill += leftovers[:(n1 + n2 + n3) - len(fill)]
        chosen = must + fill[:(n1 + n2 + n3)]
        assert len(chosen) == size, f"easy candidate set for {T} is {len(chosen)}, expected {size}"
        sets[_mg_spec(T)] = [_mg_spec(m) for m in chosen]
    return sets


def multiple_experiment_MiniGrid_fault_benchmark(epsilon=0.04, unknown_fault_rate=False,
                                                 fault_rate=0.5, num_seeds=3, run_folder=None,
                                                 unit_start=0, unit_end=None,
                                                 domain_name="MiniGrid_Empty_16x16_v0",
                                                 use_racing=False, ufr_variant=None, results_root=None):
    """MiniGrid partial-observability fault-diagnosis benchmark (item 5).

    FIXED benchmark: 26 execution faults x num_seeds instances, each carrying a STATIC 10-candidate
    set (true fault + identity + 8 hardest confusers; see build_minigrid_candidate_sets). A RUN
    fixes ONE (noise, fault_rate) and diagnoses every instance across the FULL visibility sweep
    20/40/60/80/100 -- so the SAME instances are compared across conditions (clean controlled
    comparison). MiniGrid is partially observed: the diagnoser sees only egocentric VIEWS
    (set_state localizes+samples; the comparator compares views -- defaults for MiniGrid domains).

    NOISE is set by the caller via h_wrappers.set_minigrid_action_prob (main.py --mg_noise), which
    also selects the matching trained policy; this run reads it only to record/label. `fault_rate`
    is this run's single injected fault-firing probability.

    Work-units = (fault x seed x visibility) = 26*num_seeds*5. unit_start/unit_end pick a half-open
    window for SLURM job-array splitting; the window is encoded in the filename (merge after).
    """
    from h_wrappers import MINIGRID_ACTION_PROB
    records = []
    skipped = 0
    # ufr rate grid is configurable via env MG_RATE_GRID (default 'full' = the 10-rate grid, unchanged).
    # 'coarse' (4 rates) / 'five' cut ~2-2.5x the Monte-Carlo at ~0 rank cost -- see
    # references/UFR_SPEEDUP_FINDINGS.md. Only affects the unknown-fault-rate variant.
    _RATE_GRIDS = {
        "full":   [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        "coarse": [0.2, 0.4, 0.6, 0.8],
        "five":   [0.1, 0.3, 0.5, 0.7, 0.9],
    }
    # unify the experimental ufr diagnosers under one 'variant' name: racing | v1 | v1_freeze.
    # any of them implies unknown-fault-rate and routes results to ufr_experiments/.
    _variant = "racing" if use_racing else ufr_variant     # None | racing | v1 | v1_freeze
    if _variant is not None:
        unknown_fault_rate = True
    _grid_name = _os.environ.get("MG_RATE_GRID", "full")
    fault_rate_candidates = _RATE_GRIDS[_grid_name] if unknown_fault_rate else None
    fr_token = "unknown_fr" if unknown_fault_rate else "known_fr"
    if _variant is not None:
        fr_token = "unknown_fr_" + _variant   # e.g. unknown_fr_v1_freeze
    # EASY candidate sets (controlled ablation): MG_EASY_CANDS=1 swaps the HARD nearest-Hamming
    # near-twin candidates for build_minigrid_candidate_sets_easy(n3,n2) -- distinguishable
    # (default 4 dist-3 + 4 dist-2, 0 near-twins; MG_EASY_N3/MG_EASY_N2 override). Same 26 faults x
    # seeds x visibilities, only the 8 distractors per fault change -> a 1:1 controlled comparison.
    # The '_easyN3N2' tag on fr_token (-> filename) keeps easy output from clobbering the hard run.
    _easy_cands = _os.environ.get("MG_EASY_CANDS") == "1"
    if _easy_cands:
        _n3 = int(_os.environ.get("MG_EASY_N3", "4"))
        _n2 = int(_os.environ.get("MG_EASY_N2", "4"))
        _n1 = int(_os.environ.get("MG_EASY_N1", "0"))   # near-twins: 0 = easy, >0 = medium
        _cand_sets = build_minigrid_candidate_sets_easy(_n3, _n2, _n1)
        fr_token = fr_token + f"_easy{_n1}{_n2}{_n3}"    # e.g. easy044 (easy) / easy242 (medium)
        print(f"[easy-cands] MiniGrid candidates = {_n1} dist-1 (near-twin) + {_n2} dist-2 + {_n3} dist-3")
    else:
        _cand_sets = MINIGRID_CANDIDATE_SETS
    if unknown_fault_rate:
        print(f"[ufr] rate grid = {_grid_name} -> {fault_rate_candidates} | "
              f"diagnoser = {_variant or 'full'}")

    ml_model_name = "PPO"
    render_mode = "rgb_array"
    # Max trajectory length, per domain (keep < MAX_STATES=200). Empty 16x16: 80 is plenty.
    # SimpleCrossing 11x11 (#8, MEASURED with the trained policies at fault_rate 0.5): a fault often
    # blocks the goal so the agent wanders to the cap -> faulted trajectories are LONG (median ~163
    # states @noise0.5, ~90 @noise0.7). 80 truncated most of them; 120 keeps rich trajectories while
    # staying safely < MAX_STATES=200. Pair with the lowered 30-step floor in prepare_inputs.
    max_exec_len = {"MiniGrid_SimpleCrossing_S11N2_v0": 120}.get(domain_name, 80)
    debug_print = False

    # Flat work-unit list (fault_index, seed_index, visibility). Fixed 26 faults x num_seeds
    # instances; visibility swept inside each run. Any contiguous window is a valid task.
    UNITS = [(fi, si, vis)
             for fi in range(len(MINIGRID_FAULTS))
             for si in range(num_seeds)
             for vis in MINIGRID_VISIBILITIES]
    total_units = len(UNITS)
    if unit_end is None:
        unit_end = total_units
    unit_start = max(0, unit_start)
    unit_end = min(unit_end, total_units)
    my_units = UNITS[unit_start:unit_end]

    print(f"Running MiniGrid PO benchmark ({fr_token}) | domain={domain_name} | "
          f"noise={MINIGRID_ACTION_PROB} | fault_rate={fault_rate} | epsilon={epsilon} | "
          f"faults={len(MINIGRID_FAULTS)} x seeds={num_seeds} x vis={len(MINIGRID_VISIBILITIES)} "
          f"= {total_units} units | window=[{unit_start},{unit_end}) ({len(my_units)})\n\n")

    for u_idx, (fi, si, percent_visible_states) in enumerate(my_units, start=unit_start):
        T = MINIGRID_FAULTS[fi]
        execution_fault_mode_name = _mg_spec(T)
        candidate_specs = _cand_sets[execution_fault_mode_name]  # 10, incl. T + identity (hard or easy)
        instance_index = fi * num_seeds + si     # identifies the fixed instance (same across runs)
        instance_seed = 10 + instance_index
        dt_string = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        print(f'==== {dt_string}: UNIT {u_idx} (fault {fi} {execution_fault_mode_name}, seed {si}, '
              f'vis {percent_visible_states}, noise {MINIGRID_ACTION_PROB}, fr {fault_rate}) ====')

        output = run_NON_DETERMINSTIC_single_experiment_PO(
            domain_name=domain_name,
            ml_model_name=ml_model_name,
            render_mode=render_mode,
            max_exec_len=max_exec_len,
            debug_print=debug_print,
            execution_fault_mode_name=execution_fault_mode_name,
            instance_seed=instance_seed * SEED_BLOCK,  # block base; run_PO derives offsets
            fault_probability=fault_rate,
            percent_visible_states=percent_visible_states,
            possible_fault_mode_names=candidate_specs,
            num_candidate_fault_modes=len(candidate_specs),
            epsilon=epsilon,
            unknown_fault_rate=unknown_fault_rate,
            fault_rate_candidates=fault_rate_candidates,
            fixed_candidate_fault_modes=candidate_specs,
            use_racing=(_variant == "racing"),
            ufr_variant=(_variant if _variant in ("v1", "v1_freeze", "v2", "wwmg", "ucb", "ucb_frg", "ucb_fr", "race", "ucbv", "brute_even", "brute_length", "ucb_fr_b", "bai_fr", "ugape_fr", "ucb_fr_b_noinit", "ugape_rank", "coci_fr_b", "ugape_no_init", "brute_even_mis", "brute_even_mis_sub", "adaptive_ess", "adaptive_sumlik") else None),
        )
        if not output:
            skipped += 1
            continue

        output["epsilon"] = epsilon
        output["experiment_num"] = instance_index + 1
        output["real_fault_prob"] = fault_rate
        output["minigrid_noise"] = MINIGRID_ACTION_PROB
        output["fault_index"] = fi
        output["seed_index"] = si
        output["map_desc"] = f"{domain_name}_noise{MINIGRID_ACTION_PROB}_seed_{instance_seed}"
        output["hardcoded_policy"] = f"{domain_name}_{ml_model_name}_noise{MINIGRID_ACTION_PROB}"
        output["domain_name"] = domain_name
        output["benchmark_way"] = "minigrid_PO"
        output["execution_fault"] = execution_fault_mode_name
        records.append(output)

    if not records:
        print("No successful MiniGrid experiments produced (all trajectories failed).")
        return

    print(f"\nNumber of diagnosis runs: {len(records)} (skipped {skipped})")

    noise_tok = str(MINIGRID_ACTION_PROB).replace(".", "_")
    fr_tok = str(fault_rate).replace(".", "_")
    eps_tok = str(epsilon).replace(".", "_")
    file_path = (f"minigrid_PO_{fr_token}_noise_{noise_tok}_fr_{fr_tok}_eps_{eps_tok}"
                 f"_UNITS_{unit_start}-{unit_end}")
    # Keep per-task xlsx in an xlsx/ subfolder of the run folder, so it sits alongside logs/
    # and plots/ (run_folder/{xlsx,logs,plots}) instead of loose at the top. Exploratory racing runs
    # go under ufr_experiments/ (kept OUT of the main experimental results/ tree until validated).
    _results_root = results_root if results_root is not None else ("ufr_experiments" if _variant is not None else "experimental results")
    output_dir = _os.path.join(domain_results_dir(domain_name, run_folder, results_root=_results_root), "xlsx")
    _os.makedirs(output_dir, exist_ok=True)
    exper_write_records_to_excel_ind(records, file_path, output_dir=output_dir)
    print(f"file was written at: {output_dir}/{file_path}.xlsx")


def multiple_experiment_MiniGrid_fault_benchmark_racing(epsilon=0.04, fault_rate=0.5, num_seeds=3,
                                                        run_folder=None, unit_start=0, unit_end=None,
                                                        domain_name="MiniGrid_SimpleCrossing_S11N2_v0"):
    """UNKNOWN-fault-rate MiniGrid benchmark solved by the CONFIDENCE-BOUNDED RACING diagnoser
    (fault_identification_non_deterministic_PO_unknown_fault_rate_RACING). Same fixed benchmark as
    multiple_experiment_MiniGrid_fault_benchmark (26 faults x seeds x visibilities, static hardest-10
    candidates) -- only the diagnoser changes: it keeps ALL 100 (candidate_fault_mode x
    candidate_fault_rate) pairs but spends Monte-Carlo budget only where the confidence intervals
    still leave the ranking undecided (see references/UFR_SPEEDUP_FINDINGS.md). Always unknown-fr.
    Results go to the run_folder you pass (use a *_racing folder so they don't collide with the full
    ufr run); compare rank + traces against the full ufr on the SAME instances."""
    return multiple_experiment_MiniGrid_fault_benchmark(
        epsilon=epsilon, unknown_fault_rate=True, fault_rate=fault_rate, num_seeds=num_seeds,
        run_folder=run_folder, unit_start=unit_start, unit_end=unit_end, domain_name=domain_name,
        use_racing=True)


def single_experiment_FrozenLake_NON_DETERMINSTIC():
    # changable test settings - strong fault model intermittent faults (SIF)

    """
    frozen lake:
    0 = Left
    1 = Down
    2 = Right
    3 = Up
    [2,1,2,3] means
    [0,1,2,3] -> [2,1,2,3]
    fault mode is:
    f(Left) = Right
    all other actions behave good
    """

    global HARD_CODED_POLICY
    loaded = load_pairs_from_json("frozenlake_maps_8x8_slippery.json")
    NUM_OF_MAPS_AND_POLICIES = 12
    choosen_num = 1
    map_desc, hardcoded_policy = loaded[choosen_num]

    print_map_and_policy(map_desc, hardcoded_policy)
    print(f"map desc: {map_desc}")
    print(f"hardcoded_policy: {hardcoded_policy}")
    DOMAIN_KWARGS["FrozenLake_v1"]["desc"] = map_desc
    DOMAIN_KWARGS["FrozenLake_v1"]["is_slippery"] = True

    h_rl_models.HARD_CODED_POLICY = hardcoded_policy

    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')

        domain_name = "FrozenLake_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        # execution_fault_mode_name = "[0,1,0,3]"
        # execution_fault_mode_name = "[0,3,0,3]"
        # execution_fault_mode_name = "[0,3,0,3]"
        execution_fault_mode_name = "[0,3,2,3]"

        instance_seed = 10
        fault_probability = 0.6 # 1.0 mean Non-intermittent fault - faults always occur
        percent_visible_states = 100
        possible_fault_mode_names = [
                "[0,0,2,3]",
                "[2,1,2,3]",
                "[0,3,2,1]",
                "[0,0,0,3]",
                "[0,0,2,0]",
                "[0,1,0,0]",
                "[0,0,0,0]",
                "[0,2,2,1]",
                "[2,1,0,3]",
                "[1,0,2,3]",
                "[0,3,2,3]"
              ]

        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_NON_DETERMINSTIC_single_experiment(domain_name=domain_name,
                                                         ml_model_name=ml_model_name,
                                                         render_mode=render_mode,
                                                         max_exec_len=max_exec_len,
                                                         debug_print=debug_print,
                                                         execution_fault_mode_name=execution_fault_mode_name,
                                                         instance_seed=instance_seed,
                                                         fault_probability=fault_probability,
                                                         percent_visible_states=percent_visible_states,
                                                         possible_fault_mode_names=possible_fault_mode_names,
                                                         num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')

def single_experiment_Acrobot_SIF():
    # changable test settings - strong fault model intermittent faults (SIF)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,2,1]"
        instance_seed = 42
        fault_probability = 0.5
        percent_visible_states = 30
        possible_fault_mode_names = [
                            "[1,1,2]",
                            "[0,1,1]",
                            "[0,2,1]",
                            "[1,0,2]",
                            "[1,2,0]",
                            "[2,0,1]",
                            "[2,1,0]",
                            "[0,0,0]",
                            "[1,1,1]",
                            "[0,2,2]"
                          ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIF_single_experiment(domain_name=domain_name,
                                                         ml_model_name=ml_model_name,
                                                         render_mode=render_mode,
                                                         max_exec_len=max_exec_len,
                                                         debug_print=debug_print,
                                                         execution_fault_mode_name=execution_fault_mode_name,
                                                         instance_seed=instance_seed,
                                                         fault_probability=fault_probability,
                                                         percent_visible_states=percent_visible_states,
                                                         possible_fault_mode_names=possible_fault_mode_names,
                                                         num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Acrobot_SIFU():
    # changable test settings - strong fault model intermittent faults smart (SIFS)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU_single_experiment(domain_name=domain_name,
                                                          ml_model_name=ml_model_name,
                                                          render_mode=render_mode,
                                                          max_exec_len=max_exec_len,
                                                          debug_print=debug_print,
                                                          execution_fault_mode_name=execution_fault_mode_name,
                                                          instance_seed=instance_seed,
                                                          fault_probability=fault_probability,
                                                          percent_visible_states=percent_visible_states,
                                                          possible_fault_mode_names=possible_fault_mode_names,
                                                          num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Acrobot_SIFU2():
    # changable test settings - strong fault model intermittent faults upgraded 2 (SIFU2)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU2_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Acrobot_SIFU3():
    # changable test settings - strong fault model intermittent faults upgraded 3 (SIFU3)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU3_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Acrobot_SIFU4():
    # changable test settings - strong fault model intermittent faults upgraded 4 (SIFU4)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU4_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Acrobot_SIFU5():
    # changable test settings - strong fault model intermittent faults upgraded 5 (SIFU5)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU5_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Acrobot_SIFU6():
    # changable test settings - strong fault model intermittent faults upgraded 6 (SIFU6)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU6_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Acrobot_SIFU7():
    # changable test settings - strong fault model intermittent faults upgraded 7 (SIFU7)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU7_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Acrobot_SIFU8():
    # changable test settings - strong fault model intermittent faults upgraded 8 (SIFU8)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 1
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Acrobot_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU8_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


# =================================================================================================
# =========================================== CartPole ============================================
# =================================================================================================
def single_experiment_CartPole_W():
    # changable test settings - weak fault model (W)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = []
        num_candidate_fault_modes = 0
        diagnosis_runtime_ms = run_W_single_experiment(domain_name=domain_name,
                                                       ml_model_name=ml_model_name,
                                                       render_mode=render_mode,
                                                       max_exec_len=max_exec_len,
                                                       debug_print=debug_print,
                                                       execution_fault_mode_name=execution_fault_mode_name,
                                                       instance_seed=instance_seed,
                                                       fault_probability=fault_probability,
                                                       percent_visible_states=percent_visible_states,
                                                       possible_fault_mode_names=possible_fault_mode_names,
                                                       num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SN():
    # changable test settings - strong fault model non-intermittent faults (SN)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SN_single_experiment(domain_name=domain_name,
                                                        ml_model_name=ml_model_name,
                                                        render_mode=render_mode,
                                                        max_exec_len=max_exec_len,
                                                        debug_print=debug_print,
                                                        execution_fault_mode_name=execution_fault_mode_name,
                                                        instance_seed=instance_seed,
                                                        fault_probability=fault_probability,
                                                        percent_visible_states=percent_visible_states,
                                                        possible_fault_mode_names=possible_fault_mode_names,
                                                        num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SIF():
    # changable test settings - strong fault model intermittent faults (SIF)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SIF_single_experiment(domain_name=domain_name,
                                                         ml_model_name=ml_model_name,
                                                         render_mode=render_mode,
                                                         max_exec_len=max_exec_len,
                                                         debug_print=debug_print,
                                                         execution_fault_mode_name=execution_fault_mode_name,
                                                         instance_seed=instance_seed,
                                                         fault_probability=fault_probability,
                                                         percent_visible_states=percent_visible_states,
                                                         possible_fault_mode_names=possible_fault_mode_names,
                                                         num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SIFU():
    # changable test settings - strong fault model intermittent faults smart (SIFS)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SIFU_single_experiment(domain_name=domain_name,
                                                          ml_model_name=ml_model_name,
                                                          render_mode=render_mode,
                                                          max_exec_len=max_exec_len,
                                                          debug_print=debug_print,
                                                          execution_fault_mode_name=execution_fault_mode_name,
                                                          instance_seed=instance_seed,
                                                          fault_probability=fault_probability,
                                                          percent_visible_states=percent_visible_states,
                                                          possible_fault_mode_names=possible_fault_mode_names,
                                                          num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SIFU2():
    # changable test settings - strong fault model intermittent faults upgraded 2 (SIFU2)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SIFU2_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SIFU3():
    # changable test settings - strong fault model intermittent faults upgraded 3 (SIFU3)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SIFU3_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SIFU4():
    # changable test settings - strong fault model intermittent faults upgraded 4 (SIFU4)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SIFU4_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SIFU5():
    # changable test settings - strong fault model intermittent faults upgraded 5 (SIFU5)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SIFU5_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SIFU6():
    # changable test settings - strong fault model intermittent faults upgraded 6 (SIFU6)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SIFU6_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SIFU7():
    # changable test settings - strong fault model intermittent faults upgraded 7 (SIFU7)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SIFU7_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_CartPole_SIFU8():
    # changable test settings - strong fault model intermittent faults upgraded 8 (SIFU8)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "CartPole_v1"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0]",
            "[1,1]",
            "[1,0]"
        ]
        num_candidate_fault_modes = 3
        diagnosis_runtime_ms = run_SIFU8_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


# =================================================================================================
# ========================================== MountainCar ==========================================
# =================================================================================================
def single_experiment_MountainCar_W():
    # changable test settings - weak fault model (W)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = []
        num_candidate_fault_modes = 0
        diagnosis_runtime_ms = run_W_single_experiment(domain_name=domain_name,
                                                       ml_model_name=ml_model_name,
                                                       render_mode=render_mode,
                                                       max_exec_len=max_exec_len,
                                                       debug_print=debug_print,
                                                       execution_fault_mode_name=execution_fault_mode_name,
                                                       instance_seed=instance_seed,
                                                       fault_probability=fault_probability,
                                                       percent_visible_states=percent_visible_states,
                                                       possible_fault_mode_names=possible_fault_mode_names,
                                                       num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SN():
    # changable test settings - strong fault model non-intermittent faults (SN)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SN_single_experiment(domain_name=domain_name,
                                                        ml_model_name=ml_model_name,
                                                        render_mode=render_mode,
                                                        max_exec_len=max_exec_len,
                                                        debug_print=debug_print,
                                                        execution_fault_mode_name=execution_fault_mode_name,
                                                        instance_seed=instance_seed,
                                                        fault_probability=fault_probability,
                                                        percent_visible_states=percent_visible_states,
                                                        possible_fault_mode_names=possible_fault_mode_names,
                                                        num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SIF():
    # changable test settings - strong fault model intermittent faults (SIF)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIF_single_experiment(domain_name=domain_name,
                                                         ml_model_name=ml_model_name,
                                                         render_mode=render_mode,
                                                         max_exec_len=max_exec_len,
                                                         debug_print=debug_print,
                                                         execution_fault_mode_name=execution_fault_mode_name,
                                                         instance_seed=instance_seed,
                                                         fault_probability=fault_probability,
                                                         percent_visible_states=percent_visible_states,
                                                         possible_fault_mode_names=possible_fault_mode_names,
                                                         num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SIFU():
    # changable test settings - strong fault model intermittent faults (SIFS)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU_single_experiment(domain_name=domain_name,
                                                          ml_model_name=ml_model_name,
                                                          render_mode=render_mode,
                                                          max_exec_len=max_exec_len,
                                                          debug_print=debug_print,
                                                          execution_fault_mode_name=execution_fault_mode_name,
                                                          instance_seed=instance_seed,
                                                          fault_probability=fault_probability,
                                                          percent_visible_states=percent_visible_states,
                                                          possible_fault_mode_names=possible_fault_mode_names,
                                                          num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SIFU2():
    # changable test settings - strong fault model intermittent faults upgraded 2 (SIFU2)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU2_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SIFU3():
    # changable test settings - strong fault model intermittent faults upgraded 3 (SIFU3)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU3_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SIFU4():
    # changable test settings - strong fault model intermittent faults upgraded 4 (SIFU4)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU4_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SIFU5():
    # changable test settings - strong fault model intermittent faults upgraded 5 (SIFU5)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU5_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SIFU6():
    # changable test settings - strong fault model intermittent faults upgraded 6 (SIFU6)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU6_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SIFU7():
    # changable test settings - strong fault model intermittent faults upgraded 7 (SIFU7)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU7_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_MountainCar_SIFU8():
    # changable test settings - strong fault model intermittent faults upgraded 8 (SIFU8)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "MountainCar_v0"
        ml_model_name = "DQN"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[1,1,2]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[1,1,2]",
            "[0,1,1]",
            "[0,2,1]",
            "[1,0,2]",
            "[1,2,0]",
            "[2,0,1]",
            "[2,1,0]",
            "[0,0,0]",
            "[1,1,1]",
            "[2,2,2]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU8_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


# =================================================================================================
# ============================================= Taxi ==============================================
# =================================================================================================
def single_experiment_Taxi_W():
    # changable test settings - weak fault model (W)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = []
        num_candidate_fault_modes = 0
        diagnosis_runtime_ms = run_W_single_experiment(domain_name=domain_name,
                                                       ml_model_name=ml_model_name,
                                                       render_mode=render_mode,
                                                       max_exec_len=max_exec_len,
                                                       debug_print=debug_print,
                                                       execution_fault_mode_name=execution_fault_mode_name,
                                                       instance_seed=instance_seed,
                                                       fault_probability=fault_probability,
                                                       percent_visible_states=percent_visible_states,
                                                       possible_fault_mode_names=possible_fault_mode_names,
                                                       num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SN():
    # changable test settings - strong fault model non-intermittent faults (SN)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SN_single_experiment(domain_name=domain_name,
                                                        ml_model_name=ml_model_name,
                                                        render_mode=render_mode,
                                                        max_exec_len=max_exec_len,
                                                        debug_print=debug_print,
                                                        execution_fault_mode_name=execution_fault_mode_name,
                                                        instance_seed=instance_seed,
                                                        fault_probability=fault_probability,
                                                        percent_visible_states=percent_visible_states,
                                                        possible_fault_mode_names=possible_fault_mode_names,
                                                        num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SIF():
    # changable test settings - strong fault model intermittent faults (SIF)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIF_single_experiment(domain_name=domain_name,
                                                         ml_model_name=ml_model_name,
                                                         render_mode=render_mode,
                                                         max_exec_len=max_exec_len,
                                                         debug_print=debug_print,
                                                         execution_fault_mode_name=execution_fault_mode_name,
                                                         instance_seed=instance_seed,
                                                         fault_probability=fault_probability,
                                                         percent_visible_states=percent_visible_states,
                                                         possible_fault_mode_names=possible_fault_mode_names,
                                                         num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SIFU():
    # changable test settings - strong fault model intermittent faults (SIFS)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU_single_experiment(domain_name=domain_name,
                                                          ml_model_name=ml_model_name,
                                                          render_mode=render_mode,
                                                          max_exec_len=max_exec_len,
                                                          debug_print=debug_print,
                                                          execution_fault_mode_name=execution_fault_mode_name,
                                                          instance_seed=instance_seed,
                                                          fault_probability=fault_probability,
                                                          percent_visible_states=percent_visible_states,
                                                          possible_fault_mode_names=possible_fault_mode_names,
                                                          num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SIFU2():
    # changable test settings - strong fault model intermittent faults upgraded 2 (SIFU2)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU2_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SIFU3():
    # changable test settings - strong fault model intermittent faults upgraded 3 (SIFU3)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU3_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SIFU4():
    # changable test settings - strong fault model intermittent faults upgraded 4 (SIFU4)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU4_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SIFU5():
    # changable test settings - strong fault model intermittent faults upgraded 5 (SIFU5)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU5_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SIFU6():
    # changable test settings - strong fault model intermittent faults upgraded 6 (SIFU6)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU6_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SIFU7():
    # changable test settings - strong fault model intermittent faults upgraded 7 (SIFU7)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU7_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')


def single_experiment_Taxi_SIFU8():
    # changable test settings - strong fault model intermittent faults upgraded 8 (SIFU8)
    diagnosis_runtimes_ms = []

    NUM_TRIES = 10
    for i in range(NUM_TRIES):
        now = datetime.now()
        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
        print(f'{dt_string}: try {i}/{NUM_TRIES}')
        domain_name = "Taxi_v3"
        ml_model_name = "PPO"                         # "PPO", "DQN"
        render_mode = "rgb_array"                     # "human", "rgb_array"
        max_exec_len = 200
        debug_print = False
        execution_fault_mode_name = "[0,0,2,3,4,5]"
        instance_seed = 42
        fault_probability = 1.0
        percent_visible_states = 100
        possible_fault_mode_names = [
            "[0,0,2,3,4,5]",
            "[0,1,0,3,4,5]",
            "[0,1,2,0,4,5]",
            "[0,1,2,3,0,5]",
            "[0,1,2,3,4,0]",
            "[0,2,1,3,4,5]",
            "[0,3,2,1,4,5]",
            "[0,4,2,3,1,5]",
            "[0,5,2,3,4,1]",
            "[1,0,2,3,4,5]"
        ]
        num_candidate_fault_modes = 10
        diagnosis_runtime_ms = run_SIFU8_single_experiment(domain_name=domain_name,
                                                           ml_model_name=ml_model_name,
                                                           render_mode=render_mode,
                                                           max_exec_len=max_exec_len,
                                                           debug_print=debug_print,
                                                           execution_fault_mode_name=execution_fault_mode_name,
                                                           instance_seed=instance_seed,
                                                           fault_probability=fault_probability,
                                                           percent_visible_states=percent_visible_states,
                                                           possible_fault_mode_names=possible_fault_mode_names,
                                                           num_candidate_fault_modes=num_candidate_fault_modes)
        diagnosis_runtimes_ms.append(diagnosis_runtime_ms)

    for e in diagnosis_runtimes_ms:
        print(math.floor(e))
    print(f'avg duration in ms: {math.floor(sum(diagnosis_runtimes_ms) / len(diagnosis_runtimes_ms))}')

