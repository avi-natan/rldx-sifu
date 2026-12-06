import copy
import math
import random
import time
from datetime import datetime

import xlsxwriter

from h_common import read_json_data
from h_consts import SEED_BLOCK, FAULT_OFFSET, MASK_OFFSET, CANDIDATE_OFFSET, SIMULATION_OFFSET
from h_fault_model_generator import FaultModelGeneratorDiscrete
from p_diagnosers import diagnosers, SIF, SN, W, SIFU, SIFU2, SIFU3, SIFU4, SIFU5, SIFU6, SIFU7, SIFU8, \
    fault_identification_non_deterministic_FO, fault_identification_non_deterministic_PO, \
    fault_identification_non_deterministic_PO_unknown_fault_rate, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_RACING, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_V1, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_V1_FREEZE, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_V2, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_WWMG, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FRG, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_RACE, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_UCBV, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_LENGTH, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR_B, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_BAI_FR, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_UGAPE_FR, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR_B_NOINIT, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_UGAPE_RANK, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_COCI_FR_B, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_UGAPE_NO_INIT, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS_SUB, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS_ADAPTIVE_ESS, \
    fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS_ADAPTIVE_SUMLIK
from p_executor import execute


# separating trajectory to actions and states
def separate_trajectory(trajectory_execution, debug_print=False):
    registered_actions = []
    observations = []
    for i in range(len(trajectory_execution)):
        if i % 2 == 1:
            registered_actions.append(trajectory_execution[i])
        else:
            observations.append(trajectory_execution[i])
    if len(registered_actions) == len(observations):
        registered_actions = registered_actions[:-1]

    if debug_print:
        print(f"real observations {observations}")
        print(f"real actions {registered_actions}")
    return registered_actions, observations

"""
import math
import random

def generate_observation_mask(observations_length, percent_visible_states, seed):
    rng = random.Random(seed)   # local RNG, isolated

    mask = [0] * observations_length
    ones = math.floor((observations_length - 2) * percent_visible_states / 100.0)

    indices = rng.sample(range(1, observations_length - 1), ones)

    for i in indices:
        mask[i] = 1

    mask[0] = 1
    mask[-1] = 1

    return [i for i, v in enumerate(mask) if v == 1]
"""
def generate_observation_mask(observations_length, percent_visible_states, seed=42):
    rng = random.Random(seed)

    mask = [0] * observations_length
    ones = math.floor((observations_length - 2) * percent_visible_states / 100.0)
    indices = rng.sample(range(1, observations_length - 1), ones)

    for i in indices:
        mask[i] = 1
    mask[0] = 1
    mask[len(mask) - 1] = 1
    observation_mask = []
    for i in range(len(mask)):
        if mask[i] == 1:
            observation_mask.append(i)
    return observation_mask


def calculate_largest_hidden_gap(observation_mask):
    largest_hidden_gap = 0
    for i in range(1, len(observation_mask)):
        largest_hidden_gap = max(largest_hidden_gap, observation_mask[i] - observation_mask[i - 1] - 1)
    return largest_hidden_gap


def mask_states(observations, observation_mask):
    masked_observations = [None] * len(observations)
    for i in observation_mask:
        masked_observations[i] = copy.deepcopy(observations[i])
    return masked_observations


def single_experiment_prepare_inputs(domain_name,
                                     ml_model_name,
                                     render_mode,
                                     max_exec_len,
                                     debug_print,
                                     execution_fault_mode_name,
                                     instance_seed,
                                     fault_probability):
    # ### initialize fault model generator
    fault_mode_generator = FaultModelGeneratorDiscrete()

    # ### execute to get trajectory
    trajectory_execution = []
    faulty_actions_indices = []
    while len(faulty_actions_indices) == 0:
        # Legacy path passes the SMALL seed; resolve the block base here so execute()
        # (which no longer multiplies internally) reseeds the env at slot 0 as before.
        trajectory_execution, faulty_actions_indices = execute(domain_name,
                                                               debug_print,
                                                               execution_fault_mode_name,
                                                               instance_seed * SEED_BLOCK,
                                                               fault_probability,
                                                               render_mode,
                                                               ml_model_name,
                                                               fault_mode_generator,
                                                               max_exec_len)

    # ### separating trajectory to actions and states
    registered_actions, observations = separate_trajectory(trajectory_execution)

    return fault_mode_generator, trajectory_execution, faulty_actions_indices, registered_actions, observations


def single_experiment_prepare_inputs_non_determinstic(domain_name,
                                     ml_model_name,
                                     render_mode,
                                     max_exec_len,
                                     debug_print,
                                     execution_fault_mode_name,
                                     instance_seed,
                                     fault_probability):

    # ### initialize fault model generator
    fault_mode_generator = FaultModelGeneratorDiscrete()

    # ### execute to get trajectory
    # Minimum trajectory length is domain-aware: Taxi episodes terminate on
    # successful delivery (~13-30 steps), so the FrozenLake-tuned 60 rejects most
    # valid Taxi runs. Use a smaller floor for Taxi (still long enough for gaps).
    # SimpleCrossing (#8, measured): faulted trajectories that reach the goal can be short (~30 states
    # @noise0.7); the FrozenLake-tuned 60 dropped ~29% of noise-0.7 instances. 30 keeps them (a valid,
    # if hard, PO instance) without biasing the benchmark toward only the goal-blocking faults.
    MIN_TRAJECTORY_LEN = {"Taxi_v4": 25, "MiniGrid_SimpleCrossing_S11N2_v0": 30}.get(domain_name, 60)

    trajectory_execution = []
    faulty_actions_indices = []
    # Firing sweep: env stays at slot 0 (instance_seed) so the geometry is fixed; only the
    # fault-firing seed advances through the window [FAULT_OFFSET, SIMULATION_OFFSET). Take
    # the FIRST offset where the fault actually fires AND the trajectory is long enough; if
    # the whole window is exhausted without a firing, drop this seed (return empty).
    fault_offset = FAULT_OFFSET
    while True:
        trajectory_execution, faulty_actions_indices = execute(domain_name,
                                                               debug_print,
                                                               execution_fault_mode_name,
                                                               instance_seed,
                                                               fault_probability,
                                                               render_mode,
                                                               ml_model_name,
                                                               fault_mode_generator,
                                                               max_exec_len,
                                                               fault_seed_offset=fault_offset)
        if len(faulty_actions_indices) > 0 and len(trajectory_execution) >= MIN_TRAJECTORY_LEN:
            break
        fault_offset += 1
        if fault_offset >= SIMULATION_OFFSET:
            print(f"fault never fired in {SIMULATION_OFFSET - FAULT_OFFSET} tries -> dropping seed")
            return [], [], [], [], []


    # ### separating trajectory to actions and states
    registered_actions, observations = separate_trajectory(trajectory_execution)

    return fault_mode_generator, trajectory_execution, faulty_actions_indices, registered_actions, observations


def prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator, seed=None):
    # seed=None keeps legacy behaviour (global RNG); pass instance_seed for a reproducible,
    # per-instance candidate draw + shuffle.
    rng = random.Random(seed) if seed is not None else random
    if num_candidate_fault_modes == 0:
        candidate_fault_mode_names = []
    else:
        candidate_fault_mode_names = [execution_fault_mode_name]
        rest = copy.deepcopy(possible_fault_mode_names)
        rest.remove(execution_fault_mode_name)
        i = 0
        while i < num_candidate_fault_modes - 1:
            fmr = rng.choice(rest)
            candidate_fault_mode_names.append(fmr)
            rest.remove(fmr)
            i += 1
    fault_modes = {}
    for fmr in candidate_fault_mode_names:
        fm = fault_mode_generator.generate_fault_model(fmr)
        fault_modes[fmr] = fm

    l = list(fault_modes.items())
    rng.shuffle(l)
    fault_modes = dict(l)
    return fault_modes


def rank_diagnoses_WFM(raw_output, registered_actions, debug_print):
    # TODO think about more sophisticated ranking elgorithm
    ranking_start_time = time.time()
    G = raw_output['diagnoses']
    # diagnoses = []
    # ranks = []

    diagnoses = G
    ranks = [0] * len(diagnoses)

    ranking_end_time = time.time()
    ranking_runtime_sec = ranking_end_time - ranking_start_time
    ranking_runtime_ms = ranking_runtime_sec * 1000

    output = {
        "diagnoses": diagnoses,
        "init_rt_sec": raw_output["init_rt_sec"],
        "init_rt_ms": raw_output["init_rt_ms"],
        "diag_rt_sec": raw_output["diag_rt_sec"],
        "diag_rt_ms": raw_output["diag_rt_ms"],
        "totl_rt_sec": raw_output["totl_rt_sec"],
        "totl_rt_ms": raw_output["totl_rt_ms"],
        "G_max_size": raw_output['G_max_size'],
        "diagnosis_actions": [],
        "ranks": ranks,
        "rank_rt_sec": ranking_runtime_sec,
        "rank_rt_ms": ranking_runtime_ms,
        "cmpl_rt_sec": raw_output["totl_rt_sec"] + ranking_runtime_sec,
        "cmpl_rt_ms": raw_output["totl_rt_ms"] + ranking_runtime_ms
    }
    return output


def rank_diagnoses_SFM(raw_output, registered_actions, debug_print):
    ranking_start_time = time.time()
    G = raw_output['diagnoses']
    diagnoses = []
    diagnosis_actions = []
    ranks = []

    for key_j in G:
        actions_j = G[key_j][1]
        num_actual_faults = 0
        for i in range(len(actions_j)):
            if actions_j[i] is not None:
                if registered_actions[i] != actions_j[i]:
                    num_actual_faults += 1

        num_potential_faults = 0
        for i in range(len(actions_j)):
            if actions_j[i] is not None:
                a = registered_actions[i]
                fa = G[key_j][0](a)
                if a != fa:
                    num_potential_faults += 1

        if debug_print:
            print(f'num_actual_faults / num_potential_faults: {num_actual_faults} / {num_potential_faults}')

        if num_potential_faults == 0:
            rank = 1.0
        else:
            rank = num_actual_faults * 1.0 / num_potential_faults

        k_j = key_j.split('_')[0]
        if k_j not in diagnoses:
            diagnoses.append(k_j)
            diagnosis_actions.append(actions_j)
            ranks.append(rank)

    zipped_lists = zip(diagnoses, diagnosis_actions, ranks)
    sorted_zipped_lists = sorted(zipped_lists, key=lambda x: x[-1], reverse=True)
    diagnoses, diagnosis_actions, ranks = zip(*sorted_zipped_lists)

    ranking_end_time = time.time()
    ranking_runtime_sec = ranking_end_time - ranking_start_time
    ranking_runtime_ms = ranking_runtime_sec * 1000

    output = {
        "diagnoses": diagnoses,
        "init_rt_sec": raw_output["init_rt_sec"],
        "init_rt_ms": raw_output["init_rt_ms"],
        "diag_rt_sec": raw_output["diag_rt_sec"],
        "diag_rt_ms": raw_output["diag_rt_ms"],
        "totl_rt_sec": raw_output["totl_rt_sec"],
        "totl_rt_ms": raw_output["totl_rt_ms"],
        "G_max_size": raw_output['G_max_size'],
        "diagnosis_actions": diagnosis_actions,
        "ranks": ranks,
        "rank_rt_sec": ranking_runtime_sec,
        "rank_rt_ms": ranking_runtime_ms,
        "cmpl_rt_sec": raw_output["totl_rt_sec"] + ranking_runtime_sec,
        "cmpl_rt_ms": raw_output["totl_rt_ms"] + ranking_runtime_ms
    }
    print(f"final diagnoses: {diagnoses}")


    return output


def prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                   render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                   candidate_fault_modes, output, diagnoser, longest_hidden_state_sequence):

    record = {
        "domain_name": domain_name,
        "debug_print": debug_print,
        "execution_fault_mode_name": execution_fault_mode_name,
        "instance_seed": instance_seed,
        "fault_probability": fault_probability,
        "percent_visible_states": percent_visible_states,
        "possible_fault_mode_names": possible_fault_mode_names,
        "num_candidate_fault_modes": num_candidate_fault_modes,
        "render_mode": render_mode,
        "ml_model_name": ml_model_name,
        "max_exec_len": max_exec_len,
        "trajectory_execution": trajectory_execution,
        "faulty_actions_indices": faulty_actions_indices,
        "registered_actions": registered_actions,
        "observations": observations,
        "observation_mask": observation_mask,
        "masked_observations": masked_observations,
        "candidate_fault_modes": list(candidate_fault_modes.keys()),
        "output": output,
        "diagnoser": diagnoser,
        "longest_hidden_state_sequence": longest_hidden_state_sequence
    }
    return record


def get_ordinal_rank(diagnoses, ranks, d):
    index_d = diagnoses.index(d)
    rank_d = ranks[index_d]

    unique_ranks_set = set(ranks)
    unique_ranks_list = sorted(list(unique_ranks_set), reverse=True)

    res = unique_ranks_list.index(rank_d)
    return res




import os
import json
import xlsxwriter

def _cell_value(v):
    """Convert any Python value to something Excel-friendly."""
    if v is None:
        return ""
    if isinstance(v, (int, float, bool, str)):
        return v
    # for lists/dicts/np types/objects -> stable string
    try:
        return json.dumps(v, ensure_ascii=False)
    except Exception:
        return str(v)

def domain_results_dir(domain_name, run_folder=None, results_root="experimental results"):
    """Output dir for a run: '<results_root>/<domain>/<run_folder or "general">'.

    Always groups results by domain; within a domain, a run_folder (passed from
    main) keeps a batch's files together, else they land in a shared 'general'.
    results_root defaults to 'experimental results'; exploratory ufr-speedup runs
    (racing, etc.) pass 'ufr_experiments' so they stay out of the main results tree.
    """
    return os.path.join(results_root, domain_name, run_folder if run_folder else "general")


def exper_write_records_to_excel_ind(records, experimental_filename, preferred_key_order=None, output_dir="experimental results/100_experiments"):

    """
    Writes records (list[dict]) to an xlsx table without relying on fixed key names.

    preferred_key_order: optional list of keys to appear first (if present).
    """

    if not records:
        raise ValueError("records is empty")

    # collect all keys used across records
    all_keys = set()
    for r in records:
        if not isinstance(r, dict):
            raise TypeError(f"Each record must be dict, got {type(r)}")
        all_keys.update(r.keys())

    preferred_key_order = preferred_key_order or []
    preferred = [k for k in preferred_key_order if k in all_keys]
    remaining = sorted([k for k in all_keys if k not in set(preferred)])

    keys = preferred + remaining

    # columns for xlsxwriter table
    columns = [{"header": k} for k in keys]

    # rows aligned to columns
    rows = []
    for r in records:
        rows.append([_cell_value(r.get(k, "")) for k in keys])

    # output path
    os.makedirs(output_dir, exist_ok=True)
    safe_name = experimental_filename.replace("/", "_").replace("\\", "_")
    out_path = os.path.join(output_dir, f"{safe_name}.xlsx")

    workbook = xlsxwriter.Workbook(out_path)
    worksheet = workbook.add_worksheet("results")

    # add table (xlsxwriter table end row/col are inclusive)
    worksheet.add_table(
        0, 0,
        len(rows), len(columns) - 1,
        {"data": rows, "columns": columns}
    )

    workbook.close()
    return out_path

def exper_100_write_records_to_excel(records, experimental_filename):

    columns = [
        {'header': '01_experiment_num'},
        {'header': '02_percent_visible_states'},
        {'header': '03_fault_probability'},
        {'header': '04_diagnosis_run_time_ms'},
        {'header': '05_diagnosis_run_time_sec'},
        {'header': '06_contains_real_diagnosis'},
        {'header': '07_time_always_increasing'},
        {'header': '08_time_increases_between_start_and_end'},
        {'header': '09_diagnosis'},
        {'header': '10_execution_fault_mode_name'},
        {'header': '11_candidate_fault_modes'},
        {'header': '12_domain_name'},
        {'header': '13_instance_seed'},
        {'header': '14_observations'},
        {'header': '15_map_desc'},
        {'header': '16_hardcoded_policy'}
    ]

    rows = []
    for i in range(len(records)):
        record_i = records[i]
        row = [
            int(record_i['experiment_num']),
            int(record_i['percent_visible_states']),
            float(record_i['fault_probability']),
            float(record_i['diagnosis_run_time_ms']),
            float(record_i['diagnosis_run_time_sec']),
            str(record_i['contains_real_diagnosis']),
            str(record_i['time_always_increasing']),
            str(record_i['time_increases_between_start_and_end']),
            str(record_i['diagnosis']),
            str(record_i['execution_fault_mode_name']),
            str(record_i['candidate_fault_modes']),
            str(record_i['domain_name']),
            str(record_i['instance_seed']),
            str(record_i['observations']),
            str(record_i['map_desc']),
            str(record_i['hardcoded_policy'])
        ]

        rows.append(row)
    workbook = xlsxwriter.Workbook(f"experimental results/100_experiments/{experimental_filename.replace('/', '_')}.xlsx")
    worksheet = workbook.add_worksheet('results')
    worksheet.add_table(0, 0, len(rows), len(columns) - 1, {'data': rows, 'columns': columns})
    workbook.close()


def write_records_to_excel(records, experimental_filename):
    columns = [
        {'header': '01_i_domain_name'},
        {'header': '02_i_execution_fault_mode_name'},
        {'header': '03_i_fault_probability'},
        {'header': '04_i_instance_seed'},
        {'header': '05_O_faulty_actions_indices'},
        {'header': '06_O_num_faulty_actions'},
        {'header': '07_O_registered_actions'},
        {'header': '08_O_execution_length'},
        {'header': '09_O_observations'},
        {'header': '10_i_percent_visible_states'},
        {'header': '11_O_observation_mask'},
        {'header': '12_O_num_visible_states'},
        {'header': '13_O_longest_hidden_state_sequence'},
        {'header': '14_O_masked_observations'},
        {'header': '15_i_num_candidate_fault_modes'},
        {'header': '16_O_candidate_fault_modes'},
        {'header': '17_i_diagnoser'},
        {'header': '18_O_diagnoses'},
        {'header': '19_O_ranks'},
        {'header': '20_O_num_diagnoses'},
        {'header': '21_O_correct_diagnosis_rank'},
        {'header': '22_O_init_rt_sec'},
        {'header': '23_O_init_rt_ms'},
        {'header': '24_O_diag_rt_sec'},
        {'header': '25_O_diag_rt_ms'},
        {'header': '26_O_totl_rt_sec'},
        {'header': '27_O_totl_rt_ms'},
        {'header': '28_O_rank_rt_sec'},
        {'header': '29_O_rank_rt_ms'},
        {'header': '30_O_cmpl_rt_sec'},
        {'header': '31_O_cmpl_rt_ms'},
        {'header': '32_O_G_max_size'},
        {'header': '33_O_diagnosis_actions'}
    ]
    rows = []
    for i in range(len(records)):
        record_i = records[i]
        row = [
            record_i['domain_name'],  # 01_i_domain_name
            record_i['execution_fault_mode_name'],  # 02_i_execution_fault_mode_name
            float(record_i['fault_probability']),  # 03_i_fault_probability
            record_i['instance_seed'],  # 04_i_instance_seed
            str(record_i['faulty_actions_indices']),  # 05_O_faulty_actions_indices
            len(record_i['faulty_actions_indices']),  # 06_O_len_faulty_actions_indices
            str(record_i['registered_actions']),  # 07_O_registered_actions
            len(record_i['registered_actions']),  # 08_O_len_registered_actions
            str(record_i['observations']),  #if record_i['debug_print'] else 'Omitted',  09_O_observations
            record_i['percent_visible_states'],  # 10_i_percent_visible_states
            str(record_i['observation_mask']),  # 11_O_observation_mask
            len(record_i['observation_mask']),  # 12_O_num_visible_states
            record_i['longest_hidden_state_sequence'],  # 13_O_longest_hidden_state_sequence
            str(record_i['masked_observations']) if record_i['diagnoser'] in {"SIF"} else 'Omitted',  # 14_O_masked_observations
            record_i['num_candidate_fault_modes'],  # 15_i_num_candidate_fault_modes
            str(record_i['candidate_fault_modes']),  # 16_O_candidate_fault_modes
            record_i['diagnoser'],  # 17_i_diagnoser
            str(list(record_i['output']['diagnoses'])),  # 18_O_diagnoses
            str(list(record_i['output']['ranks'])),  # 19_O_ranks
            len(record_i['output']['diagnoses']),  # 20_O_num_diagnoses
            get_ordinal_rank(list(record_i['output']['diagnoses']), list(record_i['output']['ranks']), record_i['execution_fault_mode_name']) if record_i['diagnoser'] in {"SN", "SIF", "SIFU", "SIFU2", "SIFU3", "SIFU4", "SIFU5", "SIFU6", "SIFU7", "SIFU8"} else "Irrelevant",  # 21_O_correct_diagnosis_rank
            record_i['output']['init_rt_sec'],  # 22_O_init_rt_sec
            record_i['output']['init_rt_ms'],  # 23_O_init_rt_ms
            record_i['output']['diag_rt_sec'],  # 24_O_diag_rt_sec
            record_i['output']['diag_rt_ms'],  # 25_O_diag_rt_ms
            record_i['output']['totl_rt_sec'],  # 26_O_totl_rt_sec
            record_i['output']['totl_rt_ms'],  # 27_O_totl_rt_ms
            record_i['output']['rank_rt_sec'],  # 28_O_rank_rt_sec
            record_i['output']['rank_rt_ms'],  # 29_O_rank_rt_ms
            record_i['output']['cmpl_rt_sec'],  # 30_O_cmpl_rt_sec
            record_i['output']['cmpl_rt_ms'],  # 31_O_cmpl_rt_ms
            record_i['output']['G_max_size'] if record_i['diagnoser'] in {"SIF", "SIFU", "SIFU2", "SIFU3", "SIFU4", "SIFU5", "SIFU6", "SIFU7", "SIFU8"} else "Irrelevant",  # 32_O_G_max_size
            str(list(record_i['output']['diagnosis_actions'])) if record_i['diagnoser'] in {"SIF"} else "Irrelevant"  # 33_O_diagnosis_actions
        ]
        rows.append(row)
    workbook = xlsxwriter.Workbook(f"experimental results/100_experiments/{experimental_filename.replace('/', '_')}.xlsx")
    worksheet = workbook.add_worksheet('results')
    worksheet.add_table(0, 0, len(rows), len(columns) - 1, {'data': rows, 'columns': columns})
    workbook.close()


def run_W_single_experiment(domain_name,
                            ml_model_name,
                            render_mode,
                            max_exec_len,
                            debug_print,
                            execution_fault_mode_name,
                            instance_seed,
                            fault_probability,
                            percent_visible_states,
                            possible_fault_mode_names,
                            num_candidate_fault_modes
                            ):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run W
    raw_output = W(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_WFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, [], 0,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            {}, output, "W", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_W")

    return raw_output["diag_rt_ms"]


def run_SN_single_experiment(domain_name,
                             ml_model_name,
                             render_mode,
                             max_exec_len,
                             debug_print,
                             execution_fault_mode_name,
                             instance_seed,
                             fault_probability,
                             percent_visible_states,
                             possible_fault_mode_names,
                             num_candidate_fault_modes):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SN
    raw_output = SN(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SN", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SN")

    return raw_output["diag_rt_ms"]


def run_NON_DETERMINSTIC_single_experiment_FO(domain_name,
                              ml_model_name,
                              render_mode,
                              max_exec_len,
                              debug_print,
                              execution_fault_mode_name,
                              instance_seed,
                              fault_probability,
                              percent_visible_states,
                              possible_fault_mode_names,
                              num_candidate_fault_modes,
                              multi_experiment=False):
    #### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs_non_determinstic(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    if not trajectory_execution:
        print(f"creating trajectory failed for {execution_fault_mode_name} and fault rate {fault_probability}")
        return

    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    # instance_seed is the block base; mask uses slot MASK_OFFSET (disjoint from trajectory).
    observation_mask = generate_observation_mask(len(observations), percent_visible_states, seed=instance_seed + MASK_OFFSET)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator, seed=instance_seed + CANDIDATE_OFFSET)

    # ### run SIF
    raw_output = fault_identification_non_deterministic_FO(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)
    execution_fault_in_top1 = execution_fault_mode_name in [fault for fault, _ in raw_output["sorted_faults"][:1]]
    execution_fault_in_top2 = execution_fault_mode_name in [fault for fault, _ in raw_output["sorted_faults"][:2]]
    execution_fault_in_top3 = execution_fault_mode_name in [fault for fault, _ in raw_output["sorted_faults"][:3]]



    # raw_output["sorted_faults"] is list[(fault_key, score)], best-first
    sorted_faults = raw_output["sorted_faults"]

    # Find rank (1-based). If not found, rank=None
    real_rank = None
    real_score = None
    for idx, (fault_key, score) in enumerate(sorted_faults):
        if fault_key == execution_fault_mode_name:
            real_rank = idx + 1
            real_score = score
            break

    top_fault, top_score = sorted_faults[0]
    score_gap_top_minus_real = None if real_score is None else (top_score - real_score)

    raw_output["real_fault_rank"] = real_rank
    raw_output["real_fault_score"] = real_score
    raw_output["top_minus_real_score_gap"] = score_gap_top_minus_real
    raw_output["top_fault_key"] = top_fault
    raw_output["top_fault_score"] = top_score

    raw_output["execution_fault_in_top1"] = execution_fault_in_top1
    raw_output["execution_fault_in_top2"] = execution_fault_in_top2
    raw_output["execution_fault_in_top3"] = execution_fault_in_top3
    raw_output["faulty_actions_indices"] = faulty_actions_indices
    raw_output["faulty_actions_indices_len"] = len(faulty_actions_indices)
    raw_output["faulty_actions_indices_not_zero"] = bool(len(faulty_actions_indices) > 0)

    return raw_output


def run_NON_DETERMINSTIC_single_experiment_PO(domain_name,
                              ml_model_name,
                              render_mode,
                              max_exec_len,
                              debug_print,
                              execution_fault_mode_name,
                              instance_seed,
                              fault_probability,
                              percent_visible_states,
                              possible_fault_mode_names,
                              num_candidate_fault_modes,
                              unknown_fault_rate,
                              fault_rate_candidates,
                              epsilon,
                              multi_experiment=False,
                              fixed_candidate_fault_modes=None,
                              use_racing=False,
                              ufr_variant=None):

    #### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs_non_determinstic(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    if not trajectory_execution:
        print(f"creating trajectory failed for {execution_fault_mode_name} and fault rate {fault_probability}")
        return

    if debug_print:
        print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
        print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    # instance_seed is the block base; mask uses slot MASK_OFFSET (base + MASK_OFFSET).
    # Disjoint from the trajectory (slots 0/FAULT_OFFSET) so hiding never correlates with
    # where faults fired.
    observation_mask = generate_observation_mask(len(observations), percent_visible_states, seed=instance_seed + MASK_OFFSET)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)

    if debug_print:
        print(f'OBSERVATION MASK: {str(observation_mask)}')
        print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
        print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
        print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    if fixed_candidate_fault_modes is not None:
        # Hard-benchmark mode: use the frozen, difficulty-graded candidate list
        # (already includes the execution fault) instead of random candidates.
        fault_modes = {}
        for fmr in fixed_candidate_fault_modes:
            fault_modes[fmr] = fault_mode_generator.generate_fault_model(fmr)
        shuffled = list(fault_modes.items())
        # Seed the shuffle from slot CANDIDATE_OFFSET of the instance block so candidate order
        # is reproducible, identical across epsilons (stable tie-breaking), AND on a stream
        # disjoint from the trajectory's fault-firing RNG (which also uses random.Random).
        random.Random(instance_seed + CANDIDATE_OFFSET).shuffle(shuffled)
        candidate_fault_modes = dict(shuffled)
    else:
        candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator, seed=instance_seed + CANDIDATE_OFFSET)

    # ### run SIF

    _ufr_fns = {"v1": fault_identification_non_deterministic_PO_unknown_fault_rate_V1,
                "v1_freeze": fault_identification_non_deterministic_PO_unknown_fault_rate_V1_FREEZE,
                "v2": fault_identification_non_deterministic_PO_unknown_fault_rate_V2,
                "wwmg": fault_identification_non_deterministic_PO_unknown_fault_rate_WWMG,
                "ucb": fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FRG,
                "ucb_frg": fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FRG,
                "ucb_fr": fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR,
                "race": fault_identification_non_deterministic_PO_unknown_fault_rate_RACE,
                "ucbv": fault_identification_non_deterministic_PO_unknown_fault_rate_UCBV,
                "brute_even": fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN,
                "brute_length": fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_LENGTH,
                "ucb_fr_b": fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR_B,
                "bai_fr": fault_identification_non_deterministic_PO_unknown_fault_rate_BAI_FR,
                "ugape_fr": fault_identification_non_deterministic_PO_unknown_fault_rate_UGAPE_FR,
                "ucb_fr_b_noinit": fault_identification_non_deterministic_PO_unknown_fault_rate_UCB_FR_B_NOINIT,
                "ugape_rank": fault_identification_non_deterministic_PO_unknown_fault_rate_UGAPE_RANK,
                "coci_fr_b": fault_identification_non_deterministic_PO_unknown_fault_rate_COCI_FR_B,
                "ugape_no_init": fault_identification_non_deterministic_PO_unknown_fault_rate_UGAPE_NO_INIT,
                "brute_even_mis": fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS,
                "brute_even_mis_sub": fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS_SUB,
                "adaptive_ess": fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS_ADAPTIVE_ESS,
                "adaptive_sumlik": fault_identification_non_deterministic_PO_unknown_fault_rate_BRUTE_EVEN_MIS_ADAPTIVE_SUMLIK}
    if unknown_fault_rate and use_racing:
        raw_output = fault_identification_non_deterministic_PO_unknown_fault_rate_RACING(
            debug_print=debug_print,
            render_mode=render_mode,
            instance_seed=instance_seed,
            ml_model_name=ml_model_name,
            domain_name=domain_name,
            observations=masked_observations,
            candidate_fault_modes=candidate_fault_modes,
            epsilon=epsilon,
            fault_rate_candidates=fault_rate_candidates
        )
    elif unknown_fault_rate and ufr_variant in _ufr_fns:
        raw_output = _ufr_fns[ufr_variant](
            debug_print=debug_print,
            render_mode=render_mode,
            instance_seed=instance_seed,
            ml_model_name=ml_model_name,
            domain_name=domain_name,
            observations=masked_observations,
            candidate_fault_modes=candidate_fault_modes,
            epsilon=epsilon,
            fault_rate_candidates=fault_rate_candidates
        )
    elif unknown_fault_rate:
        raw_output = fault_identification_non_deterministic_PO_unknown_fault_rate(
            debug_print=debug_print,
            render_mode=render_mode,
            instance_seed=instance_seed,
            ml_model_name=ml_model_name,
            domain_name=domain_name,
            observations=masked_observations,
            candidate_fault_modes=candidate_fault_modes,
            epsilon=epsilon,
            fault_rate_candidates=fault_rate_candidates
        )
    else:
        raw_output = fault_identification_non_deterministic_PO(
            debug_print=debug_print,
            render_mode=render_mode,
            instance_seed=instance_seed,
            ml_model_name=ml_model_name,
            domain_name=domain_name,
            observations=masked_observations,
            candidate_fault_modes=candidate_fault_modes,
            fault_rate=fault_probability,
            epsilon=epsilon
        )

    execution_fault_in_top1 = execution_fault_mode_name in [fault for fault, _ in raw_output["sorted_faults"][:1]]
    execution_fault_in_top2 = execution_fault_mode_name in [fault for fault, _ in raw_output["sorted_faults"][:2]]
    execution_fault_in_top3 = execution_fault_mode_name in [fault for fault, _ in raw_output["sorted_faults"][:3]]


    # raw_output["sorted_faults"] is list[(fault_key, score)], best-first
    sorted_faults = raw_output["sorted_faults"]

    # Find rank (1-based). If not found, rank=None
    real_rank = None
    real_score = None
    for idx, (fault_key, score) in enumerate(sorted_faults):
        if fault_key == execution_fault_mode_name:
            real_rank = idx + 1
            real_score = score
            break

    top_fault, top_score = sorted_faults[0]
    score_gap_top_minus_real = None if real_score is None else (top_score - real_score)

    raw_output["real_fault_rank"] = real_rank

    print(f"Real Fault Rank {real_rank}")
    raw_output["real_fault_score"] = real_score
    raw_output["top_minus_real_score_gap"] = score_gap_top_minus_real
    raw_output["top_fault_key"] = top_fault
    raw_output["top_fault_score"] = top_score

    if "best_rate_per_fault" in raw_output:
        real_fault_estimated_rate = (
            raw_output["best_rate_per_fault"]
            .get(execution_fault_mode_name)
        )

        top_fault_estimated_rate = (
            raw_output["best_rate_per_fault"]
            .get(top_fault)
        )

        raw_output["real_fault_estimated_rate"] = real_fault_estimated_rate
        raw_output["top_fault_estimated_rate"] = top_fault_estimated_rate

    raw_output["percent_visible_states"] = percent_visible_states
    raw_output["num_observed_states"] = len(observation_mask)
    raw_output["largest_gap"] = longest_hidden_state_sequence

    raw_output["execution_fault_in_top1"] = execution_fault_in_top1
    raw_output["execution_fault_in_top2"] = execution_fault_in_top2
    raw_output["execution_fault_in_top3"] = execution_fault_in_top3
    raw_output["faulty_actions_indices"] = faulty_actions_indices
    raw_output["faulty_actions_indices_len"] = len(faulty_actions_indices)
    raw_output["faulty_actions_indices_not_zero"] = bool(len(faulty_actions_indices) > 0)

    return raw_output


def run_SIF_single_experiment(domain_name,
                              ml_model_name,
                              render_mode,
                              max_exec_len,
                              debug_print,
                              execution_fault_mode_name,
                              instance_seed,
                              fault_probability,
                              percent_visible_states,
                              possible_fault_mode_names,
                              num_candidate_fault_modes,
                              multi_experiment=False):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SIF
    raw_output = SIF(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)
    if multi_experiment:
        del output["init_rt_sec"]
        del output["init_rt_ms"]
        del output["G_max_size"]
        del output["diagnosis_actions"]
        del output["rank_rt_sec"]
        del output["rank_rt_ms"]
        del output["cmpl_rt_sec"]
        del output["cmpl_rt_ms"]

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SIF", longest_hidden_state_sequence)


    if multi_experiment:
        del record["debug_print"]
        del record["render_mode"]
        del record["num_candidate_fault_modes"]
        del record["ml_model_name"]
        del record["max_exec_len"]
        del record["diagnoser"]
        del record["longest_hidden_state_sequence"]

        return record

    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SIF")

    return raw_output["diag_rt_ms"]


def run_SIFU_single_experiment(domain_name,
                               ml_model_name,
                               render_mode,
                               max_exec_len,
                               debug_print,
                               execution_fault_mode_name,
                               instance_seed,
                               fault_probability,
                               percent_visible_states,
                               possible_fault_mode_names,
                               num_candidate_fault_modes):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SIFU
    raw_output = SIFU(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SIFU", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SIFU")

    return raw_output["diag_rt_ms"]


def run_SIFU2_single_experiment(domain_name,
                                ml_model_name,
                                render_mode,
                                max_exec_len,
                                debug_print,
                                execution_fault_mode_name,
                                instance_seed,
                                fault_probability,
                                percent_visible_states,
                                possible_fault_mode_names,
                                num_candidate_fault_modes):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SIF
    raw_output = SIFU2(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SIFU2", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SIFU2")

    return raw_output["diag_rt_ms"]


def run_SIFU3_single_experiment(domain_name,
                                ml_model_name,
                                render_mode,
                                max_exec_len,
                                debug_print,
                                execution_fault_mode_name,
                                instance_seed,
                                fault_probability,
                                percent_visible_states,
                                possible_fault_mode_names,
                                num_candidate_fault_modes):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SIF
    raw_output = SIFU3(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SIFU3", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SIFU3")

    return raw_output["diag_rt_ms"]


def run_SIFU4_single_experiment(domain_name,
                                ml_model_name,
                                render_mode,
                                max_exec_len,
                                debug_print,
                                execution_fault_mode_name,
                                instance_seed,
                                fault_probability,
                                percent_visible_states,
                                possible_fault_mode_names,
                                num_candidate_fault_modes):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SIF
    raw_output = SIFU4(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SIFU4", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SIFU4")

    return raw_output["diag_rt_ms"]


def run_SIFU5_single_experiment(domain_name,
                                ml_model_name,
                                render_mode,
                                max_exec_len,
                                debug_print,
                                execution_fault_mode_name,
                                instance_seed,
                                fault_probability,
                                percent_visible_states,
                                possible_fault_mode_names,
                                num_candidate_fault_modes):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SIF
    raw_output = SIFU5(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SIFU5", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SIFU5")

    return raw_output["diag_rt_ms"]


def run_SIFU6_single_experiment(domain_name,
                                ml_model_name,
                                render_mode,
                                max_exec_len,
                                debug_print,
                                execution_fault_mode_name,
                                instance_seed,
                                fault_probability,
                                percent_visible_states,
                                possible_fault_mode_names,
                                num_candidate_fault_modes):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SIF
    raw_output = SIFU6(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SIFU6", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SIFU6")

    return raw_output["diag_rt_ms"]


def run_SIFU7_single_experiment(domain_name,
                                ml_model_name,
                                render_mode,
                                max_exec_len,
                                debug_print,
                                execution_fault_mode_name,
                                instance_seed,
                                fault_probability,
                                percent_visible_states,
                                possible_fault_mode_names,
                                num_candidate_fault_modes):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SIF
    raw_output = SIFU7(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SIFU7", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SIFU7")

    return raw_output["diag_rt_ms"]


def run_SIFU8_single_experiment(domain_name,
                                ml_model_name,
                                render_mode,
                                max_exec_len,
                                debug_print,
                                execution_fault_mode_name,
                                instance_seed,
                                fault_probability,
                                percent_visible_states,
                                possible_fault_mode_names,
                                num_candidate_fault_modes):
    # ### prepare the records database to be written to the excel file
    records = []

    # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for rnking
    fault_mode_generator, trajectory_execution, \
        faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                    ml_model_name,
                                                                                                    render_mode,
                                                                                                    max_exec_len,
                                                                                                    debug_print,
                                                                                                    execution_fault_mode_name,
                                                                                                    instance_seed,
                                                                                                    fault_probability)
    print(f'registered_actions: {[f"{i}:{a}" for i, a in enumerate(registered_actions)]}')
    print(f'faulty actions indices: {faulty_actions_indices}')

    # ### generate observation mask
    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
    # ### calculate largest hidden gap
    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
    print(f'OBSERVATION MASK: {str(observation_mask)}')
    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
    print(f'observed {len(observation_mask)}/{len(observations)} states')

    # ### mask the states list
    masked_observations = mask_states(observations, observation_mask)

    # ### prepare candidate fault modes
    candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, possible_fault_mode_names, fault_mode_generator)

    # ### run SIF
    raw_output = SIFU8(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

    # ### ranking the diagnoses
    output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

    # ### preparing record for writing to excel file
    record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, possible_fault_mode_names, num_candidate_fault_modes,
                            render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                            candidate_fault_modes, output, "SIFU8", longest_hidden_state_sequence)
    records.append(record)

    # ### write records to an excel file
    write_records_to_excel(records, f"single_experiment_{domain_name.split('_')[0]}_SIFU8")

    return raw_output["diag_rt_ms"]


def run_experimental_setup(arguments, render_mode, debug_print):
    # ### parameters dictionary
    experimental_file_name = arguments[1]
    param_dict = read_json_data(f"experimental inputs/{experimental_file_name}")

    # ### prepare the records database to be written to the excel file
    records = []

    # ### the domain name of this experiment (each experiment file has only one associated domain)
    domain_name = param_dict['domain_name']

    # ### the machine learning model name of this experiment (each experiment file has one associated ml model)
    ml_model_name = param_dict['ml_model_name']

    # ### maximum length of the execution for the experiment (each experiment file has one associated length)
    max_exec_len = 200

    # ### run the experimental loop
    current_instance_number = 1
    for execution_fault_mode_name_i, execution_fault_mode_name in enumerate(param_dict['possible_fault_mode_names']):
        for fault_probability_i, fault_probability in enumerate(param_dict['fault_probabilities']):
            for instance_seed_i, instance_seed in enumerate(param_dict['instance_seeds']):
                # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for ranking
                fault_mode_generator, trajectory_execution, \
                    faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                                ml_model_name,
                                                                                                                render_mode,
                                                                                                                max_exec_len,
                                                                                                                debug_print,
                                                                                                                execution_fault_mode_name,
                                                                                                                instance_seed,
                                                                                                                fault_probability)
                for percent_visible_states_i, percent_visible_states in enumerate(param_dict['percent_visible_states']):
                    # ### generate observation mask
                    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
                    # ### calculate largest hidden gap
                    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
                    print(f'PERCENT VISIBLE STATES: {str(percent_visible_states)}')
                    print(f'OBSERVATION MASK: {str(observation_mask)}')
                    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
                    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
                    print(f'observed {len(observation_mask)}/{len(observations)} states')

                    # ### mask the states list
                    masked_observations = mask_states(observations, observation_mask)

                    for num_candidate_fault_modes_i, num_candidate_fault_modes in enumerate(param_dict['num_candidate_fault_modes']):
                        # logging
                        now = datetime.now()
                        dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
                        print(f"{dt_string}: {current_instance_number}/{len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states']) * len(param_dict['num_candidate_fault_modes'])}")
                        print(f"execution_fault_mode_name: {execution_fault_mode_name}, fault_probability: {fault_probability}, instance_seed: {instance_seed}, percent_visible_states: {percent_visible_states}, num_candidate_fault_modes: {num_candidate_fault_modes}")
                        print(f"{param_dict['diagnoser_name']}\n")

                        # ### prepare candidate fault modes
                        candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, param_dict['possible_fault_mode_names'], fault_mode_generator)

                        # ### run the algorithm
                        diagnoser = diagnosers[param_dict["diagnoser_name"]]
                        raw_output = diagnoser(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

                        # ### ranking the diagnoses
                        if param_dict["diagnoser_name"] == "W":
                            output = rank_diagnoses_WFM(raw_output, registered_actions, debug_print)
                        else:
                            output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

                        # ### preparing record for writing to excel file
                        record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, param_dict['possible_fault_mode_names'], num_candidate_fault_modes,
                                                render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                                                candidate_fault_modes, output, param_dict["diagnoser_name"], longest_hidden_state_sequence)
                        records.append(record)
                        current_instance_number += 1

    # ### write records to an excel file
    write_records_to_excel(records, experimental_file_name.split(".")[0])

    print(9)


def run_experimental_setup_new(arguments, render_mode, debug_print):
    # ### parameters dictionary
    experimental_file_name = arguments[1]
    param_dict = read_json_data(f"experimental inputs/{experimental_file_name}")

    # ### prepare the records database to be written to the excel file
    records = []

    # ### the domain name of this experiment (each experiment file has only one associated domain)
    domain_name = param_dict['domain_name']

    # ### the machine learning model name of this experiment (each experiment file has one associated ml model)
    ml_model_name = param_dict['ml_model_name']

    # ### maximum length of the execution for the experiment (each experiment file has one associated length)
    max_exec_len = 200

    # ### preparing index for experimental execution tracing
    W_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states']) * len(param_dict['num_candidate_fault_modes'][:1]))
    SN_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities'][-1:]) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states']) * len(param_dict['num_candidate_fault_modes'][1:]))
    SIF_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states'][5:]) * len(param_dict['num_candidate_fault_modes'][1:]))
    SIFU_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states'][5:]) * len(param_dict['num_candidate_fault_modes'][1:]))
    SIFU2_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states'][5:]) * len(param_dict['num_candidate_fault_modes'][1:]))
    SIFU3_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states'][5:]) * len(param_dict['num_candidate_fault_modes'][1:]))
    SIFU4_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states'][5:]) * len(param_dict['num_candidate_fault_modes'][1:]))
    SIFU5_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states'][5:]) * len(param_dict['num_candidate_fault_modes'][1:]))
    SIFU6_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states'][5:]) * len(param_dict['num_candidate_fault_modes'][1:]))
    SIFU7_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states'][5:]) * len(param_dict['num_candidate_fault_modes'][1:]))
    SIFU8_instance_number = (len(param_dict['possible_fault_mode_names']) * len(param_dict['fault_probabilities']) * len(param_dict['instance_seeds']) * len(param_dict['percent_visible_states'][5:]) * len(param_dict['num_candidate_fault_modes'][1:]))

    total_instances_number = W_instance_number + SN_instance_number + SIF_instance_number + SIFU_instance_number + SIFU2_instance_number + SIFU3_instance_number + SIFU4_instance_number + SIFU5_instance_number + SIFU6_instance_number + SIFU7_instance_number + SIFU8_instance_number
    current_instance_number = 1

    # ### run the experimental loop
    for execution_fault_mode_name_i, execution_fault_mode_name in enumerate(param_dict['possible_fault_mode_names']):
        for fault_probability_i, fault_probability in enumerate(param_dict['fault_probabilities']):
            for instance_seed_i, instance_seed in enumerate(param_dict['instance_seeds']):
                # ### prepare the inputs to the algorithm based on the instance inputs, including inputs for ranking
                fault_mode_generator, trajectory_execution, \
                    faulty_actions_indices, registered_actions, observations = single_experiment_prepare_inputs(domain_name,
                                                                                                                ml_model_name,
                                                                                                                render_mode,
                                                                                                                max_exec_len,
                                                                                                                debug_print,
                                                                                                                execution_fault_mode_name,
                                                                                                                instance_seed,
                                                                                                                fault_probability)
                for percent_visible_states_i, percent_visible_states in enumerate(param_dict['percent_visible_states']):
                    # ### generate observation mask
                    observation_mask = generate_observation_mask(len(observations), percent_visible_states)
                    # ### calculate largest hidden gap
                    longest_hidden_state_sequence = calculate_largest_hidden_gap(observation_mask)
                    print(f'PERCENT VISIBLE STATES: {str(percent_visible_states)}')
                    print(f'OBSERVATION MASK: {str(observation_mask)}')
                    print(f'LONGEST HIDDEN STATE SEQUENCE: {longest_hidden_state_sequence}')
                    print(f'HIDDEN STATES: {[oi for oi in range(len(observations)) if oi not in observation_mask]}')
                    print(f'observed {len(observation_mask)}/{len(observations)} states')

                    # ### mask the states list
                    masked_observations = mask_states(observations, observation_mask)

                    for num_candidate_fault_modes_i, num_candidate_fault_modes in enumerate(param_dict['num_candidate_fault_modes']):
                        # ### prepare candidate fault modes
                        candidate_fault_modes = prepare_fault_modes(num_candidate_fault_modes, execution_fault_mode_name, param_dict['possible_fault_mode_names'], fault_mode_generator)

                        for diagnoser_name_i, diagnoser_name in enumerate(param_dict['diagnoser_names']):
                            # ### logging
                            now = datetime.now()
                            dt_string = now.strftime("%d/%m/%Y %H:%M:%S")
                            print(f"{dt_string}: {current_instance_number}/{total_instances_number}")
                            print(f"execution_fault_mode_name: {execution_fault_mode_name}, fault_probability: {fault_probability}, instance_seed: {instance_seed}, percent_visible_states: {percent_visible_states}, num_candidate_fault_modes: {num_candidate_fault_modes}, diagnose_name: {diagnoser_name}")
                            print(f"{diagnoser_name}")

                            # ### run the algorithm - except special cases of W, SN
                            if diagnoser_name == "W" and num_candidate_fault_modes != 0:
                                print(f'SKIP\n')
                                continue
                            if diagnoser_name == "SN" and fault_probability != 1.0:
                                print(f'SKIP\n')
                                continue
                            if diagnoser_name != "W" and num_candidate_fault_modes == 0:
                                print(f'SKIP\n')
                                continue
                            if diagnoser_name in ["SIF", "SIFU", "SIFU2"] and percent_visible_states < 30:
                                print(f'SKIP\n')
                                continue
                            if diagnoser_name in ["SIFU3", "SIFU4", "SIFU5", "SIFU6", "SIFU7", "SIFU8"] and percent_visible_states < 30:
                                print(f'SKIP\n')
                                continue
                            diagnoser = diagnosers[diagnoser_name]
                            raw_output = diagnoser(debug_print=debug_print, render_mode=render_mode, instance_seed=instance_seed, ml_model_name=ml_model_name, domain_name=domain_name, observations=masked_observations, candidate_fault_modes=candidate_fault_modes)

                            # ### ranking the diagnoses
                            if diagnoser_name == "W":
                                output = rank_diagnoses_WFM(raw_output, registered_actions, debug_print)
                            else:
                                output = rank_diagnoses_SFM(raw_output, registered_actions, debug_print)

                            # ### preparing record for writing to excel file
                            record = prepare_record(domain_name, debug_print, execution_fault_mode_name, instance_seed, fault_probability, percent_visible_states, param_dict['possible_fault_mode_names'], num_candidate_fault_modes,
                                                    render_mode, ml_model_name, max_exec_len, trajectory_execution, faulty_actions_indices, registered_actions, observations, observation_mask, masked_observations,
                                                    candidate_fault_modes, output, diagnoser_name, longest_hidden_state_sequence)
                            records.append(record)

                            print(f'\n')
                            current_instance_number += 1

    # ### write records to an excel file
    write_records_to_excel(records, experimental_file_name.split(".")[0])

    print(9)
