import os
import sys
import numpy as np
from pathlib import Path
import time
from datetime import datetime
import json

from qlcd import QLCD, detect_communities_qlcd
from qlcd2 import QLCD2, detect_communities_qlcd2
from graph_loader import load_mtx_graph, load_ground_truth
from metrics import (
    calculate_nmi, 
    calculate_modularity, 
    get_num_communities,
    get_community_sizes
)


# folder for result
RESULTS_DIR = Path(__file__).parent.parent / 'results'


def setup_results_folder():
    RESULTS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    session_dir = RESULTS_DIR / f'run_{timestamp}'
    session_dir.mkdir(exist_ok=True)
    
    return session_dir


def save_results_to_file(session_dir: Path, all_results: list, summary_text: str):

    json_path = session_dir / 'results.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'results': all_results
        }, f, indent=2, ensure_ascii=False)

    txt_path = session_dir / 'results.txt'
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)
    
    print(f"\n results have been saved in: {session_dir}")
    print(f"   - {json_path.name} (format JSON)")
    print(f"   - {txt_path.name} (format text)")



DATASETS = {
    'karate': {
        'graph': '../data/graphs/karate.mtx',
        'ground_truth': '../data/ground_truth/karate-ground-truth.csv',
        'name': "Zachary's Karate Club",
        'kappa': 4000,
        'alpha': 0.1,
        'expected_nmi': 0.6301,
        'expected_modularity': 0.3947,
    },
    'dolphins': {
        'graph': '../data/graphs/soc-dolphins.mtx',
        'ground_truth': '../data/ground_truth/dolphins-ground-truth.csv',
        'name': "Dolphin's Network",
        'kappa': 6000,
        'alpha': 0.1,
        'expected_nmi': 0.5656,
        'expected_modularity': 0.5125,
    },
    'football': {
        'graph': '../data/graphs/football.mtx',
        'ground_truth': '../data/ground_truth/football-ground-truth-good.csv',
        'name': "American College Football",
        'kappa': 8000,  
        'alpha': 0.1,
        'expected_nmi': 0.8345,
        'expected_modularity': 0.5613,
    },
    'email': {
        'graph': '../data/graphs/email_from_1.mtx',
        'ground_truth': '../data/ground_truth/mail-ground-truth.csv',
        'name': "email-EU-core",
        'kappa': 4000,
        'alpha': 0.3,  
        'expected_nmi': 0.3453,
        'expected_modularity': 0.1436,
    },
}


DECAY_TYPES = ['exponential', 'linear', 'cosine']


def _run_single_iteration(adj_matrix, config, ground_truth, run_id,
                          variant='qlcd', decay_type='exponential',
                          print_progress=False):
    """Helper function to run a single iteration.

    Args:
        variant: 'qlcd' for best modularity selection, 'qlcd2' for last episode (last communities)
        decay_type: 'exponential', 'linear', or 'cosine' for epsilon decay schedule
    """
    start_time = time.time()

    if variant == 'qlcd':
        detector = QLCD(
            adjacency_matrix=adj_matrix,
            learning_rate=config['alpha'],
            epsilon_start=1.0,
            epsilon_end=1e-5,
            num_episodes=config['kappa'],
            random_seed=42 + 10 * run_id,
            decay_type=decay_type
        )
    else:
        detector = QLCD2(
            adjacency_matrix=adj_matrix,
            learning_rate=config['alpha'],
            epsilon_start=1.0,
            epsilon_end=1e-5,
            num_episodes=config['kappa'],
            random_seed=42 + 10 * run_id,
            decay_type=decay_type
        )

    communities, modularity = detector.detect_communities(print_progress=False)
    elapsed = time.time() - start_time

    nmi = calculate_nmi(communities, ground_truth)
    num_detected = get_num_communities(communities)

    if print_progress:
        label = "QLCD" if variant == 'qlcd' else "QLCD2"
        print(f"  [{label}|{decay_type}] Iteration {run_id + 1}: NMI={nmi:.4f}, Modularity={modularity:.4f}, "
              f"Communities={num_detected}, Time={elapsed:.2f}s")

    return {
        'nmi': nmi,
        'modularity': modularity,
        'num_communities': num_detected,
        'time': elapsed
    }


def _compute_stats(results_list):
    """Compute mean and std from a list of result dicts."""
    nmi_scores = [r['nmi'] for r in results_list]
    mod_scores = [r['modularity'] for r in results_list]
    comm_list = [r['num_communities'] for r in results_list]
    
    return {
        'nmi_mean': np.mean(nmi_scores),
        'nmi_std': np.std(nmi_scores),
        'modularity_mean': np.mean(mod_scores),
        'modularity_std': np.std(mod_scores),
        'num_communities_mean': np.mean(comm_list),
    }


def run_single_experiment(dataset_key: str, num_runs: int = 5,
                          decay_type: str = 'exponential',
                          print_progress: bool = True):

    config = DATASETS[dataset_key]

    print(f"\n{'='*70}")
    print(f"Dataset: {config['name']}  |  Decay: {decay_type}")
    print(f"Parameters: κ={config['kappa']}, α={config['alpha']}")
    print(f"Expected results (from paper): NMI≈{config['expected_nmi']:.4f}, "
          f"Modularity≈{config['expected_modularity']:.4f}")
    print(f"{'='*70}")

    # load graph
    adj_matrix, num_nodes = load_mtx_graph(config['graph'])
    num_edges = int(np.sum(adj_matrix) / 2)
    print(f"Graph loaded: {num_nodes} nodes, {num_edges} edges")

    ground_truth = load_ground_truth(config['ground_truth'])
    num_true_communities = len(set(ground_truth.values()))

    # ==================== QLCD (best modularity) ====================
    print(f"\n--- QLCD (best modularity selection) - {num_runs} iterations - decay={decay_type} ---")

    qlcd_results = []
    for run_id in range(num_runs):
        try:
            result = _run_single_iteration(
                adj_matrix, config, ground_truth, run_id,
                variant='qlcd', decay_type=decay_type, print_progress=print_progress
            )
            qlcd_results.append(result)
        except Exception as e:
            print(f"Error in QLCD iteration {run_id + 1}: {e}")

    qlcd_stats = _compute_stats(qlcd_results)

    # ==================== QLCD2 (last episode - paper) ====================
    print(f"\n--- QLCD2 (last episode, last communities) - {num_runs} iterations - decay={decay_type} ---")

    qlcd2_results = []
    for run_id in range(num_runs):
        try:
            result = _run_single_iteration(
                adj_matrix, config, ground_truth, run_id,
                variant='qlcd2', decay_type=decay_type, print_progress=print_progress
            )
            qlcd2_results.append(result)
        except Exception as e:
            print(f"Error in QLCD2 iteration {run_id + 1}: {e}")

    qlcd2_stats = _compute_stats(qlcd2_results)

    # ==================== Summary for this dataset ====================
    def fmt_mean_std(mean, std):
        return f"{mean:.4f} ± {std:.4f}"

    print(f"\n{'='*85}")
    print(f"RESULTS {config['name']}  [decay={decay_type}]:")
    print(f"  {'Metric':<15} {'QLCD':<22} {'QLCD2 (last comm.)':<22} {'Paper':<15}")
    print(f"  {'-'*75}")
    print(f"  {'NMI':<15} "
          f"{fmt_mean_std(qlcd_stats['nmi_mean'], qlcd_stats['nmi_std']):<22} "
          f"{fmt_mean_std(qlcd2_stats['nmi_mean'], qlcd2_stats['nmi_std']):<22} "
          f"{config['expected_nmi']:.4f}")
    print(f"  {'Modularity':<15} "
          f"{fmt_mean_std(qlcd_stats['modularity_mean'], qlcd_stats['modularity_std']):<22} "
          f"{fmt_mean_std(qlcd2_stats['modularity_mean'], qlcd2_stats['modularity_std']):<22} "
          f"{config['expected_modularity']:.4f}")
    print(f"{'='*85}")

    return {
        'dataset': config['name'],
        'decay_type': decay_type,
        'num_communities_true': num_true_communities,
        'expected_nmi': config['expected_nmi'],
        'expected_modularity': config['expected_modularity'],
        # QLCD results
        'qlcd_nmi_mean': qlcd_stats['nmi_mean'],
        'qlcd_nmi_std': qlcd_stats['nmi_std'],
        'qlcd_modularity_mean': qlcd_stats['modularity_mean'],
        'qlcd_modularity_std': qlcd_stats['modularity_std'],
        'qlcd_num_communities_mean': qlcd_stats['num_communities_mean'],
        # QLCD2 results
        'qlcd2_nmi_mean': qlcd2_stats['nmi_mean'],
        'qlcd2_nmi_std': qlcd2_stats['nmi_std'],
        'qlcd2_modularity_mean': qlcd2_stats['modularity_mean'],
        'qlcd2_modularity_std': qlcd2_stats['modularity_std'],
        'qlcd2_num_communities_mean': qlcd2_stats['num_communities_mean'],
    }


def run_all_experiments(num_runs: int = 5, save_results: bool = True,
                        decay_types=None):

    if decay_types is None:
        decay_types = DECAY_TYPES

    # Create results folder if needed
    session_dir = setup_results_folder() if save_results else None

    # Build summary text
    summary_lines = []

    header = f"""
{'='*90}
QLCD vs QLCD2 - Comparative Testing across epsilon decay schedules
  QLCD  = best modularity selection (my modification)
  QLCD2 = last episode partition (last communities)
  Decay types tested: {', '.join(decay_types)}
Date and time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
{'='*90}
"""
    print(header)
    summary_lines.append(header)

    # results_by_decay[decay_type] -> list of per-dataset result dicts
    results_by_decay = {decay: [] for decay in decay_types}

    # External loop: decay type. Internal loop: dataset.
    for decay in decay_types:
        banner = f"""
{'#'*90}
###  DECAY SCHEDULE: {decay.upper()}
{'#'*90}
"""
        print(banner)
        summary_lines.append(banner)

        for dataset_key in DATASETS:
            if os.path.exists(DATASETS[dataset_key]['graph']):
                results = run_single_experiment(dataset_key, num_runs=num_runs,
                                                decay_type=decay)
                results_by_decay[decay].append(results)
            else:
                msg = f"\n Missing file: {DATASETS[dataset_key]['graph']}"
                print(msg)
                summary_lines.append(msg)

    # ==================== Per-decay tables (NMI + Modularity) ====================
    def fmt(mean, std):
        return f"{mean:.4f}±{std:.4f}"

    for decay in decay_types:
        all_results = results_by_decay[decay]

        nmi_header = f"""
{'='*85}
[decay={decay}] COMPARISON TABLE - NMI
{'='*85}
{'Dataset':<25} {'QLCD':<22} {'QLCD2 (last comm.)':<22} {'Paper NMI':<15}
{'-'*85}
"""
        print(nmi_header)
        summary_lines.append(nmi_header)

        for r in all_results:
            line = (f"{r['dataset']:<25} "
                    f"{fmt(r['qlcd_nmi_mean'], r['qlcd_nmi_std']):<22} "
                    f"{fmt(r['qlcd2_nmi_mean'], r['qlcd2_nmi_std']):<22} "
                    f"{r['expected_nmi']:.4f}")
            print(line)
            summary_lines.append(line)

        mod_header = f"""
{'='*85}
[decay={decay}] COMPARISON TABLE - Modularity
{'='*85}
{'Dataset':<25} {'QLCD':<22} {'QLCD2 (last comm.)':<22} {'Paper Mod':<15}
{'-'*85}
"""
        print(mod_header)
        summary_lines.append(mod_header)

        for r in all_results:
            line = (f"{r['dataset']:<25} "
                    f"{fmt(r['qlcd_modularity_mean'], r['qlcd_modularity_std']):<22} "
                    f"{fmt(r['qlcd2_modularity_mean'], r['qlcd2_modularity_std']):<22} "
                    f"{r['expected_modularity']:.4f}")
            print(line)
            summary_lines.append(line)

    # ==================== Combined comparison table across decays ====================
    # Index results by (dataset, decay) for cross-decay lookup
    by_dataset_decay = {}
    for decay, lst in results_by_decay.items():
        for r in lst:
            by_dataset_decay[(r['dataset'], decay)] = r

    # Reference dataset order (from first non-empty decay)
    dataset_order = [r['dataset'] for r in results_by_decay[decay_types[0]]]

    # Flatten results across all decays for JSON persistence
    all_results_flat = []
    for decay in decay_types:
        all_results_flat.extend(results_by_decay[decay])

    if save_results and session_dir:
        summary_text = '\n'.join(summary_lines)
        save_results_to_file(session_dir, all_results_flat, summary_text)

    return results_by_decay



if __name__ == '__main__':
    all_results = run_all_experiments(num_runs=5)