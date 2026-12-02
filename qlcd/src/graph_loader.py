import numpy as np
from scipy.io import mmread
import pandas as pd
from typing import Dict, Tuple


def load_mtx_graph(filepath: str) -> Tuple[np.ndarray, int]:
    sparse_matrix = mmread(filepath)
    adjacency_matrix = sparse_matrix.toarray().astype(float)
    # ensures symmetry
    adjacency_matrix = np.maximum(adjacency_matrix, adjacency_matrix.T)
    num_nodes = adjacency_matrix.shape[0]
    return adjacency_matrix, num_nodes

def load_ground_truth(filepath: str) -> Dict[int, int]:
    # tries to read with header
    try:
        df = pd.read_csv(filepath)
        if 'node' in df.columns and 'community' in df.columns:
            node_col = 'node'
            comm_col = 'community'
        else:
            # uses the first two columns
            node_col = df.columns[0]
            comm_col = df.columns[1]
    except:
        df = pd.read_csv(filepath, header=None)
        node_col = 0
        comm_col = 1
    
    ground_truth = {}
    nodes = df[node_col].values
    communities = df[comm_col].values

    # detects if it is 1-indexed
    min_node = min(nodes)
    offset = 1 if min_node == 1 else 0
    
    for node, comm in zip(nodes, communities):
        # we convert to 0-indexed
        node_id = int(node) - offset
        # community can be string or number
        comm_id = int(comm) if not isinstance(comm, str) else hash(comm) % 1000
        ground_truth[node_id] = comm_id
    
    # renumbers communities from 0
    unique_comms = sorted(set(ground_truth.values()))
    comm_mapping = {old: new for new, old in enumerate(unique_comms)}
    ground_truth = {node: comm_mapping[comm] for node, comm in ground_truth.items()}
    
    return ground_truth
