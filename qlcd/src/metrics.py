import numpy as np
from typing import Dict
from collections import defaultdict


def calculate_nmi(detected: Dict[int, int], ground_truth: Dict[int, int]) -> float:
 
    # common nodes
    common_nodes = set(detected.keys()) & set(ground_truth.keys())
    if len(common_nodes) == 0:
        return 0.0
    
    n = len(common_nodes)
    # finds unique communities
    truth_comms = sorted(set(ground_truth[node] for node in common_nodes))
    detected_comms = sorted(set(detected[node] for node in common_nodes))
    
    C_g = len(truth_comms) # number of ground truth communities
    C_B = len(detected_comms)  # number of detected communities    
    # mappings for indexing
    truth_idx = {c: i for i, c in enumerate(truth_comms)}
    detected_idx = {c: i for i, c in enumerate(detected_comms)}
    
    # confusion matrix H
    H = np.zeros((C_g, C_B), dtype=int)
    for node in common_nodes:
        i = truth_idx[ground_truth[node]]
        j = detected_idx[detected[node]]
        H[i, j] += 1

    # narginal sums
    H_i = np.sum(H, axis=1) # row sums (for each ground truth community)
    H_j = np.sum(H, axis=0) # column sums (for each detected community)

    numerator = 0.0
    for i in range(C_g):
        for j in range(C_B):
            if H[i, j] > 0 and H_i[i] > 0 and H_j[j] > 0:
                numerator += H[i, j] * np.log((H[i, j] * n) / (H_i[i] * H_j[j]))
    numerator *= -2

    denom_part1 = 0.0
    for i in range(C_g):
        if H_i[i] > 0:
            denom_part1 += H_i[i] * np.log(H_i[i] / n)
    
    denom_part2 = 0.0
    for j in range(C_B):
        if H_j[j] > 0:
            denom_part2 += H_j[j] * np.log(H_j[j] / n)
    
    denominator = denom_part1 + denom_part2
    
    if abs(denominator) < 1e-10:
        return 0.0
    
    nmi = numerator / denominator

    # NMI should be in [0, 1]
    return max(0.0, min(1.0, nmi))


def calculate_modularity(adjacency_matrix: np.ndarray, 
                        communities: Dict[int, int]) -> float:
    num_nodes = adjacency_matrix.shape[0]
    m = np.sum(adjacency_matrix) / 2.0
    
    if m == 0:
        return 0.0
    
    degrees = np.sum(adjacency_matrix, axis=1)
    two_m = 2.0 * m
    
    Q = 0.0
    for i in range(num_nodes):
        for j in range(num_nodes):
            if communities.get(i, -1) == communities.get(j, -2):
                A_ij = adjacency_matrix[i, j]
                expected = (degrees[i] * degrees[j]) / two_m
                Q += A_ij - expected  
    Q /= two_m
    return Q


def get_num_communities(communities: Dict[int, int]) -> int:
    return len(set(communities.values()))


def get_community_sizes(communities: Dict[int, int]) -> Dict[int, int]:
    sizes = defaultdict(int)
    for node, comm in communities.items():
        sizes[comm] += 1
    return dict(sizes)
