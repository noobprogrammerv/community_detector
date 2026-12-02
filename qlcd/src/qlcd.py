import numpy as np
from typing import Dict, List, Tuple, Set
from collections import defaultdict
import random


class QLCD:
    def __init__(self,
                 adjacency_matrix: np.ndarray,
                 learning_rate: float = 0.1,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 1e-5,
                 num_episodes: int = 4000,
                 random_seed: int = None,
                 decay_type: str = 'exponential'):
       
        self.adj = adjacency_matrix.astype(float)
        self.num_nodes = adjacency_matrix.shape[0]
        self.alpha = learning_rate
        self.epsilon_0 = epsilon_start
        self.epsilon_f = epsilon_end
        self.kappa = num_episodes
        
        if random_seed is not None:
            np.random.seed(random_seed)
            random.seed(random_seed)
        # calculates the list of neighbors for each node
        self.neighbors: List[List[int]] = []
        self.action_sets: List[List[int]] = []
        
        for node in range(self.num_nodes):
            neighs = np.where(self.adj[node] > 0)[0].tolist()
            self.neighbors.append(neighs)
            # Actions = neighbors + the node itself
            actions = neighs + [node]
            self.action_sets.append(actions)
        # q-table for each agent, q-values for each action
        self.Q: List[Dict[int, float]] = []
        for node in range(self.num_nodes):
            q_dict = {}
            for action in self.action_sets[node]:
                q_dict[action] = np.random.uniform(0, 0.1) 
            self.Q.append(q_dict)
        # calculates total number of edges for modularity
        self.m = np.sum(self.adj) / 2.0
        # calculates degrees
        self.degrees = np.sum(self.adj, axis=1)
        # calculates decay factor for epsilon
        self.decay_type = decay_type
        self.decay = (self.epsilon_f / self.epsilon_0) ** (1.0 / self.kappa)

    def _get_epsilon(self, episode: int) -> float:
        if self.decay_type == 'linear':
            progress = episode / self.kappa
            return max(self.epsilon_f, self.epsilon_0 * (1.0 - progress))
        elif self.decay_type == 'cosine':
            progress = episode / self.kappa
            return self.epsilon_f + 0.5 * (self.epsilon_0 - self.epsilon_f) * (1.0 + np.cos(np.pi * progress))
        else:  # exponential (default)
            return self.epsilon_0 * (self.decay ** episode)
    
    def _select_action(self, node: int, epsilon: float) -> int:
    
        if np.random.random() < epsilon:
            # exploration - chooses random action from the set of actions
            return random.choice(self.action_sets[node])
        else:
            # exploitation - chooses action with max q-value
            best_action = max(self.Q[node].keys(), key=lambda a: self.Q[node][a])
            return best_action
    
    def _extract_communities(self, actions: List[int]) -> Dict[int, int]:
       
        # Union-Find
        parent = list(range(self.num_nodes))
        rank = [0] * self.num_nodes
        
        def find(x):
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x, y):
            px, py = find(x), find(y)
            if px == py:
                return
            # union by rank
            if rank[px] < rank[py]:
                px, py = py, px
            parent[py] = px
            if rank[px] == rank[py]:
                rank[px] += 1
        # for each node, unite it with the chosen node
        for node in range(self.num_nodes):
            chosen = actions[node]
            union(node, chosen)
        # assigns consecutive community IDs
        root_to_community = {}
        community_counter = 0
        communities = {}
        
        for node in range(self.num_nodes):
            root = find(node)
            if root not in root_to_community:
                root_to_community[root] = community_counter
                community_counter += 1
            communities[node] = root_to_community[root]
        
        return communities
    
    
    def _calculate_modularity(self, communities: Dict[int, int]) -> float:
        if self.m == 0:
            return 0.0
        
        two_m = 2.0 * self.m
        Q_mod = 0.0
        
        # Group nodes by community
        comm_nodes = defaultdict(list)
        for node, comm in communities.items():
            comm_nodes[comm].append(node)
        
        for comm, nodes in comm_nodes.items():
            for i in nodes:
                for j in nodes:
                    Q_mod += self.adj[i, j] - (self.degrees[i] * self.degrees[j]) / two_m
        
        Q_mod /= two_m
        return Q_mod


    def _update_q_values(self, actions: List[int], reward: float):

        for node in range(self.num_nodes):
            action = actions[node]
            old_q = self.Q[node][action]
            new_q = old_q + self.alpha * (reward - old_q)
            self.Q[node][action] = new_q
    
    def detect_communities(self, print_progress: bool = False) -> Tuple[Dict[int, int], float]:

        best_communities = None
        best_modularity = -float('inf')
        
        for episode in range(self.kappa):
            epsilon = self._get_epsilon(episode)

            # each agent selects an action
            actions = []
            for node in range(self.num_nodes):
                action = self._select_action(node, epsilon)
                actions.append(action)
            # extracts communities from actions
            communities = self._extract_communities(actions)
            # calculates reward (modularity)
            reward = self._calculate_modularity(communities)
            # updates q-values
            self._update_q_values(actions, reward)
            # keeps the best partition
            if reward > best_modularity:
                best_modularity = reward
                best_communities = communities.copy()
            
            if print_progress and episode % 500 == 0:
                num_comm = len(set(communities.values()))
                print(f"Episode {episode}: epsilon={epsilon:.6f}, "
                      f"Modularity={reward:.4f}, Communities={num_comm}")
        # extracts final partition from q-table
        final_actions = []
        for node in range(self.num_nodes):
            best_action = max(self.Q[node].keys(), key=lambda a: self.Q[node][a])
            final_actions.append(best_action)
        
        final_communities = self._extract_communities(final_actions)
        final_modularity = self._calculate_modularity(final_communities)
        # returns the best partition between q-table and training
        if best_modularity > final_modularity:
            if print_progress:
                print(f"\nUsing best from training: Q={best_modularity:.4f} "
                      f"(vs Q-table={final_modularity:.4f}), "
                      f"Communities={len(set(best_communities.values()))}")
            return best_communities, best_modularity
        else:
            if print_progress:
                print(f"\nUsing Q-table solution: Q={final_modularity:.4f} "
                      f"(vs training={best_modularity:.4f}), "
                      f"Communities={len(set(final_communities.values()))}")
            return final_communities, final_modularity


def detect_communities_qlcd(adjacency_matrix: np.ndarray,
                            learning_rate: float = 0.1,
                            epsilon_start: float = 1.0,
                            epsilon_end: float = 1e-5,
                            num_episodes: int = 4000,
                            random_seed: int = None,
                            print_progress: bool = False,
                            decay_type: str = 'exponential') -> Dict[int, int]:

    detector = QLCD(
        adjacency_matrix=adjacency_matrix,
        learning_rate=learning_rate,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        num_episodes=num_episodes,
        random_seed=random_seed,
        decay_type=decay_type
    )

    communities, modularity = detector.detect_communities(print_progress=print_progress)
    return communities
