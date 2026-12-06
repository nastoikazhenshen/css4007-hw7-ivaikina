"""Tabular reinforcement learning, with no access to hidden environment state."""
from collections import Counter, defaultdict
from dataclasses import dataclass

END = 'END'
ACTIONS = (0, 1)
ACTION_NAMES = {0: 'stick', 1: 'hit'}
GAMMA = 1.0
ALPHA = 0.1

@dataclass(frozen=True)
class Transition:
    game: int
    step: int
    state: object
    action: int
    next_state: object
    reward: float
    terminated: bool
    raw_next_state: object = None


def baseline(state):
    return int(state[0] < 20)


class Model:
    def __init__(self):
        self.counts = Counter()
        self.pair_counts = Counter()
        self.reward_sums = defaultdict(float)

    def update(self, t):
        triple = (t.state, t.action, t.next_state)
        self.counts[triple] += 1
        self.pair_counts[t.state, t.action] += 1
        self.reward_sums[triple] += t.reward

    def rows(self):
        for (s, a, ns), n in self.counts.items():
            yield (s, a, ns, n, self.pair_counts[s, a],
                   n / self.pair_counts[s, a], self.reward_sums[s, a, ns] / n)

    def evaluate(self, states, policy, sweeps=10000, tolerance=1e-6, exact=False):
        """Synchronous policy evaluation; withhold values affected by missing successors."""
        states = list(states)
        graph = defaultdict(list)
        for s, a, ns, n, total, prob, reward in self.rows():
            if a == policy(s):
                graph[s].append((ns, prob, reward))
        missing = {s for s in states if not graph[s]}
        affected = set(missing)
        changed = True
        while changed:
            changed = False
            for s in states:
                if s not in affected and any(ns != END and (ns not in states or ns in affected)
                                             for ns, _, _ in graph[s]):
                    affected.add(s)
                    changed = True
        valid = [s for s in states if s not in affected]
        values = {s: 0.0 for s in valid}
        history = [values.copy()] if exact else []
        delta = None
        iterations = 0
        for i in range(1, sweeps + 1):
            new = {s: sum(p * (r + GAMMA * (0 if ns == END else values[ns]))
                          for ns, p, r in graph[s]) for s in valid}
            delta = max((abs(new[s] - values[s]) for s in valid), default=0.0)
            values = new
            iterations = i
            if exact:
                history.append(values.copy())
            elif delta <= tolerance:
                break
        return values, {'sweeps': iterations, 'delta': delta,
                        'converged': delta is not None and delta <= tolerance,
                        'missing': missing, 'affected': affected - missing}, history


class MonteCarlo:
    def __init__(self):
        self.sums = defaultdict(float)
        self.counts = Counter()

    def update_episode(self, episode):
        if not episode or not episode[-1].terminated:
            raise ValueError('Monte Carlo needs a complete episode')
        g = 0.0
        rows = []
        for t in reversed(episode):
            g = t.reward + GAMMA * g
            self.sums[t.state] += g
            self.counts[t.state] += 1
            rows.append((t, g))
        return list(reversed(rows))

    def values(self):
        return {s: total / self.counts[s] for s, total in self.sums.items()}


class TD:
    def __init__(self):
        self.v = defaultdict(float)
        self.counts = Counter()

    def update(self, t):
        old = self.v[t.state]
        future = 0.0 if t.terminated else self.v.get(t.next_state, 0.0)
        target = t.reward + GAMMA * future
        new = old + ALPHA * (target - old)
        self.v[t.state] = new
        self.counts[t.state] += 1
        return old, t.reward, future, target, new


class QLearning:
    def __init__(self):
        self.q = defaultdict(float)
        self.counts = Counter()

    def value(self, s, a):
        return self.q.get((s, a), 0.0)

    def best(self, s):
        return max(self.value(s, a) for a in ACTIONS)

    def greedy_actions(self, s):
        best = self.best(s)
        return [a for a in ACTIONS if self.value(s, a) == best]

    def action(self, s, rng, epsilon=0.0):
        if epsilon > 0 and rng.random() < epsilon:
            return rng.choice(ACTIONS)
        return rng.choice(self.greedy_actions(s))

    def update(self, t):
        old = self.value(t.state, t.action)
        future = 0.0 if t.terminated else self.best(t.next_state)
        target = t.reward + GAMMA * future
        new = old + ALPHA * (target - old)
        self.q[t.state, t.action] = new
        self.counts[t.state, t.action] += 1
        return old, t.reward, future, target, new
