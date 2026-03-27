#!/usr/bin/env python3

import argparse
import math
import shutil
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class _Rule:
    lhs: str
    rhs: tuple[str, ...]
    weight: float


@dataclass(frozen=True)
class _ItemKey:
    rule_idx: int
    dot: int
    origin: int


@dataclass
class _BackPointer:
    kind: str
    prev_col: int
    prev_idx: int
    token: str | None = None
    child_col: int | None = None
    child_idx: int | None = None


@dataclass
class _Item:
    key: _ItemKey
    best_weight: float
    bp: _BackPointer | None


class _ChartSet:
    def __init__(self) -> None:
        self.items: list[_Item] = []
        self.index: dict[_ItemKey, int] = {}
        self.agenda: deque[int] = deque()
        self.in_agenda: set[int] = set()

    def _enqueue(self, idx: int) -> None:
        if idx not in self.in_agenda:
            self.in_agenda.add(idx)
            self.agenda.append(idx)

    def pop_agenda(self) -> int:
        idx = self.agenda.popleft()
        self.in_agenda.remove(idx)
        return idx

    def push_or_relax(self, key: _ItemKey, cand_weight: float, cand_bp: _BackPointer | None) -> int:
        idx = self.index.get(key)
        if idx is None:
            idx = len(self.items)
            self.index[key] = idx
            self.items.append(_Item(key=key, best_weight=cand_weight, bp=cand_bp))
            self._enqueue(idx)
            return idx

        if cand_weight < self.items[idx].best_weight:
            self.items[idx].best_weight = cand_weight
            self.items[idx].bp = cand_bp
            self._enqueue(idx)
        return idx


def _load_grammar(path: str):
    rules: list[_Rule] = []
    by_lhs: dict[str, list[int]] = {}
    nonterminals: set[str] = set()

    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 3:
            continue

        prob = float(parts[0])
        lhs = parts[1]
        if len(parts) >= 4 and parts[2] == "->":
            rhs = tuple(parts[3:])
        else:
            rhs = tuple(parts[2:])
        weight = float("inf") if prob <= 0.0 else -math.log2(prob)

        idx = len(rules)
        rules.append(_Rule(lhs=lhs, rhs=rhs, weight=weight))
        by_lhs.setdefault(lhs, []).append(idx)
        nonterminals.add(lhs)

    return rules, by_lhs, nonterminals


def _sentence_lines(path: str):
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line:
            yield line.split()


def _parse_one(words: list[str], rules: list[_Rule], by_lhs: dict[str, list[int]], nonterminals: set[str], start_symbol: str = "ROOT"):
    n = len(words)
    chart = [_ChartSet() for _ in range(n + 1)]

    for rule_idx in by_lhs.get(start_symbol, []):
        chart[0].push_or_relax(_ItemKey(rule_idx, 0, 0), rules[rule_idx].weight, None)

    for i in range(n + 1):
        while chart[i].agenda:
            idx = chart[i].pop_agenda()
            item = chart[i].items[idx]
            rule = rules[item.key.rule_idx]

            if item.key.dot == len(rule.rhs):
                completed_lhs = rule.lhs
                origin_col = item.key.origin
                for waiting_idx, waiting in enumerate(chart[origin_col].items):
                    waiting_rule = rules[waiting.key.rule_idx]
                    if waiting.key.dot < len(waiting_rule.rhs) and waiting_rule.rhs[waiting.key.dot] == completed_lhs:
                        new_key = _ItemKey(waiting.key.rule_idx, waiting.key.dot + 1, waiting.key.origin)
                        new_bp = _BackPointer(
                            kind="complete",
                            prev_col=origin_col,
                            prev_idx=waiting_idx,
                            child_col=i,
                            child_idx=idx,
                        )
                        chart[i].push_or_relax(new_key, waiting.best_weight + item.best_weight, new_bp)
                continue

            next_sym = rule.rhs[item.key.dot]
            if next_sym in nonterminals:
                for pred_rule_idx in by_lhs.get(next_sym, []):
                    chart[i].push_or_relax(_ItemKey(pred_rule_idx, 0, i), rules[pred_rule_idx].weight, None)
            elif i < n and words[i] == next_sym:
                new_key = _ItemKey(item.key.rule_idx, item.key.dot + 1, item.key.origin)
                new_bp = _BackPointer(kind="scan", prev_col=i, prev_idx=idx, token=next_sym)
                chart[i + 1].push_or_relax(new_key, item.best_weight, new_bp)

    best_idx = None
    best_weight = float("inf")
    for idx, item in enumerate(chart[n].items):
        rule = rules[item.key.rule_idx]
        if rule.lhs == start_symbol and item.key.origin == 0 and item.key.dot == len(rule.rhs):
            if item.best_weight < best_weight:
                best_weight = item.best_weight
                best_idx = idx

    if best_idx is None:
        return None, None, chart

    memo_trees: dict[tuple[int, int], tuple[str, list]] = {}
    memo_children: dict[tuple[int, int], list] = {}

    def build_children(col_idx: int, item_idx: int):
        mark = (col_idx, item_idx)
        if mark in memo_children:
            return memo_children[mark]

        state = chart[col_idx].items[item_idx]
        if state.key.dot == 0 or state.bp is None:
            memo_children[mark] = []
            return []

        bp = state.bp
        if bp.kind == "scan":
            children = build_children(bp.prev_col, bp.prev_idx) + [bp.token]
            memo_children[mark] = children
            return children

        children = build_children(bp.prev_col, bp.prev_idx) + [build_tree(bp.child_col, bp.child_idx)]
        memo_children[mark] = children
        return children

    def build_tree(col_idx: int, item_idx: int):
        mark = (col_idx, item_idx)
        if mark in memo_trees:
            return memo_trees[mark]

        state = chart[col_idx].items[item_idx]
        node = (rules[state.key.rule_idx].lhs, build_children(col_idx, item_idx))
        memo_trees[mark] = node
        return node

    return build_tree(n, best_idx), best_weight, chart


def _tree_to_str(node):
    label, children = node
    parts = []
    for child in children:
        if isinstance(child, tuple):
            parts.append(_tree_to_str(child))
        else:
            parts.append(child)
    return f"({label})" if not parts else f"({label} {' '.join(parts)})"


def _item_to_str(item: _Item, rules: list[_Rule]) -> str:
    rule = rules[item.key.rule_idx]
    rhs = list(rule.rhs)
    rhs.insert(item.key.dot, "•")
    return f"[{rule.lhs} -> {' '.join(rhs)}, {item.key.origin}] w={item.best_weight:.6f}"


def _print_chart(chart: list[_ChartSet], rules: list[_Rule]) -> None:
    for col_idx, col in enumerate(chart):
        print(f"Chart[{col_idx}] ({len(col.items)} items)")
        for i, item in enumerate(col.items):
            print(f"  {i:02d}: {_item_to_str(item, rules)}")


def _pretty_format_tree(tree_text: str) -> str:
    local_pretty = str(Path(__file__).with_name("prettyprint"))
    pretty_cmd = local_pretty if Path(local_pretty).exists() else shutil.which("prettyprint")
    if not pretty_cmd:
        return tree_text

    try:
        proc = subprocess.run(
            [pretty_cmd],
            input=tree_text + "\n",
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        return tree_text
    return tree_text


def _main_assignment():
    parser = argparse.ArgumentParser()
    parser.add_argument("grammar")
    parser.add_argument("sentences")
    parser.add_argument("--pretty", action="store_true", help="Format parse trees with prettyprint if available")
    parser.add_argument("--chart", action="store_true", help="Print Earley chart columns for each parsed sentence")
    args = parser.parse_args()

    rules, by_lhs, nonterminals = _load_grammar(args.grammar)

    for words in _sentence_lines(args.sentences):
        tree, weight, chart = _parse_one(words, rules, by_lhs, nonterminals, start_symbol="ROOT")
        if tree is None:
            print("NONE")
        else:
            tree_text = _tree_to_str(tree)
            if args.pretty:
                tree_text = _pretty_format_tree(tree_text)
            print(tree_text)
            print(f"{weight:.6f}")

        if args.chart:
            _print_chart(chart, rules)


if __name__ == "__main__":
    _main_assignment()
    raise SystemExit(0)

"""
Probabilistic Earley Parser — Assignment Submission
Usage: ./parse.py <grammar.gr> <sentences.sen>

Implements all three tutorial tasks:
  Task 1 — calculate_tree_prob()  : PCFG parse-tree probability
  Task 2 — EarleyState.is_complete(): dot-at-end check
  Task 3 — Chart.add()            : Viterbi collision / max-step

Plus full Earley parsing with:
  - Predict / Scan / Complete operations
  - O(1) duplicate checking via hash map  (O(n²) space, O(n³) time)
  - All-parses forest unpacking with memoisation + cycle guard
  - LISP-style tree output compatible with prettyprint

Grammar file format (Eisner/JHU):
    <prob>  <LHS>  ->  <RHS1>  [<RHS2> ...]
"""

import sys
import math
from collections import defaultdict


# ═══════════════════════════════════════════════════════════════
# TASK 1 — PCFG: Calculate Parse Tree Probability
# ═══════════════════════════════════════════════════════════════

def calculate_tree_prob(tree, grammar):
    """
    Recursively calculate P(T) = ∏ P(ruleᵢ) for all rules used in tree T.

    Args:
        tree    : str (terminal) OR tuple (lhs, child1, child2, ...)
        grammar : dict { (lhs, rhs1, rhs2, ...) : probability }

    Returns:
        float — total probability of the parse tree

    Example:
        tree = ('S', ('NP', ('N', 'time')), ('VP', ('V', 'flies'), ...))
    """
    # Base case: terminal word — no rule applied, contributes prob 1.0
    if not isinstance(tree, tuple):
        return 1.0

    # 1. Extract the rule key: (lhs, child_symbol1, child_symbol2, ...)
    lhs      = tree[0]
    children = tree[1:]
    rhs_labels = tuple(c if isinstance(c, str) else c[0] for c in children)
    rule_key   = (lhs,) + rhs_labels

    # Look up this rule's probability
    rule_prob = grammar.get(rule_key, 0.0)

    # 2. Multiply in the probabilities of all child subtrees (recursive)
    child_prob = 1.0
    for child in children:
        child_prob *= calculate_tree_prob(child, grammar)

    return rule_prob * child_prob


# ═══════════════════════════════════════════════════════════════
# TASK 2 — EarleyState: chart item  [X → α • β, i, j, prob]
# ═══════════════════════════════════════════════════════════════

class EarleyState:
    """
    One item in the Earley chart.

    Fields match the tutorial exactly:
        lhs      (X)     — left-hand side non-terminal
        parsed   (α)     — symbols already matched (before dot)
        expected (β)     — symbols still expected  (after dot)
        i                — chart position where this rule started
        j                — current position (end of α so far)
        prob             — best Viterbi probability for this derivation
    """

    __slots__ = ('lhs', 'parsed', 'expected', 'i', 'j', 'prob')

    def __init__(self, lhs, parsed, expected, i, j, prob=1.0):
        self.lhs      = lhs
        self.parsed   = tuple(parsed)
        self.expected = tuple(expected)
        self.i        = i
        self.j        = j
        self.prob     = prob

    # ── Task 2 ──────────────────────────────────────────────────
    def is_complete(self):
        """
        Return True if the dot is at the END of the rule,
        i.e. β (expected) is empty — nothing left to parse.
        """
        return len(self.expected) == 0
    # ────────────────────────────────────────────────────────────

    def next_symbol(self):
        """Symbol immediately after the dot, or None if complete."""
        return self.expected[0] if self.expected else None

    def key(self):
        """
        Identity key for deduplication: (lhs, parsed, expected, i, j).
        Ignores prob — two states are 'the same item' regardless of weight.
        Used for O(1) chart lookup.
        """
        return (self.lhs, self.parsed, self.expected, self.i, self.j)

    def __eq__(self, other):
        return self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        before = ' '.join(self.parsed)
        after  = ' '.join(self.expected)
        dot    = f"{before} • {after}".strip()
        return f"[{self.lhs} → {dot}, {self.i}, {self.j}, p={self.prob:.6f}]"


# ═══════════════════════════════════════════════════════════════
# TASK 3 — Chart column with O(1) Viterbi collision handling
# ═══════════════════════════════════════════════════════════════

class Chart:
    """
    One column of the Earley chart (all items ending at position j).

    Uses a hash-map index for O(1) duplicate checking, ensuring the
    overall algorithm stays within O(n²) space and O(n³) time.
    """

    def __init__(self):
        self.items = []     # EarleyState list — in arrival order (for agenda)
        self.index = {}     # key() → index in self.items   (O(1) lookup)

    # ── Task 3 ──────────────────────────────────────────────────
    def add(self, new_state):
        """
        Viterbi Max Step: add new_state to this chart column.

        - If the item is NEW            → append it, return True.
        - If the item ALREADY EXISTS:
            - If new prob is HIGHER     → update weight, return True.
            - Otherwise                 → discard, return False.

        Returning True signals to the outer loop that downstream items
        may need to be reprocessed (weight changed).
        """
        k = new_state.key()

        if k in self.index:
            # Collision found — update if the new probability is higher
            idx = self.index[k]
            if new_state.prob > self.items[idx].prob:
                self.items[idx].prob = new_state.prob
                return True   # weight improved
            return False      # already have a better or equal derivation

        # No match found — append the brand new state
        self.index[k] = len(self.items)
        self.items.append(new_state)
        return True
    # ────────────────────────────────────────────────────────────

    def __len__(self):    return len(self.items)
    def __iter__(self):   return iter(self.items)
    def __getitem__(self, i): return self.items[i]


# ═══════════════════════════════════════════════════════════════
# Grammar loader  (Eisner .gr format)
# ═══════════════════════════════════════════════════════════════

class Grammar:
    """
    Loads a PCFG from a .gr file.
    Each line: <prob>  <LHS>  ->  <RHS_sym> [<RHS_sym> ...]
    """

    def __init__(self, path):
        self.rules        = []                   # (log_prob, lhs, rhs_tuple)
        self.by_lhs       = defaultdict(list)    # lhs → [rule indices]
        self.nonterminals = set()
        self.terminals    = set()
        self._load(path)

    def _load(self, path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                prob  = float(parts[0])
                lhs   = parts[1]
                # parts[2] == '->'
                rhs   = tuple(parts[3:])
                if not rhs:
                    continue
                lp  = math.log(prob) if prob > 0 else -1e300
                idx = len(self.rules)
                self.rules.append((lp, lhs, rhs))
                self.by_lhs[lhs].append(idx)
                self.nonterminals.add(lhs)

        # Everything that is never a LHS is a terminal
        for _, _, rhs in self.rules:
            for sym in rhs:
                if sym not in self.nonterminals:
                    self.terminals.add(sym)

    def is_terminal(self, sym):    return sym in self.terminals
    def is_nonterminal(self, sym): return sym in self.nonterminals

    def rules_for(self, lhs):
        for idx in self.by_lhs.get(lhs, []):
            yield self.rules[idx]

    def as_prob_dict(self):
        """Return grammar as {(lhs, *rhs): prob} for calculate_tree_prob."""
        return {
            (lhs,) + rhs: math.exp(lp)
            for lp, lhs, rhs in self.rules
        }


# ═══════════════════════════════════════════════════════════════
# Three core Earley operations
# ═══════════════════════════════════════════════════════════════

def _predict(chart_j, state, j, grammar):
    """
    PREDICT (top-down):
    Dot before non-terminal B → add [B → • γ, j, j] for every B-rule.
    Initial prob = rule's own probability (inherited from grammar).
    """
    B = state.next_symbol()
    for lp, lhs, rhs in grammar.rules_for(B):
        chart_j.add(EarleyState(lhs, (), rhs, j, j, math.exp(lp)))


def _scan(chart_next, state, j, word):
    """
    SCAN (bottom-up match):
    Dot before terminal w, and w == words[j] → advance dot into chart[j+1].
    Probability carried forward unchanged.
    """
    new = EarleyState(
        state.lhs,
        state.parsed   + (state.expected[0],),
        state.expected[1:],
        state.i,
        j + 1,
        state.prob
    )
    chart_next.add(new)


def _complete(chart_j, chart_orig, completed, j, grammar):
    """
    COMPLETE (roll-up):
    completed = [B → γ •, k, j] successfully parsed B spanning [k,j].
    For every item in chart[k] waiting on B, advance its dot.

    Viterbi probability (slide 10 of tutorial):
        new_prob = p1 × p2
    where p1 = parent's accumulated prob, p2 = completed subtree's prob.
    """
    B = completed.lhs
    for parent in chart_orig:
        if parent.next_symbol() == B:
            new_prob = parent.prob * completed.prob
            new = EarleyState(
                parent.lhs,
                parent.parsed   + (B,),
                parent.expected[1:],
                parent.i,
                j,
                new_prob
            )
            chart_j.add(new)


# ═══════════════════════════════════════════════════════════════
# Full Earley parse
# ═══════════════════════════════════════════════════════════════

def earley_parse(grammar, words, start='S'):
    """
    Run probabilistic Earley parsing on `words`.

    Returns:
        chart   : list[Chart],  chart[0..n]
        success : bool
    """
    n     = len(words)
    chart = [Chart() for _ in range(n + 1)]

    # Seed chart[0] with all start-symbol rules
    for lp, lhs, rhs in grammar.rules_for(start):
        chart[0].add(EarleyState(lhs, (), rhs, 0, 0, math.exp(lp)))

    for j in range(n + 1):
        k = 0
        while k < len(chart[j].items):
            state = chart[j].items[k]   # safe: index-based, chart[j] may grow

            if state.is_complete():
                _complete(chart[j], chart[state.i], state, j, grammar)
            else:
                sym = state.next_symbol()
                if grammar.is_nonterminal(sym):
                    _predict(chart[j], state, j, grammar)
                elif j < n and sym == words[j]:
                    _scan(chart[j + 1], state, j, words[j])
            k += 1

    success = any(
        s.lhs == start and s.is_complete() and s.i == 0
        for s in chart[n]
    )
    return chart, success


# ═══════════════════════════════════════════════════════════════
# All-parses forest unpacker
# Returns every (tree_tuple, log_prob) pair — not just the Viterbi best.
# Uses memoisation + cycle guard to handle recursive grammars safely.
# ═══════════════════════════════════════════════════════════════

def _find_completed(chart, end, lhs, origin):
    """Find all completed items [lhs → γ•, origin, end] in chart[end]."""
    return [
        s for s in chart[end]
        if s.lhs == lhs and s.is_complete() and s.i == origin
    ]


def _unpack_children(chart, grammar, end, state, memo, visiting):
    """
    Enumerate all possible child-list sequences for `state` which ends at `end`.
    Returns list of (children_tuple, log_prob_sum).

    `state` may be partially or fully built (dot at any position).
    We peel off the rightmost symbol at each step, find all completions
    for it, recurse left, and combine.
    """
    key = (end, state.key())
    if key in memo:
        return memo[key]
    if key in visiting:
        return []          # cycle — stop
    visiting.add(key)

    results = []

    if len(state.parsed) == 0:
        # Dot at start — no children
        results = [((), 0.0)]
    else:
        # Last parsed symbol
        last_sym = state.parsed[-1]

        # Build the "left" state: same rule, dot one step earlier, same span start
        # We need to find items in chart[*] that represent the left part.
        # The left part ends at some midpoint `mid` where the last symbol started.

        if grammar.is_terminal(last_sym):
            # Scanned terminal: mid = end - 1
            mid = end - 1
            leaf = last_sym

            # Build left state for the prefix (parsed[:-1])
            left_state = EarleyState(
                state.lhs,
                state.parsed[:-1],
                (last_sym,) + state.expected,
                state.i,
                mid,
                1.0
            )
            # Find the actual left state in chart[mid] to get correct prob
            left_candidates = [
                s for s in chart[mid]
                if s.lhs == state.lhs
                   and s.parsed == state.parsed[:-1]
                   and s.i == state.i
            ]
            if not left_candidates:
                left_results = [((), 0.0)]
            else:
                left_results = _unpack_children(chart, grammar, mid, left_candidates[0], memo, visiting)

            for (left_children, left_lp) in left_results:
                results.append((left_children + (leaf,), left_lp))

        else:
            # Completed non-terminal: find all items [last_sym → γ•, mid, end]
            # mid ranges over possible split points
            for mid in range(state.i, end + 1):
                completed_items = _find_completed(chart, end, last_sym, mid)
                if not completed_items:
                    continue

                # Left state ends at mid
                left_candidates = [
                    s for s in chart[mid]
                    if s.lhs == state.lhs
                       and s.parsed == state.parsed[:-1]
                       and s.i == state.i
                ]
                if not left_candidates:
                    continue

                left_results = _unpack_children(chart, grammar, mid, left_candidates[0], memo, visiting)

                for comp in completed_items:
                    right_trees = _unpack_item(chart, grammar, end, comp, memo, visiting)
                    for (left_children, left_lp) in left_results:
                        for (right_tree, right_lp) in right_trees:
                            results.append((
                                left_children + (right_tree,),
                                left_lp + right_lp
                            ))

    visiting.discard(key)
    memo[key] = results
    return results


def _unpack_item(chart, grammar, end, state, memo, visiting):
    """
    Unpack a COMPLETED state into all (tree, log_prob) pairs.
    """
    key = ('item', end, state.key())
    if key in memo:
        return memo[key]
    if key in visiting:
        return []
    visiting.add(key)

    # Get rule log_prob
    lp = 0.0
    for rlp, lhs, rhs in grammar.rules_for(state.lhs):
        if lhs == state.lhs and rhs == state.parsed:
            lp = rlp
            break

    child_results = _unpack_children(chart, grammar, end, state, memo, visiting)

    results = []
    for (children, children_lp) in child_results:
        tree = (state.lhs,) + children
        results.append((tree, lp + children_lp))

    # Deduplicate by tree string
    seen  = set()
    dedup = []
    for (tree, lp2) in results:
        s = tree_to_string(tree)
        if s not in seen:
            seen.add(s)
            dedup.append((tree, lp2))

    visiting.discard(key)
    memo[key] = dedup
    return dedup


def all_parses(chart, grammar, n, start='S'):
    """
    Enumerate all complete parse trees for start symbol spanning [0,n].
    Returns list of (tree_tuple, log_prob) sorted by prob descending.
    """
    memo     = {}
    visiting = set()
    results  = []

    for state in chart[n]:
        if state.lhs == start and state.is_complete() and state.i == 0:
            trees = _unpack_item(chart, grammar, n, state, memo, visiting)
            results.extend(trees)

    # Deduplicate
    seen  = set()
    dedup = []
    for (tree, lp) in results:
        s = tree_to_string(tree)
        if s not in seen:
            seen.add(s)
            dedup.append((tree, lp))

    dedup.sort(key=lambda x: x[1], reverse=True)
    return dedup


# ═══════════════════════════════════════════════════════════════
# Tree utilities
# ═══════════════════════════════════════════════════════════════

def tree_to_string(tree):
    """
    Flat LISP-style bracketing — one line, suitable for prettyprint.
    ('S', ('NP', 'time'), ('VP', 'flies')) → '(S (NP time) (VP flies))'
    """
    if isinstance(tree, str):
        return tree
    label    = tree[0]
    children = tree[1:]
    if not children:
        return f'({label})'
    inner = ' '.join(tree_to_string(c) for c in children)
    return f'({label} {inner})'


# ═══════════════════════════════════════════════════════════════
# Chart display
# ═══════════════════════════════════════════════════════════════

def print_chart(chart, words):
    for j, col in enumerate(chart):
        if j == 0:
            label = "Chart[0] — Start"
        elif j <= len(words):
            label = f"Chart[{j}] — after '{words[j-1]}'"
        else:
            label = f"Chart[{j}]"
        print(f"\n{'─'*55}")
        print(f"  {label}")
        print(f"{'─'*55}")
        for idx, s in enumerate(col):
            before = ' '.join(s.parsed)
            after  = ' '.join(s.expected)
            dot    = f"{before} • {after}".strip()
            rule   = f"{s.lhs} → {dot}"
            print(f"  {idx:3d}: [{s.i},{j}]  {rule:<38}  p={s.prob:.6f}")


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    if len(sys.argv) < 3:
        print("Usage: ./parse.py <grammar.gr> <sentences.sen>", file=sys.stderr)
        sys.exit(1)

    grammar_file  = sys.argv[1]
    sentence_file = sys.argv[2]
    start_symbol  = 'S'

    grammar   = Grammar(grammar_file)
    prob_dict = grammar.as_prob_dict()   # for Task 1 verification

    with open(sentence_file) as f:
        sentences = [ln.strip() for ln in f if ln.strip()]

    for sent_num, sentence in enumerate(sentences, 1):
        words = sentence.split()

        print(f"\n{'═'*60}")
        print(f"Sentence {sent_num}: {sentence}")
        print(f"{'═'*60}")

        chart, success = earley_parse(grammar, words, start=start_symbol)

        if not success:
            print("✗  PARSE FAILED — sentence not in grammar\n")
            print_chart(chart, words)
            continue

        # Unpack all parse trees
        parses = all_parses(chart, grammar, len(words), start=start_symbol)

        print(f"✓  PARSE SUCCEEDED — {len(parses)} parse(s) found\n")

        # Log-sum-exp for total probability mass
        if parses:
            max_lp   = parses[0][1]
            total_lp = max_lp + math.log(sum(math.exp(lp - max_lp) for _, lp in parses))
        else:
            total_lp = float('-inf')

        for pi, (tree, lp) in enumerate(parses, 1):
            share = math.exp(lp - total_lp) * 100.0 if total_lp > float('-inf') else 0.0

            # Task 1: verify probability via direct tree traversal
            task1_prob = calculate_tree_prob(tree, prob_dict)

            print(f"── Parse {pi} {'─'*44}")
            print(f"   log-prob        : {lp:.6f}")
            print(f"   prob (Earley)   : {math.exp(lp):.8f}")
            print(f"   prob (Task 1)   : {task1_prob:.8f}")
            print(f"   % of total      : {share:.1f}%")
            print(f"\n   {tree_to_string(tree)}\n")

        print(f"── Summary {'─'*49}")
        print(f"   Parses found         : {len(parses)}")
        print(f"   Total log-prob mass  : {total_lp:.6f}")
        print(f"   Best log-prob        : {parses[0][1]:.6f}\n")

        print_chart(chart, words)


if __name__ == '__main__':
    main()