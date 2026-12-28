"""Exact endgame solver (1-play kill, safe growth farming, multi-play DP, 1-draw redraw)."""
from dataclasses import dataclass
from itertools import combinations, product
import math
import random

from .precision_core import (
    CARD_ORDER_KEY,
    CARD_RANK,
    JUMP_STRAIGHT_MASKS_LIST,
    STRAIGHT_MASKS_LIST,
    CompiledScorer,
    EconomyRules,
    RootMove,
    add_growth,
    remove_by_mask,
    sort_codes,
)
from .precision_moves import fast_proposals, generate_discard_candidates


@dataclass(frozen=True, slots=True)
class ExactDecision:
    kind: int           # 0 = PLAY, 1 = DISCARD
    mask: int
    mode: str           # e.g. 'one_play_win', 'safe_growth_farm', 'multi_play_finish', 'exact_redraw'
    proof_status: str   # 'EXACT', 'CERTIFIED', 'ESTIMATED'
    est_win_rate: float = 1.0
    nodes: int = 0
    best_move: RootMove | None = None


def pick_one_play_win(
    root_moves: list[RootMove],
    need: int,
    scorer: CompiledScorer,
    growth_weights: tuple[float, ...],
    rounds_left: int,
) -> RootMove | None:
    """Among all 1-play winning moves (score >= need), maximize permanent growth then score."""
    winners = [m for m in root_moves if m.score >= need]
    if not winners:
        return None
    if rounds_left > 0 and scorer.active_grows:
        return max(
            winners,
            key=lambda m: (
                scorer.weighted_growth(m.gain, growth_weights),
                scorer.raw_red_gain(m.gain),
                m.score,
                -m.size,
                -m.mask,
            ),
        )
    return max(winners, key=lambda m: (m.score, -m.size, -m.mask))


def safe_growth_farm(
    hand_codes: tuple[int, ...],
    root_moves: list[RootMove],
    one_win: RootMove,
    need: int,
    plays: int,
    disc: int,
    available: int,
    scorer: CompiledScorer,
    growth_weights: tuple[float, ...],
    rounds_left: int,
    econ: EconomyRules,
    money: int | None,
) -> ExactDecision | None:
    """Optionally farm 1 extra guaranteed-safe play for significantly higher permanent growth.

    Strict invariants:
    1. plays >= 2, rounds_left > 0, active growth knowers exist.
    2. First play A satisfies F(A) < need - 1 (cannot accidentally end round or hit exact tie).
    3. Disjoint visible-card follow-up B (A & B == 0) satisfies F(A) + F(B; G+Δ(A), plays-1, d) >= need.
    4. Economic rule: only allowed when leftover play costs 0 coins (Role 4 边沁) OR
       (money >= 25 interest cap and extra permanent red >= 12 and rounds_left >= 3).
    5. Never creates an empty hand on pile == 0.
    """
    if (plays < 2 or rounds_left <= 0 or not scorer.active_grows or len(hand_codes) < 2
            or hand_codes != sort_codes(hand_codes)):
        # Don't promise a disjoint follow-up if the next sort could reorder slot effects.
        return None
    free_play = econ.remaining_play_income == 0
    if not free_play:
        if type(money) is not int or money < 25 or rounds_left < 3:
            return None

    base_wg = scorer.weighted_growth(one_win.gain, growth_weights)
    base_raw = scorer.raw_red_gain(one_win.gain)
    min_extra_raw = 4 if free_play else 12
    min_extra_wg = 4.0 if free_play else 14.0

    # Candidate first plays: must not end the round or tie target (strictly < need - 1), must have positive growth
    first_cands = [
        m for m in root_moves
        if m.score < need - 1 and scorer.raw_red_gain(m.gain) > 0
        and m.size < len(hand_codes)
    ]
    if not first_cands:
        return None

    # Sort first candidates by highest growth first
    first_cands.sort(
        key=lambda m: (scorer.weighted_growth(m.gain, growth_weights), scorer.raw_red_gain(m.gain), m.score),
        reverse=True,
    )
    second_last = (plays - 1) == 1

    # Group by gain signature to reuse second-play evaluations
    b_tables = {}
    best_farm = None
    best_key = (base_wg + min_extra_wg, base_raw + min_extra_raw, -1)

    for a in first_cands:
        rem_gap = need - a.score
        gsig = a.gain
        table = b_tables.get(gsig)
        if table is None:
            rows = []
            for b in root_moves:
                b_sc, _, _, b_gain = scorer.eval_codes(b.codes, second_last, disc, gsig)
                if b_sc > 0:
                    rows.append((scorer.weighted_growth(b_gain, growth_weights),
                                 scorer.raw_red_gain(b_gain), b_sc, b.mask, b_gain))
            rows.sort(reverse=True)
            b_tables[gsig] = rows
            table = rows

        for _, _, b_sc, b_mask, b_gain in table:
            if b_sc < rem_gap or a.mask & b_mask:
                continue
            tot_gain = add_growth(a.gain, b_gain)
            wg = scorer.weighted_growth(tot_gain, growth_weights)
            raw = scorer.raw_red_gain(tot_gain)
            if raw - base_raw >= min_extra_raw and wg - base_wg >= min_extra_wg:
                cand_key = (wg, raw, a.score + b_sc)
                if cand_key > best_key:
                    best_key = cand_key
                    best_farm = a
                # B rows are ordered by the same objective as the combined gain.
                break

    if best_farm is None:
        return None
    return ExactDecision(
        kind=0,
        mask=best_farm.mask,
        mode='safe_growth_farm',
        proof_status='CERTIFIED',
        est_win_rate=1.0,
        nodes=len(first_cands),
        best_move=best_farm,
    )


def certified_multi_play_finish(
    hand_codes: tuple[int, ...],
    root_moves: list[RootMove],
    need: int,
    plays: int,
    disc: int,
    scorer: CompiledScorer,
    growth_weights: tuple[float, ...],
    rounds_left: int,
    pile_empty: bool = False,
    max_nodes: int = 80000,
) -> ExactDecision | None:
    """Iterative-deepening certified multi-play in-hand finish (2..plays hands).

    - Tracks ALL 4 growth knowers + 最后一战 + discards accurately.
    - Prefer fewer plays. At depth two break ties by permanent growth, then score.
    - For depth==3..4 uses memoized DFS with optimistic upper bound pruning.
    """
    if plays < 2 or not root_moves or max_nodes <= 0 or len(hand_codes) < 2:
        return None
    # Re-sorting after a draw can change the order of card multipliers.
    if not pile_empty and hand_codes != sort_codes(hand_codes):
        return None
    # With no unused-card effects every padded play has a root submove
    # with identical points and growth that consumes fewer physical cards.
    if not scorer.has_unused_knower:
        root_moves = [m for m in root_moves if not m.unused]

    zero_g = (0,) * len(scorer.active_grows)
    nodes = 0

    max_gain = tuple(max(gains) for gains in zip(*(m.gain for m in root_moves)))
    # Bound even the best possible second play before constructing per-gain tables.
    if max_gain or (scorer.has_last_stand and plays == 2):
        second_ceiling = max(scorer.eval_codes(m.codes, plays == 2, disc, max_gain)[0] for m in root_moves)
    else:
        second_ceiling = root_moves[0].score

    # --- Depth 2 fast path ---
    b_tables = {}
    second_last = (plays == 2)
    best_d2 = None  # (wg, raw, total_score, -a.mask, a_move)

    for a in root_moves:
        if a.score + second_ceiling < need:
            break
        # The adapter rejects a zero remaining target even on an empty pile.
        if a.score >= need - 1 or a.size == len(hand_codes):
            continue
        rem_gap = need - a.score
        gsig = a.gain
        table = b_tables.get(gsig)
        if table is None:
            rows = []
            for b in root_moves:
                b_sc, _, _, b_gain = scorer.eval_codes(b.codes, second_last, disc, gsig)
                if b_sc > 0:
                    rows.append((b_sc, b.mask, b_gain))
            rows.sort(key=lambda r: -r[0])
            b_tables[gsig] = rows
            table = rows

        if not table or table[0][0] < rem_gap:
            continue

        for b_sc, b_mask, b_gain in table:
            if nodes >= max_nodes:
                break
            nodes += 1
            if b_sc < rem_gap:
                break
            if a.mask & b_mask:
                continue
            tot_g = add_growth(a.gain, b_gain)
            wg = scorer.weighted_growth(tot_g, growth_weights) if rounds_left > 0 else 0.0
            raw = scorer.raw_red_gain(tot_g) if rounds_left > 0 else 0
            key = (wg, raw, a.score + b_sc, -a.mask)
            if best_d2 is None or key > best_d2[:4]:
                best_d2 = (*key, a)
            # If no growth knowers or final round, highest-score disjoint B for this A is already found
            if not scorer.active_grows or rounds_left <= 0:
                break
        if nodes >= max_nodes:
            break

    if best_d2 is not None:
        return ExactDecision(
            kind=0,
            mask=best_d2[4].mask,
            mode='multi_play_finish_2',
            proof_status='CERTIFIED',
            est_win_rate=1.0,
            nodes=nodes,
            best_move=best_d2[4],
        )

    if plays < 3 or len(hand_codes) < 3 or nodes >= max_nodes:
        return None

    # --- Depth 3..plays memoized DFS (exact 4D growth + 最后一战) ---
    # Bound work even on ten/eleven-card hands with multiple active growth slots.
    dfs_budget = max_nodes if pile_empty else min(max_nodes, 25000)
    tables = {}

    def get_table(grown: tuple[int, ...], is_last: bool):
        key = (grown, is_last and scorer.has_last_stand)
        t = tables.get(key)
        if t is None:
            scored = []
            for idx, m in enumerate(root_moves):
                sc, _, _, gn = scorer.eval_codes(m.codes, is_last, disc, grown)
                if sc > 0:
                    scored.append((sc, idx, m.mask, gn))
            scored.sort(key=lambda r: -r[0])
            tables[key] = scored
            t = scored
        return t

    # A safe bound may reuse the best move and grant every growth dimension
    # its maximum simultaneously. Use the real turn for 最后一战 even when
    # searching for a line shorter than the number of remaining plays.
    upper = [root_moves[0].score, second_ceiling]
    max_depth = min(plays, len(hand_codes))
    for step in range(2, max_depth):
        optimistic = tuple(step * x for x in max_gain)
        rows = get_table(optimistic, step + 1 == plays)
        upper.append(rows[0][0] if rows else 0)

    for target_depth in range(3, max_depth + 1):
        if sum(upper[:target_depth]) < need:
            continue
        lost = set()
        tails = [sum(upper[i + 1:target_depth]) for i in range(target_depth)]

        def dfs(used_mask, rem_steps, actual_plays_left, grown, gap):
            nonlocal nodes
            # Skipping an exact tie makes failure non-monotone in the gap.
            state_key = (used_mask, rem_steps, grown, gap)
            if state_key in lost or nodes >= dfs_budget:
                return None
            table = get_table(grown, actual_plays_left == 1)
            remaining = len(hand_codes) - used_mask.bit_count()
            floor = gap - tails[target_depth - rem_steps]
            for sc, idx, mmask, gn in table:
                if sc < floor or nodes >= dfs_budget:
                    break
                nodes += 1
                if mmask & used_mask:
                    continue
                if sc >= gap:
                    return idx
                if sc == gap - 1 or remaining - mmask.bit_count() < rem_steps - 1:
                    continue
                next_g = add_growth(grown, gn)
                if dfs(used_mask | mmask, rem_steps - 1, actual_plays_left - 1, next_g, gap - sc) is not None:
                    return idx
            lost.add(state_key)
            return None

        hit_idx = dfs(0, target_depth, plays, zero_g, need)
        if hit_idx is not None:
            hit_move = root_moves[hit_idx]
            return ExactDecision(
                kind=0,
                mask=hit_move.mask,
                mode=f'multi_play_finish_{target_depth}',
                proof_status='CERTIFIED',
                est_win_rate=1.0,
                nodes=nodes,
                best_move=hit_move,
            )
        if nodes >= dfs_budget:
            break

    return None


def _scoring_subsets(entities, scorer, max_q):
    """Yield possible scoring cores, in draw order, preserving physical copies.

    Without kicker bonuses or radiation, removing all non-scoring cards
    leaves the same hand type, used cards and score. Only the cores matter.
    """
    if max_q == 1:
        # The pile may have a single card left but many possible identities.
        # Keep draw multiplicity and avoid combining multiple unknowns.
        visible = [e for e in entities if e[1]]
        for size in range(1, 6):
            yield from combinations(visible, size)
        for entity in entities:
            if entity[1]:
                continue
            for size in range(min(5, len(visible))):
                for kept in combinations(visible, size):
                    yield sorted((*kept, entity), key=lambda e: CARD_ORDER_KEY[e[0]])
        return
    if scorer.radiate or scorer.has_unused_knower:
        for n in range(1, 6):
            yield from combinations(entities, n)
        return

    ranks = [[] for _ in range(13)]
    suits = [[] for _ in range(4)]
    for entity in entities:
        c = entity[0]
        yield (entity,)
        ranks[CARD_RANK[c]].append(entity)
        suits[scorer.suits[c]].append(entity)
    groups = [g for g in ranks[::-1] if len(g) >= 2]
    for i, group in enumerate(groups):
        for size in (2, 3, 4):
            yield from combinations(group, size)
        for other in groups[i + 1:]:
            for a, b in ((2, 2), (3, 2), (2, 3)):
                for x in combinations(group, a):
                    for y in combinations(other, b):
                        yield x + y
    for group in suits:
        yield from combinations(group, 5)
    for run in (JUMP_STRAIGHT_MASKS_LIST if scorer.jump else STRAIGHT_MASKS_LIST):
        yield from product(*(ranks[r] for r in range(12, -1, -1) if run & (1 << r)))


def _draw_events(pool_size, max_q, rng):
    """One bit per physical draw. Large q use common random prefixes across masks."""
    sizes = [math.comb(pool_size, q) for q in range(1, max_q + 1)]
    exact = sum(sizes) <= 9000
    samples = [] if exact else [rng.sample(range(pool_size), max_q) for _ in range(768)]
    events = [0] * pool_size
    by_size = [0]
    pos = 0
    for q, size in enumerate(sizes, 1):
        start = pos
        draws = (combinations(range(pool_size), q) if exact or size <= len(samples)
                 else (sample[:q] for sample in samples))
        for draw in draws:
            bit = 1 << pos
            for j in draw:
                events[j] |= bit
            pos += 1
        by_size.append((1 << pos) - (1 << start))
    return events, by_size, exact


def _redraw_probabilities(hand, pool, max_q, need, scorer, rng):
    """Evaluate every legal mask at once by unioning winning draw events."""
    draw_bits, by_size, exact = _draw_events(len(pool), max_q, rng)
    entities = [(c, 1 << i, -1) for i, c in enumerate(hand)]
    entities.extend((c, 0, bits) for c, bits in zip(pool, draw_bits))
    entities.sort(key=lambda x: CARD_ORDER_KEY[x[0]])
    full = (1 << len(hand)) - 1
    wins = [0] * (full + 1)
    for subset in _scoring_subsets(entities, scorer, max_q):
        required = 0
        event = -1
        for _, bit, draws in subset:
            required |= bit
            event &= draws
            if not event:
                break
        # A kept-only combo cannot improve after consuming a discard, but
        # check it too in case a previously unsorted hand changes order.
        if event and event & ~wins[required]:
            combo = tuple(e[0] for e in subset)
            if scorer.eval_codes(combo, True, 0)[0] >= need:
                wins[required] |= event
    # Subset zeta transform with OR: each keep mask can use any winning
    # sub-hand. Multiple winners on the same draw count exactly once.
    for i in range(len(hand)):
        bit = 1 << i
        for kept in range(bit, full + 1):
            if kept & bit:
                wins[kept] |= wins[kept ^ bit]
    probs = {}
    for dm in range(1, full + 1):
        q = dm.bit_count()
        if q <= max_q:
            events = by_size[q]
            probs[dm] = (wins[full ^ dm] & events).bit_count() / events.bit_count()
    return probs, exact


def exact_last_redraw(
    hand_codes: tuple[int, ...],
    root_moves: list[RootMove],
    pool_codes: tuple[int, ...],
    available: int,
    need: int,
    scorer: CompiledScorer,
    rng: random.Random,
) -> ExactDecision:
    """Solve the final redraw. Dropping beyond available never improves a keep."""
    best = root_moves[0]
    max_q = min(5, len(hand_codes), available, len(pool_codes))
    if max_q <= 0:
        return ExactDecision(0, best.mask, 'empty_pool_fallback', 'EXACT', 0.0, 0, best)
    n = len(hand_codes) + len(pool_codes)
    # Large decks with arbitrary kicker effects or very many runs would
    # otherwise visit millions of five-card subsets. Keep that path explicit.
    # For radiate/unused_knower, _scoring_subsets enumerates all 1..5 subsets C(n, <=5),
    # which spikes >250ms at n=25; cap full subset enumeration at n <= 20.
    unstructured = scorer.radiate or scorer.has_unused_knower
    if max_q == 1 or (n <= 20 if unstructured else (
        n <= 25 or not (scorer.jump or scorer.alliance or len(set(pool_codes)) < len(pool_codes))
    )):
        probs, exact = _redraw_probabilities(hand_codes, pool_codes, max_q, need, scorer, rng)
    else:
        exact = False
        candidates = generate_discard_candidates(hand_codes, pool_codes, max_q, scorer, best, limit=16)
        samples = [rng.sample(pool_codes, max_q) for _ in range(256)]
        probs = {}
        for dm in candidates:
            kept = remove_by_mask(hand_codes, dm)
            q = dm.bit_count()
            draws = combinations(pool_codes, q) if q == 1 else (d[:q] for d in samples)
            wins = 0
            for draw in draws:
                hand = sort_codes(kept + list(draw))
                if any(scorer.eval_codes(c, True, 0)[0] >= need for c in fast_proposals(hand, scorer)):
                    wins += 1
            probs[dm] = wins / (len(pool_codes) if q == 1 else len(samples))

    dm = max(probs, key=lambda m: (probs[m], m.bit_count(), -m))
    return ExactDecision(1, dm, 'exact_last_redraw', 'EXACT' if exact else 'ESTIMATED',
                         probs[dm], len(probs), best)
