"""Precision shop engine (精算最优): real rollout valuation, zero CORE+1e6 bug, all Lagers unlocked."""
from dataclasses import dataclass
import math
import random
import time

from . import advise, es_value, market
from .precision_core import (
    CompiledScorer,
    GROW_NAMES,
    GROW_STEP,
    add_growth,
    build_pool,
    economy_for_role,
    sort_codes,
    stable_seed,
)
from .precision_play import rollout_from_state

# All modeled knowers supported by advise.evaluate + market
MODELED = es_value.MODELED
TARGETS_14 = es_value.TARGETS


@dataclass(frozen=True, slots=True)
class ShopPlan:
    kind: str                 # 'buy', 'swap', 'reroll', 'leave'
    slot: int | None = None   # index in offers list
    sell_index: int | None = None
    refund: int | None = None
    gain: float = 0.0
    reason: str = ''


def project_targets(round_no: int, total_rounds: int, role: int | None, cur_target: int | None) -> tuple[int, ...]:
    """Return tuple of future round targets (index 0 = next round = round_no + 1)."""
    left = max(0, total_rounds - round_no)
    if left == 0:
        return ()
    # Exact 14-round Red Rose / Lauren curve
    if total_rounds == 14 and role in (1, 3, None):
        return TARGETS_14[round_no:]

    # Smooth log-interpolated curve calibrated to observed cur_target (or default scale)
    log_t = [math.log(t) for t in TARGETS_14]

    def interp_log(frac: float) -> float:
        pos = max(0.0, min(1.0, frac)) * 13.0
        lo = int(pos)
        hi = min(13, lo + 1)
        alpha = pos - lo
        return log_t[lo] * (1.0 - alpha) + log_t[hi] * alpha

    denom = max(1, total_rounds - 1)
    cur_f = (round_no - 1) / denom
    base_log = interp_log(cur_f)
    anchor = cur_target if (cur_target and cur_target >= 100) else int(round(math.exp(base_log)))
    out = []
    for r_next in range(round_no + 1, total_rounds + 1):
        nf = (r_next - 1) / denom
        est = int(round(anchor * math.exp(interp_log(nf) - base_log)))
        out.append(max(150, est))
    return tuple(out)


def refund_for(k: dict) -> int | None:
    """Strict safe refund calculation (never sells fated, unverified, or 特权)."""
    name = k.get('name')
    if (
        k.get('fated') is not False
        or market.sale_status({'desc': k.get('description')}) is False
        or name == '特权'
        or name not in MODELED
        or type(k.get('paid')) is not int
        or not 2 <= k['paid'] <= 18
    ):
        return None
    return k['paid'] // 2


def _apply_round_growth(knowers: list[dict], scorer: CompiledScorer, grown: tuple[int, ...], kuxiu_triggered: bool) -> list[dict]:
    """Return new knower list with observed round growth applied (never mutates input)."""
    out = [dict(k) for k in knowers]
    if grown and scorer.active_grows:
        for d_pos, d in enumerate(scorer.active_grows):
            inc = grown[d_pos] * GROW_STEP[d]
            if inc:
                gname = GROW_NAMES[d]
                for k in out:
                    if k.get('name') == gname:
                        k['red'] = k.get('red', 0) + inc
    if kuxiu_triggered:
        for k in out:
            if k.get('name') == '苦修':
                k['mult'] = round(k.get('mult', 1) + 0.3, 2)
    return out


def _project_knowers(knowers: list[dict], avg_red_per_round: dict[str, float], avg_kuxiu_per_round: float, delta_rounds: int) -> list[dict]:
    """Project measured per-round growth forward by delta_rounds."""
    if delta_rounds <= 0:
        return knowers
    out = [dict(k) for k in knowers]
    for k in out:
        name = k.get('name', '')
        r_inc = avg_red_per_round.get(name, 0.0)
        if r_inc > 0:
            k['red'] = k.get('red', 0) + r_inc * delta_rounds
        if name == '苦修' and avg_kuxiu_per_round > 0:
            k['mult'] = round(k.get('mult', 1) + 0.3 * avg_kuxiu_per_round * delta_rounds, 2)
    return out


class PrecisionShop:
    """Real-rollout multi-round shop evaluator with survival-first objective and zero +1e6 bias."""

    def __init__(
        self,
        st: dict,
        money: int,
        round_no: int,
        total_rounds: int,
        *,
        role: int | None = None,
        cur_target: int | None = None,
    ):
        self.st = dict(st, enhanced=True, no_face=st.get('no_face', role == 3))
        self.money = int(money)
        self.round_no = int(round_no)
        self.total_rounds = int(total_rounds)
        self.role = role
        self.left = max(0, total_rounds - round_no)
        self.econ = economy_for_role(role)
        self.targets = project_targets(round_no, total_rounds, role, cur_target)

        # Clean base_hand (caller must pass base_hand WITHOUT 特权; safeguard >= 1)
        self.base_hand = max(1, int(st.get('base_hand', 10 if role == 5 else 8)))
        self.max_plays = max(1, int(st.get('max_plays', 3 if role == 2 else 4)))
        self.max_disc = max(0, int(st.get('max_disc', 3)))

        # Build base deck for this role once
        pool_st = dict(
            suits=st.get('suits') or ('MF' if role == 6 else 'MRSF'),
            copies=st.get('copies', 2 if role == 6 else 1),
            no_face=bool(st.get('no_face', role == 3)),
            seen=(),
        )
        self.full_deck = list(build_pool((), pool_st).cards)
        self._deck_cache = {}
        self._val_cache = {}
        self._survivors = {}

    def _get_decks(self, n_decks: int, salt: int = 0) -> list[list[int]]:
        key = (n_decks, salt)
        decks = self._deck_cache.get(key)
        if decks is None:
            seed = stable_seed('precision_shop_v1', self.role, self.round_no, self.total_rounds, salt)
            rng = random.Random(seed)
            decks = []
            for _ in range(n_decks):
                d = list(self.full_deck)
                rng.shuffle(d)
                decks.append(d)
            self._deck_cache[key] = decks
        return decks

    def _hand_size(self, st: dict) -> int:
        return self.base_hand + sum(1 for k in st['knowers'] if k.get('name') == '特权')

    def _state_key(self, st: dict, n_decks: int):
        ks = tuple(
            (k.get('id'), k.get('name'), k.get('red', 0), k.get('blue', 0),
             k.get('mult', 1), k.get('joy', 1))
            for k in st['knowers']
        )
        lv = tuple(sorted((h, tuple(v)) for h, v in st['levels'].items() if v))
        return (ks, lv, n_decks)

    def evaluate_loadout(self, st: dict, n_decks: int = 10) -> tuple[float, float, float]:
        """Return weighted progress, next-round survival and smooth coverage.

        Each sampled path carries its own growth into the next simulated
        round. Intervening rounds are approximated by discounted growth,
        without estimating additional losses on the skipped rounds.
        """
        if not self.targets:
            return 0.0, 1.0, 1.0
        if n_decks <= 0:
            raise ValueError('n_decks must be positive')
        key = self._state_key(st, n_decks)
        if key in self._val_cache:
            return self._val_cache[key]

        hand_sz = self._hand_size(st)
        scorer = CompiledScorer(st)
        horizons = [(0, 1.0)]
        if self.left >= 2:
            horizons.append((1, .78))
        if self.left > 5:
            horizons.append((4, .55))
        if self.left >= 3:
            horizons.append((self.left - 1, .45))

        alive = list(range(n_decks))
        engines = [scorer] * n_decks
        held = [st['knowers']] * n_decks
        observed = [()] * n_decks
        kuxiu_hits = [0] * n_decks
        total = weight = 0.0
        saved = 0
        for j, (step, wgt) in enumerate(horizons):
            weight += wgt
            if not alive:
                continue
            salt = 101 * (step + 1) if step <= 1 else 303 + step
            decks = self._get_decks(n_decks, salt=salt)
            target = self.targets[step] + 1
            survivors = []
            smooth = 0.0
            cache = {}
            for i in alive:
                engine = engines[i]
                deck = decks[i]
                won, p, d, growth, score = rollout_from_state(
                    sort_codes(deck[:hand_sz]), deck[hand_sz:], self.max_plays,
                    self.max_disc, target, engine, engine.slot_growth_weights())
                smooth += score / (score + target)
                if not won:
                    continue
                survivors.append(i)
                if step == 0:
                    saved += p
                if j + 1 == len(horizons) or not (scorer.active_grows or scorer.has_kuxiu):
                    continue
                # Only project over gaps. An adjacent round always receives
                # the exact same slot increments as receipt() and won_round().
                kx = scorer.has_kuxiu and d >= 3
                observed[i] = add_growth(observed[i], growth)
                kuxiu_hits[i] += int(kx)
                sig = (engine, observed[i], kuxiu_hits[i], growth, kx)
                if sig not in cache:
                    ks = _apply_round_growth(held[i], scorer, growth, kx)
                    skipped = horizons[j + 1][0] - step - 1
                    if skipped:
                        rate = .85 / (j + 1)
                        red = {GROW_NAMES[dim]: rate * GROW_STEP[dim] * val
                               for dim, val in zip(scorer.active_grows, observed[i])}
                        ks = _project_knowers(ks, red, rate * kuxiu_hits[i], skipped)
                    cache[sig] = ks, CompiledScorer(dict(st, knowers=ks))
                held[i], engines[i] = cache[sig]

            # survivors / N is the product of successive conditional
            # survival rates. A failed path cannot re-enter a later round.
            alive = survivors
            if step == 0:
                next_survival = len(alive) / n_decks
                next_smooth = smooth / n_decks
                self._survivors[key] = frozenset(alive)
            total += wgt * (len(alive) + .20 * smooth) / n_decks

        if self.left > 1 and self.econ.remaining_play_income:
            total += .012 * saved / n_decks * min(self.left, 6) / 6
        result = (total * 2.5 / weight, next_survival, next_smooth)
        self._val_cache[key] = result
        return result

    def _economic_penalty(self, cost: int, uses_slot: bool) -> float:
        """Coin + interest + slot opportunity cost (0 on final shop; no interest for Role 4)."""
        left = self.left
        if left <= 1:
            return 0.0
        # Coin value per clue
        lam = 0.016 * min(left, 8) / 8.0
        pen = lam * cost
        if self.econ.interest_enabled:
            m = self.money
            cap = self.econ.interest_cap
            lost_int = min(cap, m // 5) - min(cap, max(0, m - cost) // 5)
            if lost_int > 0:
                pen += 0.010 * lost_int * min(left, 5) / 5.0
        if uses_slot:
            free = max(1, self.st['slots'] - len(self.st['knowers']))
            pen += 0.032 / free
        return pen

    def _income_bonus(self, name: str) -> float:
        """Value of 白银生长 (+4 clues/round for remaining shops)."""
        if name != '白银生长' or self.left <= 1:
            return 0.0
        lam = 0.016 * min(self.left, 8) / 8.0
        return 4.0 * max(0, self.left - 1) * lam * 0.85

    def candidates(self, items: list[dict], allow_sale: bool = True):
        """Yield all legal (kind, slot, sell_index, new_st, cost, uses_slot, refund)."""
        st = self.st
        held_names = {k['name'] for k in st['knowers']}
        free = st['slots'] - len(st['knowers'])

        for slot, item in enumerate(items):
            if not item:
                continue
            n = item.get('name')
            price = item.get('price')
            if type(price) is not int or not 1 <= price <= 18:
                continue
            if n in market.LAGER:
                if price > self.money:
                    continue
                h, b, r = market.LAGER[n]
                a, c = st['levels'].get(h, advise.BASE[h])
                new_lv = dict(st['levels'])
                new_lv[h] = [a + b, c + r]
                yield ('buy', slot, None, dict(st, levels=new_lv), price, False, 0)
            elif n in MODELED and n not in held_names:
                indices = [None] if free > 0 else (range(len(st['knowers'])) if allow_sale and free == 0 else ())
                for i in indices:
                    credit = 0 if i is None else refund_for(st['knowers'][i])
                    if credit is None or price > self.money + credit:
                        continue
                    remaining = [k for j, k in enumerate(st['knowers']) if j != i]
                    # Use the same effect recognition and slot eligibility as bought().
                    rated = market.rate(dict(st, knowers=remaining), n, item.get('desc') or '')
                    if not rated or not rated[1]:
                        continue
                    rec = dict(rated[1], paid=price, fated=market.sale_status(item) is False)
                    new_st = dict(st, knowers=remaining + [rec])
                    if i is not None:
                        ceiling = CompiledScorer(new_st).round_upper_bound(
                            self.full_deck, self._hand_size(new_st), self.max_plays, self.max_disc)
                        if not self.targets or ceiling <= self.targets[0]:
                            continue
                    yield ('buy' if i is None else 'swap', slot, i, new_st, price - credit, i is None, credit)

    def _net_gain(self, candidate, items, value_delta):
        _, slot, sold, _, cost, uses_slot, _ = candidate
        income = self._income_bonus(items[slot]['name'])
        if sold is not None:
            income -= self._income_bonus(self.st['knowers'][sold]['name'])
        return value_delta + income - self._economic_penalty(cost, uses_slot)

    def choose(
        self,
        items: list[dict],
        *,
        allow_sale: bool = True,
        allow_refresh: bool = False,
        refreshes: int = 0,
        refresh_price: int | None = None,
        deadline_ms: float | None = None,
    ) -> ShopPlan:
        """Two-stage survival-first deterministic shop selection."""
        if not self.targets:
            return ShopPlan('leave', reason='no_future_round')
        t0 = time.perf_counter() if deadline_ms is not None else 0.0
        cands = list(self.candidates(items, allow_sale=allow_sale))

        if cands:
            n1, top_k, n2 = (6, 4, 14) if len(cands) > 10 else (8, 5, 18)
            # Stage 1: Coarse screening
            if deadline_ms is not None and (time.perf_counter() - t0) * 1000.0 >= deadline_ms:
                return ShopPlan(kind='leave', gain=0.0, reason='deadline_hit')
            base_v1, base_s1, _ = self.evaluate_loadout(self.st, n_decks=n1)
            scored1 = []
            for cand in cands:
                kind, slot, sell_i, new_st, cost, uses_slot, credit = cand
                if deadline_ms is not None and (time.perf_counter() - t0) * 1000.0 >= deadline_ms * 0.55:
                    return ShopPlan(kind='leave', gain=0.0, reason='deadline_hit')
                v1, s1, _ = self.evaluate_loadout(new_st, n_decks=n1)
                net1 = self._net_gain(cand, items, v1 - base_v1)
                # Strict swap safety: never consider swaps that hurt next-round survival significantly
                if kind == 'swap' and (net1 <= 0.01 or s1 < base_s1 - 0.12):
                    continue
                if net1 > -0.04:
                    scored1.append((net1, cand))
            if deadline_ms is not None and (time.perf_counter() - t0) * 1000.0 >= deadline_ms:
                return ShopPlan(kind='leave', gain=0.0, reason='deadline_hit')

            if scored1:
                scored1.sort(key=lambda x: (-x[0], x[1][1], -1 if x[1][2] is None else x[1][2]))
                top_cands = [c for _, c in scored1[:top_k]]

                # Stage 2: Deep paired confirmation on top candidates
                if deadline_ms is not None and (time.perf_counter() - t0) * 1000.0 >= deadline_ms:
                    return ShopPlan(kind='leave', gain=0.0, reason='deadline_hit')
                base_v2, base_s2, _ = self.evaluate_loadout(self.st, n_decks=n2)
                best_plan = None
                best_net = 0.0
                for cand in top_cands:
                    kind, slot, sell_i, new_st, cost, uses_slot, credit = cand
                    if deadline_ms is not None and (time.perf_counter() - t0) * 1000.0 >= deadline_ms:
                        return ShopPlan(kind='leave', gain=0.0, reason='deadline_hit')
                    v2, s2, _ = self.evaluate_loadout(new_st, n_decks=n2)
                    net2 = self._net_gain(cand, items, v2 - base_v2)
                    if s2 < base_s2 or net2 <= 0:
                        continue
                    if kind == 'swap':
                        # An equal aggregate can hide losing a previously safe deck.
                        before = self._survivors[self._state_key(self.st, n2)]
                        after = self._survivors[self._state_key(new_st, n2)]
                        if not after or not before.issubset(after):
                            continue
                        min_swap_margin = 0.035 if self.left <= 2 else 0.025
                        if net2 <= min_swap_margin:
                            continue

                    if net2 > best_net:
                        best_net = net2
                        best_plan = ShopPlan(
                            kind=kind,
                            slot=slot,
                            sell_index=sell_i,
                            refund=credit if kind == 'swap' else None,
                            gain=round(net2, 4),
                            reason=f'{kind}:{items[slot]["name"]}',
                        )

                if deadline_ms is not None and (time.perf_counter() - t0) * 1000.0 >= deadline_ms:
                    return ShopPlan(kind='leave', gain=0.0, reason='deadline_hit')
                if best_plan is not None:
                    return best_plan

        # Reroll check (when no buy/swap is positive and refresh is allowed)
        if allow_refresh and refreshes in (0, 1) and (
                deadline_ms is None or (time.perf_counter() - t0) * 1000.0 < deadline_ms):
            r_cost = refresh_price if refresh_price is not None else (4 + refreshes)
            if self.econ.interest_enabled:
                reserve = 3 if self.left == 1 else min(20, 3 + 6 * (self.left - 1))
            else:
                reserve = 3  # Role 4 边沁: no interest, spend down to 1 Lager price
            if type(r_cost) is int and 4 <= r_cost <= 4 + refreshes and self.money - r_cost >= reserve:
                return ShopPlan(kind='reroll', gain=0.0, reason='refresh_reserve_ok')

        return ShopPlan(kind='leave', gain=0.0, reason='no_positive_offer')
