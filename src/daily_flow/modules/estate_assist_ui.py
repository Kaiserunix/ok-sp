"""地产协助要读的画面：地产页右上角的协助图标、协助报告、协助总览和选人页。只读画面，不发输入。

坐标为 1920×1080，取自 4K 实录（未入库）。"""
from dataclasses import dataclass, field
import re
from typing import Any
from unicodedata import normalize

from src.daily_flow.modules.gift_ui import read

CLAIMABLE, FREE, RUNNING, FULL, UNKNOWN = '可领', '空闲', '进行中', '已满', '未知'
OVERVIEW, PICK = '协助总览', '角色列表'      # 左上角的页名
REPORT = '协助报告'                         # 领取后弹出的报告，标题在上方中间

# 点击位置
ICON, TAB, START = (1838, 160), (164, 151), (1624, 989)  # 地产页的协助图标；总览的「协助」页签；「开始协助」
AGAIN, CLOSE = (1214, 989), (706, 988)      # 协助报告的「一键协助」和「关闭」
# 文字区域
TITLE_AREA, REPORT_AREA = (60, 38, 260, 94), (780, 200, 1130, 275)
BADGE_AREA, HINT_AREA = (1790, 190, 1885, 222), (1480, 130, 1795, 205)  # 协助图标的下面和左边
LIMIT_AREA, NAMES_AREA, BUTTONS_AREA = (1570, 128, 1850, 172), (335, 190, 800, 1000), (1570, 190, 1825, 1000)
START_AREA, PRICE_AREA = (1410, 961, 1838, 1017), (1400, 560, 1880, 961)    # 选人页的按钮；按钮和奖励之间，平时没有字
DONE_AREA, AGAIN_AREA = (553, 285, 900, 850), (1060, 961, 1368, 1017)   # 协助报告里的地产名，下面到完整的最后一行；「一键协助」
DONE_REWARD, DONE_FACES = (556, 69), ((1089, 44), (1209, 44))   # 协助报告一行里第一件奖励和两个头像：横坐标，比地产名低多少
DONE_STEP = 165                             # 协助报告相邻两行的纵向间距（像素）
BUTTON_X, NAME_Y, TIME_Y, BUTTON_Y = 1697, 232, 256, 320    # 总览第一行
ROWS, ROW_STEP = 4, 197.5                   # 按行距一屏放得下四行，实录里只有两行
ROW_REWARD, ROW_FACES = (344, 318), ((1245, 290), (1365, 290))  # 第一行的第一件奖励和两个头像
REWARD, SLOTS = (1751, 487), ((1570, 324), (1690, 324))     # 选人页的第一件奖励和协助小队的两个位置
CARD_X, CARD_Y, CARD_DX, CARD_DY = 380, 230, 424, 255   # 第一张角色卡的中间，和到右边、下边一张的距离
NOTE_Y = 44                                 # 卡上那句收益说明比中间低多少
CARD_ROWS = 3                               # 第四行只露出一半，读不到说明


@dataclass(frozen=True)
class Count:
    busy: int                   # 派出去几组
    total: int                  # 最多几组

    def __str__(self):
        return f'{self.busy}/{self.total}'


@dataclass(frozen=True)
class Row:
    name: str                   # 哪处地产
    button: str                 # 按钮上的字，读不到时为空
    timed: bool                 # 有没有剩余时间
    point: tuple[int, int]
    reward: Any = field(default=None, compare=False, repr=False)    # 第一件奖励的小图，每处地产不一样
    faces: tuple = field(default=(), compare=False, repr=False)     # 两个头像的小图

    @property
    def state(self):
        return {('召回', True): RUNNING, ('协助', False): FREE}.get((self.button, self.timed), UNKNOWN)


@dataclass(frozen=True)
class Done:
    """协助报告里的一行。"""
    name: str                   # 哪处地产完成了
    reward: Any = field(default=None, compare=False, repr=False)
    faces: tuple = field(default=(), compare=False, repr=False)
    exact_name: bool = True
    has_unread_row: bool = False  # 报告中另存在缺头像地产行或漏读地名的头像行
    other_report_names: tuple[str, ...] = ()  # 报告中未完整识别行的地名，纳入连续帧稳定性判断
    conflict_rewards: tuple = field(default=(), compare=False, repr=False)  # 仅用于排除跨地产冲突，不用于正向确认
    other_report_rewards: tuple = field(default=(), compare=False, repr=False)  # 报告中未完整识别行的奖励图，仅用于排除占用冲突
    other_report_faces: tuple = field(default=(), compare=False, repr=False)  # 报告中暗色行位的头像图，仅用于防止部分核验误销账


@dataclass(frozen=True)
class Overview:
    count: Count
    rows: tuple[Row, ...]
    timed_rows: int | None = None   # 总览画面上所有读到倒计时的行数（含地名漏读的行）
    unnamed_rewards: tuple = field(default=(), compare=False, repr=False)  # 地名漏读行上可读到的奖励图，仅用于排除冲突


@dataclass(frozen=True)
class Team:
    filled: int                 # 协助小队站了几个人
    ready: bool                 # 「开始协助」亮没亮
    reward: Any = field(default=None, compare=False, repr=False)
    faces: tuple = field(default=(), compare=False, repr=False)


_TITLE_EDGE_RE = re.compile(r'^[^0-9A-Za-z\u4e00-\u4e27\u4e29-\u9fff]+|[^0-9A-Za-z\u4e00-\u4e27\u4e29-\u9fff]+$')
_NAME_CHAR_RE = re.compile(r'[0-9A-Za-z\u4e00-\u4e27\u4e29-\u9fff]')
_NAME_LETTER_RE = re.compile(r'[A-Za-z\u4e00-\u4e27\u4e29-\u9fff]')
_BUTTON_BARS = '|丨｜'
_COUNT_RE = re.compile(r'[xX×+]?\d[\d,.]*', re.ASCII)
_COUNT_PREFIX_RE = re.compile(r'[xX×+]+', re.ASCII)
_ROW_TIME_RE = re.compile(r'(?<![0-9:])[0-9]{1,2}:[0-5][0-9]:[0-5][0-9](?![0-9:])', re.ASCII)


def _norm(text):
    return ''.join(normalize('NFKC', text).split())


def _read(frame, task, area):
    return [(norm, point) for text, point in read(frame, task, area) if (norm := _norm(text))]


def _join_x(items):
    return ''.join(text for text, _ in sorted(items, key=lambda item: item[1][0]))


def _lines(items, gap=14):
    lines = []
    for text, (x, y) in sorted(items, key=lambda item: (item[1][1], item[1][0])):
        if lines and abs(y - lines[-1][0]) <= gap:
            lines[-1][1].append((x, text))
        else:
            lines.append([y, [(x, text)]])
    return [''.join(text for _, text in sorted(words)) for _, words in lines]


def _cut(frame, x, y):
    """头像或奖励正中的一小块。派出后「协助开始」的动画会盖到头像边上，取大了就对不准。"""
    return frame[y-18:y+18, x-18:x+18, :3].copy()


def _has_2d_texture(patch, min_std: float = 6) -> bool:
    """区分真实二维图标与单向装饰横线/竖线：横纵两维均须有足够行/列存在明显纹理。"""
    return (patch.ndim == 3 and patch.shape == (36, 36, 3)
            and int((patch.std(axis=1).max(axis=1) > min_std).sum()) >= 4
            and int((patch.std(axis=0).max(axis=1) > min_std).sum()) >= 4)


def _textured(patch):
    return patch.std(axis=(0, 1)).max() > 10 and _has_2d_texture(patch)


def _has_lit_2d_texture(patch) -> bool:
    """亮色前景自身须在横纵两维均有多行/列纹理，排除暗色纹理背景上的亮色细分隔线。"""
    if patch.ndim != 3 or patch.shape != (36, 36, 3):
        return False
    lit = patch.max(axis=2) > 170
    lit_rows, lit_cols = lit.any(axis=1), lit.any(axis=0)
    return (int((patch.std(axis=1).max(axis=1)[lit_rows] > 6).sum()) >= 4
            and int((patch.std(axis=0).max(axis=1)[lit_cols] > 6).sum()) >= 4)


def _portrait(frame, x, y):
    patch = _cut(frame, x, y)
    return patch if patch.max() > 170 and _textured(patch) and _has_lit_2d_texture(patch) else None


def _match_patch(one, other, min_std: float) -> bool:
    import cv2
    import numpy as np

    # 只比较 _cut 取到的完整小图。截断、通道或类型不符时不能交给 matchTemplate。
    for patch in (one, other):
        if not isinstance(patch, np.ndarray) or patch.shape != (36, 36, 3) or patch.dtype not in (np.uint8, np.float32):
            return False
        if patch.dtype == np.float32 and not np.isfinite(patch).all():
            return False
    template = other[4:-4, 4:-4]
    # 边框有纹理或通道间有色差时，整图标准差可能很大，但纯色模板的归一化相关系数没有意义。
    if one.dtype != other.dtype or other.std() <= min_std or (template == template[0, 0]).all():
        return False
    return bool(cv2.matchTemplate(one, template, cv2.TM_CCOEFF_NORMED).max() > .9)


def alike(one, other):
    """两张小图是不是同一张，允许错开 4 像素。一片纯色和什么都对得上，不算。"""
    return _match_patch(one, other, 10)


def same_team(one, other):
    return bool(one) and bool(other) and len(one) == len(other) and all(map(alike, one, other))


def same_name(one: str | None, other: str | None) -> bool:
    """两处读到的地产名是不是同一处。去空白和全半角差异后完全一致，且含有效名称文字才算。"""
    first = _norm(one) if one else ''
    if not first or first != (_norm(other) if other else ''):
        return False
    return bool(_NAME_LETTER_RE.search(first)) and len(_NAME_CHAR_RE.findall(first)) >= 2


def same_reward(row: Row | Done, done: Done) -> bool:
    """总览的一行和协助报告的一行是不是同一种第一件奖励。"""
    return alike(row.reward, done.reward)


def _place_evidence(row: Row | Done, done: Done) -> str:
    if same_reward(row, done):
        return '奖励'
    return '地名' if done.exact_name and same_name(row.name, done.name) else ''


def same_place(row: Row | Done, done: Done) -> bool:
    """复读报告或核对总览时，第一件奖励吻合或地名完全一致才算同一处地产。"""
    return bool(_place_evidence(row, done))


def page(frame, task):
    """协助总览、选人页或协助报告，其他画面为 None。协助总览的页名上方还有一行「城市地产」。"""
    for area, names in ((TITLE_AREA, (OVERVIEW, PICK)), (REPORT_AREA, (REPORT,))):
        texts = {_TITLE_EDGE_RE.sub('', line) for line in _lines(_read(frame, task, area))}
        if name := next((name for name in names if name in texts), None):
            return name
    return None


def _count(frame, task, area, label):
    m = re.search(label + r'([0-9]{1,2})/([0-9]{1,2})$', _join_x(_read(frame, task, area)))
    return Count(int(m[1]), int(m[2])) if m else None


def badge(frame, task):
    """地产页协助图标下面的次数。有完成的等着领时，那里只有一个数字，读不出次数。"""
    return _count(frame, task, BADGE_AREA, '^')


def finished(frame, task):
    """协助图标左边有没有写「协助完成，可领取奖励」。平时那里只有地图。"""
    return any('协助完成' in line for line in _lines(_read(frame, task, HINT_AREA)))


def entrance(frame, task):
    """地产页上协助这一块的状态。只看协助图标周围，和左上角的普通收益无关。"""
    if finished(frame, task):
        return CLAIMABLE
    count = badge(frame, task)
    if count is None or count.total <= 0 or count.busy > count.total:
        return UNKNOWN
    return FREE if count.busy < count.total else FULL


def overview(frame, task):
    """协助总览的次数和每一行。停在别的页签时没有次数，和没读全一样为 None。"""
    count = _count(frame, task, LIMIT_AREA, '协助上限[：:]?') if page(frame, task) == OVERVIEW else None
    if count is None or count.total <= 0 or count.busy > count.total:
        return None
    names, buttons, rows = _read(frame, task, NAMES_AREA), _read(frame, task, BUTTONS_AREA), []
    timed_rows, unnamed_rewards = 0, []
    for i in range(ROWS):
        down = round(ROW_STEP*i)
        at = lambda texts, y: _join_x(item for item in texts if abs(item[1][1] - y - down) < 20)
        timed = bool(_ROW_TIME_RE.search(at(buttons, TIME_Y)))
        timed_rows += timed
        reward = _cut(frame, ROW_REWARD[0], ROW_REWARD[1] + down)
        if name := at(names, NAME_Y):
            faces = tuple(patch for x, y in ROW_FACES if _textured(patch := _cut(frame, x, y + down)))
            rows.append(Row(name, at(buttons, BUTTON_Y).strip(_BUTTON_BARS),
                            timed, (BUTTON_X, BUTTON_Y + down), reward, faces))
        else:
            unnamed_rewards.append(reward)
    return Overview(count, tuple(rows), timed_rows, tuple(unnamed_rewards)) if rows else None


def unique_name(name: str | None, items) -> bool:
    """给定列表里只有一个条目的地产名与 name 完全一致。"""
    return sum(same_name(other.name, name) for other in items) == 1


def _conflict_rewards(item: Done) -> tuple:
    return tuple(patch for patch in (item.reward, *item.conflict_rewards) if patch is not None)


def _alike_either(one, other) -> bool:
    """仅用于排除跨地产冲突：双向且兼容双侧低对比度有效纹理图，避免暗图绕过冲突检查。"""
    return _match_patch(one, other, 1) or _match_patch(other, one, 1)


def matches_any_reward(reward, item: Done) -> bool:
    return any(_alike_either(reward, patch) for patch in _conflict_rewards(item))


def has_reward_conflict(view: Overview, item: Done) -> bool:
    """报告行的奖励（含提交前复读图）是否已匹配总览中其他地产行或无名行。"""
    rewards = _conflict_rewards(item)
    if not rewards:
        return False
    exclude_same_name = item.exact_name and unique_name(item.name, view.rows)
    other_rewards = [
        row.reward for row in view.rows
        if row.reward is not None and not (exclude_same_name and same_name(row.name, item.name))
    ]
    other_rewards.extend(view.unnamed_rewards)
    return any(_alike_either(row_reward, patch) for row_reward in other_rewards for patch in rewards)


def can_match_by_name(view: Overview, item: Done, all_done: tuple[Done, ...] | None = None) -> bool:
    """该报告行是否允许按精确地名兜底：地名未受同行数字框干扰、两侧唯一，且其奖励未在总览中指向任何行。"""
    if not item.exact_name or not unique_name(item.name, view.rows):
        return False
    if all_done is not None and not unique_name(item.name, all_done):
        return False
    return not has_reward_conflict(view, item)


def reward_claimed_by_other(row: Row, item: Done, all_done: tuple[Done, ...] | None = None,
                            index: int | None = None) -> bool:
    """总览行的奖励是否已被报告中的其他行（含头像漏读的亮色报告行）占用。"""
    if any(_alike_either(row.reward, patch) for patch in item.other_report_rewards):
        return True
    if all_done is None:
        return False
    return any(k != index and matches_any_reward(row.reward, other) for k, other in enumerate(all_done))


def has_unverified_report_row(view: Overview, done: tuple[Done, ...]) -> bool:
    """报告中存在未完整识别的地产行，或漏读行命中了总览里的任意地产。"""
    if any(item.has_unread_row for item in done):
        return True
    unfaced_rewards = tuple(patch for item in done for patch in item.other_report_rewards)
    unfaced_names = tuple(name for item in done for name in item.other_report_names)
    unfaced_faces = tuple(patch for item in done for patch in item.other_report_faces)
    if not unfaced_rewards and not unfaced_names and not unfaced_faces:
        return False
    if any(same_name(row.name, name) for row in view.rows for name in unfaced_names):
        return True
    all_rewards = [row.reward for row in view.rows if row.reward is not None] + list(view.unnamed_rewards)
    if any(_alike_either(row_reward, patch) for row_reward in all_rewards for patch in unfaced_rewards):
        return True
    all_faces = [face for row in view.rows for face in row.faces]
    return any(_alike_either(row_face, patch) for row_face in all_faces for patch in unfaced_faces)


def running_evidence(row: Row, done: Done, *, allow_name: bool = True, reward_claimed: bool = False) -> str:
    if row.state != RUNNING or not same_team(row.faces, done.faces):
        return ''
    if same_reward(row, done):
        return '奖励'
    return '地名' if allow_name and not reward_claimed and done.exact_name and same_name(row.name, done.name) else ''


def running(view: Overview, done: Done) -> bool:
    """协助报告里的这些人是不是又在同一处地产计时。"""
    allow_name = can_match_by_name(view, done)
    return any(running_evidence(row, done, allow_name=allow_name,
                                reward_claimed=reward_claimed_by_other(row, done))
               for row in view.rows)


def match_running(view: Overview, done: tuple[Done, ...]) -> tuple[dict[int, tuple[int, str]], bool]:
    """返回 (报告行号到总览行号和地点依据的映射, 最优配对是否唯一)。优先匹配最多行，同数时优先奖励吻合。"""
    def score(plan):
        return len(plan), sum(source == '奖励' for _, source in plan.values())

    # 总览最多四行。每组已用行保留最优方案与同分方案数，避免抢行或隐蔽的等价配对歧义。
    plans: dict[frozenset[int], tuple[dict[int, tuple[int, str]], int]] = {frozenset(): ({}, 1)}
    for i, item in enumerate(done):
        allow_name = can_match_by_name(view, item, done)
        choices = [
            (j, source) for j, row in enumerate(view.rows)
            if (source := running_evidence(
                row, item, allow_name=allow_name,
                reward_claimed=reward_claimed_by_other(row, item, done, i),
            ))
        ]
        next_plans = dict(plans)
        for used, (plan, ways) in plans.items():
            for j, source in choices:
                if j in used:
                    continue
                taken = used | {j}
                candidate = plan | {i: (j, source)}
                candidate_score = score(candidate)
                if taken not in next_plans or candidate_score > score(next_plans[taken][0]):
                    next_plans[taken] = (candidate, ways)
                elif candidate_score == score(next_plans[taken][0]):
                    next_plans[taken] = (next_plans[taken][0], next_plans[taken][1] + ways)
        plans = next_plans
    best_plan, _ = max(plans.values(), key=lambda entry: score(entry[0]))
    best_score = score(best_plan)
    total_ways = sum(ways for plan, ways in plans.values() if score(plan) == best_score)
    return best_plan, total_ways == 1


def report(frame, task):
    """协助报告的每一行。后面地图上的地名会暗暗地透出来，奖励的数量也在这一列，所以只认亮着的、旁边至少有一个头像的名字。"""
    if page(frame, task) != REPORT:
        return ()
    words, skipped, dark_words = [], [], []
    for name, (x, y) in sorted(_read(frame, task, DONE_AREA), key=lambda item: (item[1][1], item[1][0])):
        is_count = bool(_COUNT_RE.fullmatch(name) or _COUNT_PREFIX_RE.fullmatch(name))
        if is_count or _cut(frame, x, y).max() <= 170:
            skipped.append(y)
            if not is_count:
                dark_words.append((x, y, name))
            continue
        words.append((x, y, name))
    grouped = []
    for x, y, name in words:
        if grouped and abs(y - grouped[-1][0]) <= 8:
            grouped[-1][1].append((x, y, name))
        else:
            grouped.append([y, [(x, y, name)]])
    lines = []
    for _, parts in grouped:
        parts.sort(key=lambda item: item[0])
        lines.append((parts, ''.join(text for _, _, text in parts)))
    parsed = []
    for parts, name in lines:
        y = round(sum(py for _, py, _ in parts) / len(parts))
        faces = tuple(patch for left, down in DONE_FACES if (patch := _portrait(frame, left, y + down)) is not None)
        parsed.append((y, parts, name, _cut(frame, DONE_REWARD[0], y + DONE_REWARD[1]), faces))
    faced_ys = sorted(y for y, _, _, _, faces in parsed if faces)
    has_overlapping_rows = any(b - a < 120 for a, b in zip(faced_ys, faced_ys[1:]))
    # 报告行距约 165 像素：只把与已识别行间距 >= 120 像素的独立无头像行视为漏读地产候选，避免行内附注或数量噪声误判。
    independent_unfaced = [
        (name, reward) for y, _, name, reward, faces in parsed
        if not faces and all(abs(y - fy) >= 120 for fy in faced_ys)
    ]
    unfaced_rewards = tuple(reward for _, reward in independent_unfaced)
    unfaced_names = tuple(name for name, _ in independent_unfaced if same_name(name, name))
    has_unfaced = any(_NAME_LETTER_RE.search(_norm(name)) for name, _ in independent_unfaced)
    # 按已知报告行距在 DONE_AREA 纵向范围内双向检查相邻行位是否存在清晰二维头像或奖励图标，防止整行地名漏读被跳过，同时排除装饰横线/竖线误报。
    has_unnamed_row = False
    extra_unfaced_names, extra_unfaced_rewards, extra_unfaced_faces = [], [], []
    if faced_ys and frame.ndim >= 3:
        height, width = frame.shape[:2]
        anchor = min(faced_ys)
        min_step = -(max(0, anchor - DONE_AREA[1]) // DONE_STEP)
        max_step = max(0, DONE_AREA[3] - anchor) // DONE_STEP
        for step in range(min_step, max_step + 1):
            if step == 0:
                continue
            row_y = anchor + DONE_STEP * step
            if any(abs(row_y - fy) < 120 for fy in faced_ys):
                continue
            has_face = any(
                18 <= left <= width - 18 and 18 <= row_y + down <= height - 18
                and _portrait(frame, left, row_y + down) is not None
                for left, down in DONE_FACES
            )
            reward_x, reward_y = DONE_REWARD[0], row_y + DONE_REWARD[1]
            in_reward_bounds = 18 <= reward_x <= width - 18 and 18 <= reward_y <= height - 18
            has_reward = in_reward_bounds and _portrait(frame, reward_x, reward_y) is not None
            if has_face or has_reward:
                has_unnamed_row = True
                break
            # 报告弹窗半透明叠加在暗色地图上，仅亮色图标（max > 170）可直接判定为漏读行；
            # 暗色行位保留对齐的暗色地名、头像与奖励弱证据供总览核对拦截淡入未亮行，避免把底层暗色地图误判为额外地产行。
            dim_faces = [
                patch for left, down in DONE_FACES
                if 18 <= left <= width - 18 and 18 <= row_y + down <= height - 18
                and _has_2d_texture(patch := _cut(frame, left, row_y + down), min_std=1)
            ]
            dim_reward = None
            if in_reward_bounds:
                reward_patch = _cut(frame, reward_x, reward_y)
                if _has_2d_texture(reward_patch, min_std=1):
                    dim_reward = reward_patch
            slot_dark_name = ''.join(
                text for _, _, text in sorted(
                    (item for item in dark_words if abs(item[1] - row_y) <= 12),
                    key=lambda item: item[0],
                )
            )
            if dim_faces and dim_reward is not None and _NAME_LETTER_RE.search(_norm(slot_dark_name)):
                has_unnamed_row = True
                break
            if dim_faces or dim_reward is not None:
                extra_unfaced_faces.extend(dim_faces)
                if dim_reward is not None:
                    extra_unfaced_rewards.append(dim_reward)
                if same_name(slot_dark_name, slot_dark_name):
                    extra_unfaced_names.append(slot_dark_name)
    unfaced_names += tuple(extra_unfaced_names)
    unfaced_rewards += tuple(extra_unfaced_rewards)
    unfaced_faces = tuple(extra_unfaced_faces)
    has_unread = has_unfaced or has_unnamed_row or has_overlapping_rows
    rows = []
    for _, parts, name, reward, faces in parsed:
        if faces:
            # 组内任一文字框上下 8 像素内跳过过数字/暗色框，或报告中存在另一条同名亮色行时，不作为精确地名兜底依据。
            exact = (not any(abs(cy - py) <= 8 for cy in skipped for _, py, _ in parts)
                     and sum(same_name(other_name, name) for _, other_name in lines) == 1)
            rows.append(Done(name, reward, faces, exact_name=exact, has_unread_row=has_unread,
                             other_report_names=unfaced_names, other_report_rewards=unfaced_rewards,
                             other_report_faces=unfaced_faces))
    return tuple(rows)


def again(frame, task):
    """「一键协助」按钮上只有这四个字。多出来的字可能是价格，不点。"""
    return _join_x(_read(frame, task, AGAIN_AREA)) == '一键协助'


def cards(frame, task):
    """看得全的角色卡，照游戏的顺序，有额外收益的提到前面。说明看不懂的不算。"""
    bonus, plain = [], []
    for y in range(CARD_Y, CARD_Y + CARD_DY*CARD_ROWS, CARD_DY):
        for text, point in sorted(_read(frame, task, (235, y+NOTE_Y-25, 1310, y+NOTE_Y+25)), key=lambda item: item[1]):
            if '收益' in text:
                (plain if '没有' in text else bonus).append((CARD_X + CARD_DX*round((point[0]-CARD_X)/CARD_DX), y))
    return tuple(bonus + plain)


def _taken(frame, x, y):
    """协助小队的这个位置有没有人。空位是一块纯色加中间的「＋」，避开它看四角。"""
    return max(frame[y+dy:y+dy+22, x+dx:x+dx+22, :3].std() for dx in (-30, 8) for dy in (-30, 8)) > 10


def team(frame, task):
    """选人页右边的协助小队。不在选人页时为 None。"""
    if page(frame, task) != PICK:
        return None
    buttons = _read(frame, task, START_AREA)
    if (_join_x(buttons).strip(_BUTTON_BARS) != '开始协助'
            and sum(text.strip(_BUTTON_BARS) == '开始协助' for text, _ in buttons) != 1):
        return None
    return Team(sum(_taken(frame, *slot) for slot in SLOTS), bool(frame[966:1012, 1440:1520, 2].mean() > 150),
                _cut(frame, *REWARD), tuple(_cut(frame, *slot) for slot in SLOTS))


def free_of_charge(frame, task):
    """按钮上只有「开始协助」，它和奖励之间也没有别的字。多出来的字可能是价格，不点。"""
    return _join_x(_read(frame, task, START_AREA)) == '开始协助' and not _read(frame, task, PRICE_AREA)
