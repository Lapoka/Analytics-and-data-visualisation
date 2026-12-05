"""Taipy prototype: course model advisor with a live SHAP explanation.

Run:  python -m app.main   (from the archive root, inside the course_ml Poetry env)
"""
from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # allow: python app/main.py

import course_ml  # noqa: E402,F401  # import order: LightGBM must load before pandas/pyarrow
from taipy.gui import Gui, Markdown  # noqa: E402

from app.controller import Advisor  # noqa: E402

LIGHT = os.environ.get("IAVD_THEME", "dark").lower() == "light"
THEME_LIGHT = {"palette": {"background": {"default": "#FFFFFF", "paper": "#F5F7FA"},
                           "text": {"primary": "#1A1C1E", "secondary": "#55606C"},
                           "primary": {"main": "#0973FF"}}}


advisor = Advisor()
SET_KEYS = {label: key for key, (_, label) in Advisor.SETS.items()}
set_labels = [label for _, label in Advisor.SETS.values()]
set_name = Advisor.SETS[advisor.set_name][1]
teams = advisor.teams()
team = teams[0]
card_labels = advisor.options(team)
selected = card_labels[0]
threshold = advisor.threshold

_initial = advisor.explain(advisor.entity_id(selected), threshold)
status_text = (f"Оценка модели: p={_initial['proba']:.4f} → порог {threshold:.4f} → "
               f"решение: {_initial['decision']}")
top = _initial["top"]
top_fig = _initial["top_fig"]
water = _initial["water"]
water_fig = _initial["water_fig"]
fields = _initial["fields"]

PAGE = """
# ИАиВД · модель-советчик — прототип

<style>
.taipy-selector .MuiList-root { max-height: 168px; overflow-y: auto; }

.fields-col {
    display: flex !important;
    flex-direction: column !important;
    height: 100% !important;
}

.fields-col .md-para:last-child,
.fields-col .taipy-table,
.fields-col .MuiPaper-root {
    flex: 1 1 0 !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
}

.fields-col .MuiTableContainer-root {
    flex: 1 1 0 !important;
    overflow-y: auto !important;
}

/* Для растягивания строк */
.fields-col .MuiTable-root {
    height: 100% !important;
}
</style>

<|layout|columns=1 1|
<|part|
Выбор датасета: <|{set_name}|selector|lov={set_labels}|>

Выбор проектной команды: <|{team}|selector|lov={teams}|>

Выбор карточки SOAR: <|{selected}|selector|lov={card_labels}|>

Порог (ручка): <|{threshold}|slider|min=0|max=0.6|step=0.001|>
|>
<|part|class_name=fields-col|
Поля карточки: 

<|{fields}|table|>
|>
|>


<|{status_text}|>

## Вклад полей в решение (SHAP-values)

Полоски вправо — «к инциденту», влево — «к легитимно»; полные названия и знак — в таблице.

Выбрана карточка: <|{selected}|>

<|chart|figure={top_fig}|height=380px|>

<|Следующая карточка|button|on_action=next_card|>

## Водопад решения модели (от базовой линии к оценке)

<|layout|columns=2 1|
<|
<|chart|figure={water_fig}|height=460px|>
|>
<|
<|{top}|table|>
|>
|>
"""


def _refresh(state, entity, limit):
    result = advisor.explain(entity, limit)
    state.status_text = (f"Оценка модели: p={result['proba']:.4f} → порог {limit:.4f} → "
                         f"решение: {result['decision']}")
    state.top = result["top"]
    state.top_fig = result["top_fig"]
    state.water = result["water"]
    state.water_fig = result["water_fig"]
    state.fields = result["fields"]


def next_card(state):
    labels = advisor.options(state.team)
    try:
        index = labels.index(state.selected)
    except ValueError:
        index = -1
    state.selected = labels[(index + 1) % len(labels)]
    _refresh(state, advisor.entity_id(state.selected), float(state.threshold))


def on_change(state, var, value):
    if var == "set_name":
        advisor.load_set(SET_KEYS.get(value, "fresh"))
        state.teams = advisor.teams()
        state.team = state.teams[0]
        state.card_labels = advisor.options(state.team)
        state.selected = state.card_labels[0]
        _refresh(state, advisor.entity_id(state.selected), float(state.threshold))
    elif var == "team":
        state.card_labels = advisor.options(value)
        state.selected = state.card_labels[0]
        _refresh(state, advisor.entity_id(state.selected), float(state.threshold))
    elif var == "selected":
        _refresh(state, advisor.entity_id(value), float(state.threshold))
    elif var == "threshold":
        _refresh(state, advisor.entity_id(state.selected), float(value))


gui = Gui(page=Markdown(PAGE))

UNSAFE_PORTS = {
    1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79, 87, 95,
    101, 102, 103, 104, 109, 110, 111, 113, 115, 117, 119, 123, 135, 137, 139, 143, 161,
    179, 389, 427, 465, 512, 513, 514, 515, 526, 530, 531, 532, 540, 548, 554, 556, 563,
    587, 601, 636, 989, 990, 993, 995, 1719, 1720, 1723, 2049, 3659, 4045, 5060, 5061,
    6000, 6566, 6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080,
}   # ports blocked by browsers (Chromium kRestrictedPorts -> ERR_UNSAFE_PORT)


def _port_is_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


def choose_port() -> int:
    """Return a browser-safe free port: 5057 unless IAVD_APP_PORT says otherwise."""
    requested = int(os.environ.get("IAVD_APP_PORT", "5057"))
    if requested in UNSAFE_PORTS:
        print(f"Порт {requested} заблокирован браузерами (ERR_UNSAFE_PORT); беру 5057")
        requested = 5057
    for candidate in range(requested, requested + 20):
        if candidate in UNSAFE_PORTS:
            continue
        if _port_is_free(candidate):
            if candidate != requested:
                print(f"Порт {requested} занят; использую {candidate}")
            return candidate
    return requested


if __name__ == "__main__":
    port = choose_port()
    print(f"Откройте http://127.0.0.1:{port}")
    print(f"Тема: {'светлая' if LIGHT else 'тёмная'} (IAVD_THEME)")
    gui.run(title="ИАиВД · модель-советчик", host="127.0.0.1", port=port,
            use_reloader=False, dark_mode=not LIGHT,
            theme=None if not LIGHT else THEME_LIGHT)
