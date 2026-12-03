"""A tiny SQuAD-2.0-format fixture used by offline tests and `python -m evals.run --fake`."""

from __future__ import annotations

from typing import Any

# article -> list of paragraphs: (text, [(question, answer)], [impossible questions])
_ARTICLES: dict[str, list[tuple[str, list[tuple[str, str]], list[str]]]] = {
    "Alpine Lakes": [
        (
            "Lake Verrin lies at 1820 metres in the Alpine range and freezes every winter. The lake was "
            "formed by a retreating glacier twelve thousand years ago. Trout and char are the main fish.",
            [("At what altitude does Lake Verrin lie?", "1820 metres"),
             ("What formed Lake Verrin?", "a retreating glacier")],
            ["How deep is Lake Verrin?"],
        ),
        (
            "Lake Corvo is smaller and sits beside a monastery founded in 1402. Pilgrims walk around the "
            "shore each spring.",
            [("When was the monastery beside Lake Corvo founded?", "1402")],
            ["Who founded the monastery beside Lake Corvo?"],
        ),
    ],
    "Harbour Trade": [
        (
            "The port of Dunmarrow exported salted herring and wool for three centuries. Its harbour wall "
            "was completed in 1688 and still shelters the fishing fleet. A customs house on the quay "
            "collected duties in silver.",
            [("What did Dunmarrow export?", "salted herring and wool"),
             ("When was the harbour wall completed?", "1688")],
            ["Who designed the harbour wall of Dunmarrow?"],
        ),
        (
            "In 1790 a canal linked Dunmarrow to the inland market town of Weld. Barges carried coal and "
            "grain along the canal.",
            [("What did barges carry along the canal?", "coal and grain")],
            ["How long is the canal to Weld?"],
        ),
    ],
    "Desert Botany": [
        (
            "The saguaro cactus can live for over a hundred and fifty years. It grows its first arm after "
            "about seventy years. White flowers open at night and are pollinated by bats.",
            [("What pollinates saguaro flowers?", "bats"),
             ("After how many years does a saguaro grow its first arm?", "about seventy years")],
            ["How tall is the tallest saguaro?"],
        ),
        (
            "The creosote bush releases chemicals into the soil that discourage nearby seedlings. Some "
            "creosote rings are estimated to be eleven thousand years old.",
            [("How old are some creosote rings estimated to be?", "eleven thousand years old")],
            ["What colour are creosote flowers?"],
        ),
    ],
    "Printing History": [
        (
            "Movable type was used in Korea to print the Jikji in 1377. Gutenberg later developed a press "
            "in Mainz, Germany around 1450. His workshop produced about 180 copies of a famous Bible.",
            [("Which book was printed in Korea in 1377?", "the Jikji"),
             ("In which city did Gutenberg develop a press?", "Mainz")],
            ["Who financed the printing of the Jikji?"],
        ),
        (
            "Lithography was invented in 1796 by Alois Senefelder. It relies on the repulsion of oil and "
            "water.",
            [("Who invented lithography?", "Alois Senefelder")],
            ["Where did Senefelder die?"],
        ),
    ],
}


def tiny_squad() -> dict[str, Any]:
    data = []
    for a, (title, paragraphs) in enumerate(_ARTICLES.items()):
        paras = []
        for p, (text, answerable, impossible) in enumerate(paragraphs):
            qas = []
            for q, (question, answer) in enumerate(answerable):
                qas.append({
                    "id": f"tiny-{a}-{p}-a{q}", "question": question, "is_impossible": False,
                    "answers": [{"text": answer, "answer_start": text.index(answer)}],
                })
            for q, question in enumerate(impossible):
                qas.append({
                    "id": f"tiny-{a}-{p}-u{q}", "question": question, "is_impossible": True,
                    "answers": [], "plausible_answers": [{"text": text.split()[0], "answer_start": 0}],
                })
            paras.append({"context": text, "qas": qas})
        data.append({"title": title, "paragraphs": paras})
    return {"version": "v2.0", "data": data}
