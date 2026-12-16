# -*- coding: utf-8 -*-
"""同义改写工具：将规范实体名替换为斯瓦希里语同义表达/英文借词。"""
import re

PARA = {
    "mahindi": ["muhindi", "maize"],
    "mpunga": ["mchele", "rice"],
    "nyanya": ["tomato"],
    "viazi mviringo": ["viazi", "potato"],
    "miwa": ["sugarcane"],
    "maharagwe": ["haragwe", "beans"],
    "karanga": ["njugu", "groundnuts"],
    "kahawa": ["coffee"],
    "ukame": ["ukosefu wa mvua", "kiangazi kikali", "drought"],
    "mafuriko": ["maji mengi shambani", "mafuriko ya ghafla"],
    "wadudu": ["viwavijeshi", "wadudu waharibifu", "pests"],
    "magonjwa": ["maradhi ya mimea", "ugonjwa wa mimea"],
    "upungufu wa virutubisho": ["upungufu wa lishe ya mimea"],
    "mmomonyoko wa udongo": ["udongo kusombwa na maji"],
    "joto kali": ["joto jingi"],
    "umwagiliaji": ["kumwagilia mashamba", "kumwagilia"],
    "matandazo": ["kufunika udongo kwa majani", "kutandika majani"],
    "mbolea ya asili": ["mbolea ya samadi", "mbolea ya mboji"],
    "mbolea ya viwandani": ["mbolea ya kiwandani"],
    "kubadilisha mazao": ["kupokezana mazao"],
    "kupanda miti": ["kuotesha miti"],
    "dawa za wadudu": ["dawa za kuua wadudu"],
    "mbegu bora": ["mbegu za kisasa"],
    "mifereji ya maji": ["mitaro ya maji"],
    "kuhifadhi maji": ["kuvuna maji ya mvua"],
    "usafi wa shamba": ["kusafisha shamba"],
}


def paraphrase(text: str, seed: int = 0) -> str:
    """单遍替换，避免替换结果中的词被二次替换（如 "dawa za kuua wadudu" 中的 wadudu）。"""
    keys = sorted(PARA.keys(), key=lambda x: -len(x))
    pattern = re.compile("|".join(re.escape(k) for k in keys))

    def repl(m: re.Match) -> str:
        canon = m.group(0)
        variants = PARA[canon]
        return variants[(seed + len(canon)) % len(variants)]

    return pattern.sub(repl, text)
