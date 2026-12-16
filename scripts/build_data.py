# -*- coding: utf-8 -*-
"""构建斯瓦希里语农业知识图谱（SwahiliAgri-KG）与评测集。

运行：python scripts/build_data.py
输出：data/kg.json, data/queries.jsonl, data/robustness.jsonl
"""
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

TYPES = {
    "crop": {"zh": "作物", "color": "#2f855a"},
    "soil": {"zh": "土壤", "color": "#8b5e3c"},
    "problem": {"zh": "问题/灾害", "color": "#c53030"},
    "practice": {"zh": "农艺措施", "color": "#2b6cb0"},
    "resource": {"zh": "资源", "color": "#6b46c1"},
    "outcome": {"zh": "效果", "color": "#b7791f"},
}

# (id, type, sw, zh, en, aliases)
ENTITIES = [
    # 作物
    ("mahindi", "crop", "mahindi", "玉米", "maize", ["mahindi", "muhindi", "maize", "corn"]),
    ("mpunga", "crop", "mpunga", "水稻", "rice", ["mpunga", "rice", "mchele"]),
    ("nyanya", "crop", "nyanya", "番茄", "tomato", ["nyanya", "tomato", "tomatoes"]),
    ("viazi_mviringo", "crop", "viazi mviringo", "马铃薯", "potato", ["viazi mviringo", "viazi", "potato", "potatoes"]),
    ("miwa", "crop", "miwa", "甘蔗", "sugarcane", ["miwa", "sugarcane"]),
    ("maharagwe", "crop", "maharagwe", "菜豆", "common bean", ["maharagwe", "haragwe", "beans", "bean"]),
    ("karanga", "crop", "karanga", "花生", "groundnut", ["karanga", "njugu", "groundnut", "peanut", "peanuts"]),
    ("kahawa", "crop", "kahawa", "咖啡", "coffee", ["kahawa", "coffee"]),
    # 土壤
    ("udongo_wa_kichanga", "soil", "udongo wa kichanga", "沙质土", "sandy soil", ["udongo wa kichanga", "kichanga", "sandy soil"]),
    ("udongo_wa_mfinyanzi", "soil", "udongo wa mfinyanzi", "黏土", "clay soil", ["udongo wa mfinyanzi", "mfinyanzi", "clay soil"]),
    ("udongo_wenye_rutuba", "soil", "udongo wenye rutuba", "肥沃壤土", "fertile loam", ["udongo wenye rutuba", "udongo wa rutuba", "fertile loam", "loam"]),
    ("udongo_wa_asidi", "soil", "udongo wa asidi", "酸性土", "acidic soil", ["udongo wa asidi", "acidic soil"]),
    # 问题 / 灾害
    ("ukame", "problem", "ukame", "干旱", "drought", ["ukame", "ukosefu wa mvua", "kiangazi kikali", "drought"]),
    ("mafuriko", "problem", "mafuriko", "洪涝", "floods", ["mafuriko", "maji mengi shambani", "mafuriko ya ghafla", "flood", "floods"]),
    ("wadudu", "problem", "wadudu", "虫害", "insect pests", ["wadudu", "wadudu waharibifu", "viwavijeshi", "pests", "insect pests"]),
    ("magonjwa", "problem", "magonjwa", "植物病害", "plant diseases", ["magonjwa", "magonjwa ya mimea", "maradhi ya mimea", "ugonjwa wa mimea", "diseases", "plant diseases"]),
    ("upungufu_wa_virutubisho", "problem", "upungufu wa virutubisho", "养分缺乏", "nutrient deficiency", ["upungufu wa virutubisho", "upungufu wa lishe ya mimea", "virutubisho", "nutrient deficiency"]),
    ("mmomonyoko_wa_udongo", "problem", "mmomonyoko wa udongo", "水土流失", "soil erosion", ["mmomonyoko wa udongo", "udongo kusombwa na maji", "mmomonyoko", "soil erosion"]),
    ("joto_kali", "problem", "joto kali", "高温热害", "heat stress", ["joto kali", "joto jingi", "heat stress"]),
    # 农艺措施
    ("umwagiliaji", "practice", "umwagiliaji", "灌溉", "irrigation", ["umwagiliaji", "kumwagilia", "kumwagilia mashamba", "irrigation"]),
    ("matandazo", "practice", "matandazo", "覆盖保墒", "mulching", ["matandazo", "kutandaza", "kufunika udongo kwa majani", "kutandika majani", "mulching"]),
    ("mbolea_ya_asili", "practice", "mbolea ya asili", "有机肥", "organic manure", ["mbolea ya asili", "mbolea ya samadi", "mbolea ya mboji", "samadi", "organic manure", "manure"]),
    ("mbolea_ya_viwandani", "practice", "mbolea ya viwandani", "化肥", "chemical fertilizer", ["mbolea ya viwandani", "mbolea ya kiwandani", "mbolea ya kemikali", "chemical fertilizer", "fertilizer"]),
    ("kubadilisha_mazao", "practice", "kubadilisha mazao", "轮作", "crop rotation", ["kubadilisha mazao", "kupokezana mazao", "mzunguko wa mazao", "crop rotation"]),
    ("kupanda_miti", "practice", "kupanda miti", "植树/农林复合", "tree planting", ["kupanda miti", "kuotesha miti", "tree planting", "agroforestry"]),
    ("dawa_za_wadudu", "practice", "dawa za wadudu", "杀虫剂", "pesticides", ["dawa za wadudu", "dawa za kuua wadudu", "dawa za kudhibiti wadudu", "pesticides", "pesticide"]),
    ("mbegu_bora", "practice", "mbegu bora", "良种", "improved seeds", ["mbegu bora", "mbegu za kisasa", "improved seeds", "resistant varieties"]),
    ("mifereji_ya_maji", "practice", "mifereji ya maji", "排水沟", "drainage ditches", ["mifereji ya maji", "mitaro ya maji", "mifereji", "drainage"]),
    ("kuhifadhi_maji", "practice", "kuhifadhi maji", "集水蓄水", "water harvesting", ["kuhifadhi maji", "kuvuna maji ya mvua", "hifadhi ya maji", "water harvesting"]),
    ("usafi_wa_shamba", "practice", "usafi wa shamba", "田园清洁", "field sanitation", ["usafi wa shamba", "kusafisha shamba", "kutakasa shamba", "field sanitation"]),
    # 资源
    ("maji", "resource", "maji", "水", "water", ["maji", "water"]),
    ("mbegu", "resource", "mbegu", "种子", "seeds", ["mbegu", "seeds", "seed"]),
    ("dawa", "resource", "dawa", "农药", "agrochemicals", ["dawa", "agrochemicals"]),
    ("pesa", "resource", "pesa", "资金", "money", ["pesa", "fedha", "money", "capital"]),
    ("kazi", "resource", "kazi", "劳动力", "labour", ["kazi", "labour", "labor"]),
    ("majani", "resource", "majani", "秸秆/覆盖物", "crop residues", ["majani", "mabaki ya mazao", "crop residues"]),
    ("miche", "resource", "miche", "苗木", "seedlings", ["miche", "seedlings"]),
    # 效果
    ("mavuno_mengi", "outcome", "mavuno mengi", "产量提高", "higher yield", ["mavuno mengi", "kuongezeka kwa mavuno", "higher yield", "increased yield"]),
    ("kupungua_kwa_gharama", "outcome", "kupungua kwa gharama", "成本降低", "lower cost", ["kupungua kwa gharama", "gharama ndogo", "lower cost", "reduced costs"]),
    ("rutuba_ya_udongo", "outcome", "rutuba ya udongo", "土壤肥力提升", "improved soil fertility", ["rutuba ya udongo", "rutuba ya ardhi", "soil fertility", "improved soil fertility"]),
    ("upinzani_dhidi_ya_ukame", "outcome", "upinzani dhidi ya ukame", "抗旱能力", "drought resilience", ["upinzani dhidi ya ukame", "kustahimili ukame", "drought resilience"]),
    ("kupungua_kwa_magonjwa", "outcome", "kupungua kwa magonjwa", "病害减少", "reduced disease", ["kupungua kwa magonjwa", "reduced disease"]),
    ("kuhifadhi_unyevu", "outcome", "kuhifadhi unyevu", "保墒", "soil moisture retention", ["kuhifadhi unyevu", "unyevu wa udongo", "soil moisture"]),
    ("kupungua_kwa_wadudu", "outcome", "kupungua kwa wadudu", "虫害减少", "reduced pests", ["kupungua kwa wadudu", "reduced pests"]),
    ("kupungua_kwa_mmonyoko", "outcome", "kupungua kwa mmomonyoko", "水土流失减少", "reduced soil erosion", ["kupungua kwa mmomonyoko", "reduced soil erosion"]),
    ("kupungua_kwa_mafuriko", "outcome", "kupungua kwa mafuriko", "洪涝减少", "reduced flooding", ["kupungua kwa mafuriko", "reduced flooding"]),
]

RELATIONS = {
    "hupendwa_na_udongo": {"sw": "hupendelewa na", "zh": "适宜土壤", "src": "crop", "dst": "soil"},
    "husumbuliwa_na": {"sw": "husumbuliwa na", "zh": "易受……危害", "src": "crop", "dst": "problem"},
    "hutatuliwa_na": {"sw": "hutatuliwa na", "zh": "可通过……解决", "src": "problem", "dst": "practice"},
    "hutumia": {"sw": "hutumia", "zh": "需要利用", "src": "practice", "dst": "resource"},
    "huongeza": {"sw": "huongeza", "zh": "有助于提升", "src": "practice", "dst": "outcome"},
}

T = []  # triples


def add(h, p, tails):
    for t in tails:
        T.append([h, p, t])


add("mahindi", "hupendwa_na_udongo", ["udongo_wenye_rutuba", "udongo_wa_kichanga"])
add("mpunga", "hupendwa_na_udongo", ["udongo_wa_mfinyanzi", "udongo_wenye_rutuba"])
add("nyanya", "hupendwa_na_udongo", ["udongo_wenye_rutuba", "udongo_wa_kichanga"])
add("viazi_mviringo", "hupendwa_na_udongo", ["udongo_wa_kichanga", "udongo_wenye_rutuba"])
add("miwa", "hupendwa_na_udongo", ["udongo_wenye_rutuba", "udongo_wa_mfinyanzi"])
add("maharagwe", "hupendwa_na_udongo", ["udongo_wa_kichanga", "udongo_wenye_rutuba"])
add("karanga", "hupendwa_na_udongo", ["udongo_wa_kichanga", "udongo_wenye_rutuba"])
add("kahawa", "hupendwa_na_udongo", ["udongo_wa_asidi", "udongo_wenye_rutuba"])

add("mahindi", "husumbuliwa_na", ["ukame", "wadudu", "upungufu_wa_virutubisho"])
add("mpunga", "husumbuliwa_na", ["mafuriko", "wadudu", "upungufu_wa_virutubisho"])
add("nyanya", "husumbuliwa_na", ["magonjwa", "wadudu", "ukame"])
add("viazi_mviringo", "husumbuliwa_na", ["magonjwa", "ukame"])
add("miwa", "husumbuliwa_na", ["ukame", "wadudu"])
add("maharagwe", "husumbuliwa_na", ["magonjwa", "ukame"])
add("karanga", "husumbuliwa_na", ["ukame", "magonjwa"])
add("kahawa", "husumbuliwa_na", ["magonjwa", "wadudu", "ukame"])

add("ukame", "hutatuliwa_na", ["umwagiliaji", "matandazo", "kuhifadhi_maji"])
add("mafuriko", "hutatuliwa_na", ["mifereji_ya_maji", "kupanda_miti"])
add("wadudu", "hutatuliwa_na", ["dawa_za_wadudu", "kubadilisha_mazao", "mbegu_bora", "usafi_wa_shamba"])
add("magonjwa", "hutatuliwa_na", ["mbegu_bora", "kubadilisha_mazao", "usafi_wa_shamba"])
add("upungufu_wa_virutubisho", "hutatuliwa_na", ["mbolea_ya_asili", "mbolea_ya_viwandani", "kubadilisha_mazao"])
add("mmomonyoko_wa_udongo", "hutatuliwa_na", ["matandazo", "kupanda_miti", "kubadilisha_mazao"])
add("joto_kali", "hutatuliwa_na", ["matandazo", "umwagiliaji", "kupanda_miti"])

add("umwagiliaji", "hutumia", ["maji", "pesa"])
add("matandazo", "hutumia", ["majani", "kazi"])
add("mbolea_ya_asili", "hutumia", ["majani", "kazi"])
add("mbolea_ya_viwandani", "hutumia", ["pesa", "kazi"])
add("kubadilisha_mazao", "hutumia", ["mbegu", "kazi"])
add("kupanda_miti", "hutumia", ["miche", "kazi"])
add("dawa_za_wadudu", "hutumia", ["dawa", "pesa"])
add("mbegu_bora", "hutumia", ["mbegu", "pesa"])
add("mifereji_ya_maji", "hutumia", ["kazi", "pesa"])
add("kuhifadhi_maji", "hutumia", ["maji", "kazi"])
add("usafi_wa_shamba", "hutumia", ["kazi"])

add("umwagiliaji", "huongeza", ["mavuno_mengi", "upinzani_dhidi_ya_ukame"])
add("matandazo", "huongeza", ["kuhifadhi_unyevu", "mavuno_mengi"])
add("mbolea_ya_asili", "huongeza", ["rutuba_ya_udongo", "mavuno_mengi", "kupungua_kwa_gharama"])
add("mbolea_ya_viwandani", "huongeza", ["mavuno_mengi"])
add("kubadilisha_mazao", "huongeza", ["kupungua_kwa_magonjwa", "rutuba_ya_udongo", "mavuno_mengi"])
add("kupanda_miti", "huongeza", ["kupungua_kwa_mmonyoko", "kuhifadhi_unyevu"])
add("dawa_za_wadudu", "huongeza", ["kupungua_kwa_wadudu", "mavuno_mengi"])
add("mbegu_bora", "huongeza", ["upinzani_dhidi_ya_ukame", "kupungua_kwa_magonjwa", "mavuno_mengi"])
add("mifereji_ya_maji", "huongeza", ["kupungua_kwa_mafuriko", "mavuno_mengi"])
add("kuhifadhi_maji", "huongeza", ["upinzani_dhidi_ya_ukame", "mavuno_mengi"])
add("usafi_wa_shamba", "huongeza", ["kupungua_kwa_wadudu", "kupungua_kwa_magonjwa"])

# 校验
ents = {e[0]: {"id": e[0], "type": e[1], "sw": e[2], "zh": e[3], "en": e[4], "aliases": e[5]} for e in ENTITIES}
seen = set()
for h, p, t in T:
    assert h in ents and t in ents, (h, p, t)
    assert p in RELATIONS, p
    assert ents[h]["type"] == RELATIONS[p]["src"], (h, p)
    assert ents[t]["type"] == RELATIONS[p]["dst"], (t, p)
    assert (h, p, t) not in seen, (h, p, t)
    seen.add((h, p, t))

kg = {
    "name": "SwahiliAgri-KG",
    "description": "斯瓦希里语农业知识图谱：作物—土壤—灾害—农艺措施—资源—效果",
    "types": TYPES,
    "relations": RELATIONS,
    "entities": ents,
    "triples": [{"id": f"t{i+1:03d}", "head": h, "pred": p, "tail": t} for i, (h, p, t) in enumerate(T)],
}
os.makedirs(DATA, exist_ok=True)
with open(os.path.join(DATA, "kg.json"), "w", encoding="utf-8") as f:
    json.dump(kg, f, ensure_ascii=False, indent=2)

# ------------------------- 评测集构建 -------------------------
rng = random.Random(42)


def paths_to_answers(paths):
    ans = []
    for path in paths:
        a = path["nodes"][-1]
        if a not in ans:
            ans.append(a)
    return ans


def out_triples(entity, pred):
    return [t["tail"] for t in kg["triples"] if t["head"] == entity and t["pred"] == pred]


def records():
    recs = []

    def add_rec(cat, query, gloss, seeds, target, expected_rel, paths, split_key):
        nodes = [[p["nodes"], p["preds"]] for p in paths]
        recs.append({
            "category": cat,
            "query": query,
            "gloss_zh": gloss,
            "seeds": seeds,
            "primary_seed": seeds[0],
            "target_type": target,
            "expected_rel": expected_rel,
            "gold_answers": paths_to_answers(paths),
            "gold_paths": [{"nodes": p["nodes"], "preds": p["preds"]} for p in paths],
            "split_key": split_key,
        })

    # A. 土壤（1-hop）
    soil_tpl = [
        ("Udongo upi unafaa kwa kilimo cha {crop}?", "种植{crop}适宜什么土壤？"),
        ("Ni aina gani ya udongo inahitajika kwa ajili ya kilimo cha {crop}?", "种植{crop}需要哪种类型的土壤？"),
        ("Kwa kilimo cha {crop}, udongo gani unapendekezwa?", "对于{crop}种植，推荐什么土壤？"),
        ("{crop} hukua vizuri kwenye udongo gani?", "{crop}在什么土壤中长得好？"),
        ("Ni udongo upi mzuri kwa kilimo cha {crop}?", "哪种土壤适合种植{crop}？"),
    ]
    for i, crop in enumerate([e for e in ENTITIES if e[1] == "crop"]):
        cid, csw, czh = crop[0], crop[2], crop[3]
        tpl, g = soil_tpl[i % len(soil_tpl)]
        paths = [{"nodes": [cid, s], "preds": ["hupendwa_na_udongo"]} for s in out_triples(cid, "hupendwa_na_udongo")]
        add_rec("soil", tpl.format(crop=csw), g.format(crop=czh), [cid], "soil", "hupendwa_na_udongo", paths, f"crop:{cid}")

    # B. 作物+灾害 -> 措施（2-hop）
    solve_tpl = [
        ("Nifanyeje ili kutatua tatizo la {problem} kwenye kilimo cha {crop}?", "如何解决{crop}种植中的{problem}问题？"),
        ("Tatizo la {problem} kwenye {crop} linatatuliwa vipi?", "{crop}的{problem}问题如何解决？"),
        ("Ni mbinu gani inavyoondoa {problem} kwa kilimo cha {crop}?", "什么措施可以消除{crop}的{problem}？"),
        ("Kwa {crop}, ni mbinu gani mwafaka dhidi ya {problem}?", "对于{crop}，应对{problem}的合适措施是什么？"),
        ("Kwa kilimo cha {crop}, tatizo la {problem} linatatuliwa vipi?", "在{crop}种植中，{problem}问题如何解决？"),
    ]
    pairs = [(h, t) for h, p, t in T if p == "husumbuliwa_na"]
    for i, (crop, prob) in enumerate(pairs):
        csw, czh = ents[crop]["sw"], ents[crop]["zh"]
        psw, pzh = ents[prob]["sw"], ents[prob]["zh"]
        tpl, g = solve_tpl[i % len(solve_tpl)]
        paths = []
        for pr in out_triples(prob, "hutatuliwa_na"):
            paths.append({"nodes": [crop, prob, pr], "preds": ["husumbuliwa_na", "hutatuliwa_na"]})
        add_rec("solve", tpl.format(crop=csw, problem=psw), g.format(crop=czh, problem=pzh), [crop, prob], "practice", "hutatuliwa_na", paths, f"pair:{crop}:{prob}")

    # C. 仅灾害 -> 措施
    prob_tpl = [
        ("Tatizo la {problem} linatatuliwa vipi?", "{problem}问题如何解决？"),
        ("Ni mbinu gani mwafaka kwa tatizo la {problem}?", "应对{problem}问题的合适措施是什么？"),
        ("Nifanyeje ili kutatua tatizo la {problem}?", "如何解决{problem}问题？"),
    ]
    probs = [e for e in ENTITIES if e[1] == "problem" and out_triples(e[0], "hutatuliwa_na")]
    for i, prob in enumerate(probs):
        pid, psw, pzh = prob[0], prob[2], prob[3]
        tpl, g = prob_tpl[i % len(prob_tpl)]
        paths = [{"nodes": [pid, pr], "preds": ["hutatuliwa_na"]} for pr in out_triples(pid, "hutatuliwa_na")]
        add_rec("problem_solve", tpl.format(problem=psw), g.format(problem=pzh), [pid], "practice", "hutatuliwa_na", paths, f"problem:{pid}")

    # D. 作物+灾害 -> 资源（3-hop）
    res_tpl = [
        ("Kwa tatizo la {problem} kwenye kilimo cha {crop}, mbinu mwafaka inahitaji rasilimali gani?", "针对{crop}的{problem}问题，合适措施需要什么资源？"),
        ("Ili kutatua {problem} kwa {crop}, ni rasilimali gani inayohitajika?", "为解决{crop}的{problem}，需要什么资源？"),
        ("Tatizo la {problem} kwa {crop} linatatuliwa kwa mbinu inayotumia rasilimali gani?", "{crop}的{problem}问题所用措施消耗什么资源？"),
        ("Ni rasilimali gani muhimu ili kushughulikia {problem} kwenye {crop}?", "处理{crop}的{problem}问题需要什么关键资源？"),
    ]
    for i, (crop, prob) in enumerate(pairs):
        csw, czh = ents[crop]["sw"], ents[crop]["zh"]
        psw, pzh = ents[prob]["sw"], ents[prob]["zh"]
        tpl, g = res_tpl[i % len(res_tpl)]
        paths = []
        for pr in out_triples(prob, "hutatuliwa_na"):
            for rs in out_triples(pr, "hutumia"):
                paths.append({"nodes": [crop, prob, pr, rs], "preds": ["husumbuliwa_na", "hutatuliwa_na", "hutumia"]})
        add_rec("resource", tpl.format(crop=csw, problem=psw), g.format(crop=czh, problem=pzh), [crop, prob], "resource", "hutumia", paths, f"pair:{crop}:{prob}")

    # E. 作物+灾害 -> 效果（3-hop）
    out_tpl = [
        ("Tatizo la {problem} kwa {crop} linaweza kutatuliwa kwa mbinu gani, na mbinu hiyo huongeza nini?", "{crop}的{problem}问题可用什么措施解决，该措施能带来什么提升？"),
        ("Ili kutatua {problem} kwenye {crop}, ni matokeo gani mazuri yanatarajiwa?", "为解决{crop}的{problem}问题，预期会带来哪些良好效果？"),
        ("Kushughulikia {problem} kwa {crop} kunaleta faida gani kwa mavuno?", "处理{crop}的{problem}问题对产量有什么好处？"),
        ("Ni faida gani inayopatikana baada ya kutatua {problem} kwenye kilimo cha {crop}?", "解决{crop}种植中的{problem}问题后可获得什么效益？"),
    ]
    for i, (crop, prob) in enumerate(pairs):
        csw, czh = ents[crop]["sw"], ents[crop]["zh"]
        psw, pzh = ents[prob]["sw"], ents[prob]["zh"]
        tpl, g = out_tpl[i % len(out_tpl)]
        paths = []
        for pr in out_triples(prob, "hutatuliwa_na"):
            for oc in out_triples(pr, "huongeza"):
                paths.append({"nodes": [crop, prob, pr, oc], "preds": ["husumbuliwa_na", "hutatuliwa_na", "huongeza"]})
        add_rec("outcome", tpl.format(crop=csw, problem=psw), g.format(crop=czh, problem=pzh), [crop, prob], "outcome", "huongeza", paths, f"pair:{crop}:{prob}")

    # F. 措施 -> 资源
    pres_tpl = [
        ("Mbinu ya {practice} inahitaji rasilimali gani?", "{practice}措施需要什么资源？"),
        ("Kutumia {practice}, ni rasilimali gani zinazohitajika?", "采用{practice}需要哪些资源？"),
        ("{practice} hutumia rasilimali gani?", "{practice}消耗什么资源？"),
    ]
    practices = [e for e in ENTITIES if e[1] == "practice"]
    for i, pr in enumerate(practices):
        pid, psw, pzh = pr[0], pr[2], pr[3]
        tpl, g = pres_tpl[i % len(pres_tpl)]
        paths = [{"nodes": [pid, rs], "preds": ["hutumia"]} for rs in out_triples(pid, "hutumia")]
        add_rec("practice_resource", tpl.format(practice=psw), g.format(practice=pzh), [pid], "resource", "hutumia", paths, f"practice:{pid}")

    # G. 措施 -> 效果
    pout_tpl = [
        ("Mbinu ya {practice} ina faida gani?", "{practice}措施有什么好处？"),
        ("{practice} huongeza nini?", "{practice}能提升什么？"),
        ("Ni matokeo gani mazuri yanayotokana na {practice}?", "{practice}能带来哪些良好效果？"),
    ]
    for i, pr in enumerate(practices):
        pid, psw, pzh = pr[0], pr[2], pr[3]
        tpl, g = pout_tpl[i % len(pout_tpl)]
        paths = [{"nodes": [pid, oc], "preds": ["huongeza"]} for oc in out_triples(pid, "huongeza")]
        add_rec("practice_outcome", tpl.format(practice=psw), g.format(practice=pzh), [pid], "outcome", "huongeza", paths, f"practice:{pid}")

    return recs


recs = records()
# 分层切分：同一 split_key 的记录进入同一集合，避免三元组级泄漏
groups = {}
for r in recs:
    groups.setdefault(r["split_key"], []).append(r)
keys = list(groups.keys())
rng.shuffle(keys)
dev_keys = set(keys[: max(1, round(len(keys) * 0.30))])
for r in recs:
    r["split"] = "dev" if r["split_key"] in dev_keys else "test"
for i, r in enumerate(recs):
    r["id"] = f"q{i+1:03d}"

with open(os.path.join(DATA, "queries.jsonl"), "w", encoding="utf-8") as f:
    for r in recs:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# 鲁棒性集合：英文借词/代码切换/拼写噪声
rob = []
rob_src = [
    ("soil", "Ni aina gani ya udongo inafaa kwa kilimo cha maize?", "maize 适合什么土壤？", ["mahindi"], "soil"),
    ("soil", "Coffee hukua vizuri kwenye soil gani?", "coffee 在什么土壤中长得好？", ["kahawa"], "soil"),
    ("solve", "How to solve tatizo la ukame kwa maize?", "如何解决 maize 的 ukame 问题？", ["mahindi", "ukame"], "practice"),
    ("solve", "Tomato ina matatizo ya pests; nifanyeje?", "tomato 遇到 pests，怎么办？", ["nyanya", "wadudu"], "practice"),
    ("problem_solve", "Tatizo la flood linatatuliwa vipi?", "flood 问题如何解决？", ["mafuriko"], "practice"),
    ("resource", "Kwa drought ya maize, ni rasilimali gani inayohitajika?", "maize 的 drought 问题需要什么资源？", ["mahindi", "ukame"], "resource"),
    ("resource", "Ili kutatua ukame kwa rice, ni water gani inahitajika?", "解决 rice 的 ukame 需要什么 water？", ["mpunga", "ukame"], "resource"),
    ("outcome", "Pests kwa potato zinatatuliwa vipi, na faida gani?", "potato 的 pests 如何解决，有何好处？", ["viazi_mviringo", "wadudu"], "outcome"),
    ("outcome", "Kushughulikia majonjwa kwa coffee kunaleta faida gani?", "处理 coffee 的 majonjwa 有何好处？", ["kahawa", "magonjwa"], "outcome"),
    ("practice_resource", "Mulching inahitaji rasilimali gani?", "mulching 需要什么资源？", ["matandazo"], "resource"),
    ("practice_resource", "Dawa za wadudu hutumia nini?", "dawa za wadudu 消耗什么？", ["dawa_za_wadudu"], "resource"),
    ("practice_outcome", "MBEGU BORA huongeza nini?", "良种能提升什么？", ["mbegu_bora"], "outcome"),
    ("practice_outcome", "Umwagiliaji ina faida gani?", "灌溉有什么好处？", ["umwagiliaji"], "outcome"),
    ("soil", "Viazi MVIRINGO hukua kwenye udongo gani?", "马铃薯在什么土壤中生长？", ["viazi_mviringo"], "soil"),
    ("solve", "Kahawa inasumbuliwa na wadudu; nifanyeje?", "咖啡受虫害，怎么办？", ["kahawa", "wadudu"], "practice"),
    ("outcome", "Karanga yenye ukame inaweza kutatuliwa vipi, na faida gani?", "受旱的花生如何解决，有何好处？", ["karanga", "ukame"], "outcome"),
]
for i, (cat, q, gzh, seeds, target) in enumerate(rob_src):
    rel = {"soil": "hupendwa_na_udongo", "practice": "hutatuliwa_na", "resource": "hutumia", "outcome": "huongeza"}[target]
    # 计算金标答案（与主评测集同一逻辑）
    by = {r["query"]: r for r in recs}
    # 通过种子与目标类型重算
    paths = []
    if target == "soil":
        for s in out_triples(seeds[0], "hupendwa_na_udongo"):
            paths.append({"nodes": [seeds[0], s], "preds": ["hupendwa_na_udongo"]})
    else:
        if len(seeds) == 2 and ents[seeds[0]]["type"] == "crop":
            crop, prob = seeds
            for pr in out_triples(prob, "hutatuliwa_na"):
                base = {"nodes": [crop, prob, pr], "preds": ["husumbuliwa_na", "hutatuliwa_na"]}
                if target == "practice":
                    paths.append(base)
                else:
                    for x in out_triples(pr, rel):
                        paths.append({"nodes": base["nodes"] + [x], "preds": base["preds"] + [rel]})
        elif len(seeds) == 1 and ents[seeds[0]]["type"] == "problem":
            for pr in out_triples(seeds[0], "hutatuliwa_na"):
                paths.append({"nodes": [seeds[0], pr], "preds": ["hutatuliwa_na"]})
        elif len(seeds) == 1 and ents[seeds[0]]["type"] == "practice":
            for x in out_triples(seeds[0], rel):
                paths.append({"nodes": [seeds[0], x], "preds": [rel]})
    rob.append({
        "id": f"r{i+1:02d}", "category": cat, "query": q, "gloss_zh": gzh, "seeds": seeds,
        "primary_seed": seeds[0], "target_type": target, "expected_rel": rel,
        "gold_answers": paths_to_answers(paths),
        "gold_paths": paths, "split": "robust",
    })
with open(os.path.join(DATA, "robustness.jsonl"), "w", encoding="utf-8") as f:
    for r in rob:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# 统计
from collections import Counter
print("entities:", len(ents), Counter(e["type"] for e in ents.values()))
print("triples:", len(T), Counter(p for _, p, _ in T))
print("queries:", len(recs), Counter(r["category"] for r in recs))
print("split:", Counter(r["split"] for r in recs))
print("robustness:", len(rob), "with gold:", sum(1 for r in rob if r["gold_answers"]))
