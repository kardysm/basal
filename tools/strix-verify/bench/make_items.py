"""basal-run cases -> basal-bench simple items, one per question, with the server's own question text and options.

  python make_items.py ~/strix-verify/cases-test.jsonl items-test.jsonl

Each case of LocalLLaMA/typed-decisions has five questions (choice / noul / score). basal.server.to_items turns them
into the text and option list the server renders, so basal-bench reads the same question and options as basal-serve;
gold is the index of the case's gold label among the question's keys."""
import json
import sys

from basal.server import to_items

src, dst = sys.argv[1], sys.argv[2]
n = 0
with open(dst, "w", encoding="utf-8") as out:
    for line in open(src, encoding="utf-8"):
        case = json.loads(line)
        for it in to_items(case["state"], case["questions"]):
            question, options = it["branches"][0]
            gold = case["gold"][it["name"]]
            out.write(json.dumps({"id": f"{case['id']}/{it['name']}", "type": it["type"], "state": it["state"],
                                  "question": question, "options": list(options),
                                  "gold": [str(k) for k in it["keys"]].index(str(gold))}, ensure_ascii=False) + "\n")
            n += 1
print(f"{n} items -> {dst}")
