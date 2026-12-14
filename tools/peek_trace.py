"""Print one field per decision from a trace:  python tools/peek_trace.py TRACE.json best [cost_len]"""
import json
import sys

d = json.load(open(sys.argv[1]))["decisions"]
for field in sys.argv[2:]:
    if field == "cost_len":
        print(field, [len(x["cost"]) for x in d if "cost" in x])
    else:
        print(field, [x.get(field) for x in d])
