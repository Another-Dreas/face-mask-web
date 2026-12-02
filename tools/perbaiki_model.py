import json
import shutil
import sys


def perbaiki(node, hitung):
    if isinstance(node, dict):
        if node.get("class_name") == "InputLayer":
            cfg = node.get("config", {})
            if "batch_shape" in cfg:
                cfg["batch_input_shape"] = cfg.pop("batch_shape")
                hitung[0] += 1
        for nilai in node.values():
            perbaiki(nilai, hitung)
    elif isinstance(node, list):
        for nilai in node:
            perbaiki(nilai, hitung)


path = sys.argv[1]
shutil.copy(path, path + ".bak")

with open(path) as f:
    data = json.load(f)

hitung = [0]
perbaiki(data, hitung)

with open(path, "w") as f:
    json.dump(data, f)

print("InputLayer diperbaiki:", hitung[0])