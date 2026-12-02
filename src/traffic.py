"""Simule des clients avec vérité terrain. Après SHIFT_AFTER secondes, les données dérivent.

Usage: python -m src.traffic http://api:8000
Variables: SHIFT_AFTER (s, défaut 180), SHIFT (écarts-types, défaut 3)
"""
import json
import os
import random
import sys
import time
import urllib.request

from sklearn.datasets import load_breast_cancer

base = sys.argv[1]
shift_after = float(os.getenv("SHIFT_AFTER", "180"))
shift = float(os.getenv("SHIFT", "3"))

frame = load_breast_cancer(as_frame=True).frame
y = frame["target"]
X = frame.drop(columns="target")
std = X.std()
start = time.time()

while True:
    i = random.randrange(len(X))
    row = X.iloc[i]
    if time.time() - start > shift_after:
        row = row + shift * std * 0.5  # dérive: décalage systématique des mesures
    body = json.dumps({"features": row.to_dict(), "label": int(y.iloc[i])}).encode()
    req = urllib.request.Request(base + "/predict", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except Exception as e:  # noqa: BLE001 - l API peut redémarrer
        print("erreur:", e, flush=True)
    time.sleep(random.uniform(0.05, 0.2))
