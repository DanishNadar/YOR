# Scores a finished single-view run with the adversarial critic and writes metrics/critic.json plus a contact sheet
import argparse
import json
from pathlib import Path

import cv2

from yor.evaluation.critic import critique, critiqueSheet, inputsFromRun

parser = argparse.ArgumentParser()
parser.add_argument("run", type=Path)
parser.add_argument("--atlas", type=Path)
parser.add_argument("--groups", type=Path)
parser.add_argument("--threshold", type=float, default=0.75)
parser.add_argument("--sheet", type=Path)
args = parser.parse_args()
report = critique(inputsFromRun(args.run, args.atlas, args.groups), threshold=args.threshold, keepViews=args.sheet is not None)
if args.sheet:
    cv2.imwrite(str(args.sheet), cv2.cvtColor(critiqueSheet(report), cv2.COLOR_RGB2BGR))
report = {k: v for k, v in report.items() if not k.startswith("_")}
print(json.dumps(report, indent=1))
