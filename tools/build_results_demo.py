#!/usr/bin/env python3
"""Build a self-contained offline view of audited historical results, no model run."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    data = json.loads((ROOT/'docs/generated/metrics.json').read_text())
    template = (ROOT/'tools/results_demo_template.html').read_text()
    encoded = json.dumps(data).replace('<', '\\u003c')
    (ROOT/'docs/results_demo.html').write_text(template.replace('__METRICS__', encoded))
    print('Wrote docs/results_demo.html (embedded saved data; no network calls)')

if __name__ == '__main__':
    main()
