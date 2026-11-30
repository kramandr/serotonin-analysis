"""Verify frozen source/evidence and manuscript numbers; never train models."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_manuscript import manuscript_tables


def verify():
    release = json.loads((ROOT / 'provenance/release.json').read_text(encoding='utf-8'))
    checked = 0
    for name, record in release['files'].items():
        digest = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if digest != record['sha256']:
            raise ValueError(f'Release checksum mismatch: {name}')
        if record.get('frozen_sha256') and digest != record['frozen_sha256']:
            raise ValueError(f'Frozen analysis source changed: {name}')
        checked += 1
    # Independently check each historical manifest's source references, not just
    # the release inventory. Dataset and cache entries remain external inputs.
    source_checks = 0
    for path in sorted((ROOT / 'provenance/frozen').glob('*/manifest.json')):
        manifest = json.loads(path.read_text(encoding='utf-8'))
        sources = manifest.get('source_sha256', manifest.get('sha256', {}))
        for name, expected in sources.items():
            if name.endswith('.py'):
                actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f'{path.parent.name}: original hash differs for {name}')
                source_checks += 1

    expected = json.loads((ROOT / 'provenance/manuscript_values.json').read_text())
    tables = manuscript_tables()
    for name, record in expected.items():
        table = tables[name][record['columns']]
        labels = [list(v) if isinstance(v, tuple) else v for v in table.index]
        if labels != record['rows'] or table.columns.tolist() != record['columns']:
            raise ValueError(f'Manuscript table layout mismatch: {name}')
        np.testing.assert_allclose(np.round(table.to_numpy(), 3), record['values'],
                                   rtol=0, atol=1e-12, err_msg=name)
    print(f'Passed: {checked} release checksums, {source_checks} frozen source references, '
          f'{len(expected)} manuscript numerical comparisons.')


if __name__ == '__main__':
    verify()
