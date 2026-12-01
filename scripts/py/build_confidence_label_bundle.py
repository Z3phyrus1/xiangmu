"""Build the active confidence-label source bundle without research data."""
import hashlib
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[2]
    files = set()
    for name in ('3.decoding', '3.decoding(remote)', '3.decoding_discrete', '3.decoding_nondiscrete', 'shared'):
        folder = root/'scripts/py'/name
        files.update(p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.py', '.md', '.sh')
                     and '__pycache__' not in p.parts and '淘汰' not in p.parts)
    for name in ('scripts/utils.py', 'scripts/py/utils.py', 'scripts/py/common_settings.py',
                 'scripts/py/sync_common_modules.py',
                 'scripts/py/1.preprocessing/utils.py', 'scripts/py/1.preprocessing/common_settings.py',
                 'scripts/py/eeg_common_baseline_v2/utils.py', 'scripts/py/eeg_common_baseline_v2/common_settings.py',
                 'scripts/py/audit_confidence_label_results.py', 'scripts/py/build_confidence_label_bundle.py',
                 'scripts/py/confidence_correction_slurm.py', 'scripts/py/tests/test_confidence_correction_slurm.py',
                 'scripts/py/tests/test_erp_confidence_polarity.py', 'scripts/py/tests/test_confidence_result_audit.py',
                 'scripts/py/tests/test_remote_confidence_auc.py',
                 'README.md', 'docs/README.md',
                 'docs/superpowers/plans/2026-11-15-confidence-correction-slurm.md',
                 'docs/superpowers/plans/2026-11-15-confidence-high-ge-w1.md', 'scripts/py/README.md'):
        path = root/name
        if not path.is_file():
            raise FileNotFoundError(path)
        files.add(path)
    manifest = root/'scripts/py/CONFIDENCE_HIGH_GE_W1_SHA256SUMS.txt'
    payloads = {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(files)}
    manifest.write_text(''.join(hashlib.sha256(content).hexdigest()+'  '+name+'\n'
                                for name, content in payloads.items()), encoding='utf-8', newline='\n')
    payloads[manifest.relative_to(root).as_posix()] = manifest.read_bytes()
    destination = root/'scripts/py/confidence_high_ge_w1_20261115.zip'
    with zipfile.ZipFile(destination, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, content in payloads.items():
            archive.writestr(name, content)
    with zipfile.ZipFile(destination) as archive:
        assert archive.testzip() is None
        for name, content in payloads.items():
            assert archive.read(name) == content
        assert all(name.startswith(('scripts/', 'docs/')) for name in archive.namelist())
    print(f'Verified {len(payloads)} source/documentation files: {destination}')
    print('ZIP SHA256: '+hashlib.sha256(destination.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
