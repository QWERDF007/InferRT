import json
import os
from pathlib import Path
import subprocess
import sys


HOOK = Path(__file__).resolve().parents[2] / '.codex/hooks/worklog_reminder.py'


def test_skip_worktree_ledger(tmp_path):
    def git(*args):
        return subprocess.run(['git', *args], cwd=tmp_path, capture_output=True,
                              check=True, text=True).stdout

    def stop():
        result = subprocess.run([sys.executable, str(HOOK)], cwd=tmp_path, check=True,
                                input=json.dumps({'cwd': str(tmp_path)}), capture_output=True,
                                encoding='utf-8', env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        return json.loads(result.stdout)

    git('init', '-q')
    ledger = tmp_path / 'WORKLOG.md'
    ledger.write_text('# Ledger\n', encoding='utf-8')
    git('add', 'WORKLOG.md')
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', '-c', 'commit.gpgsign=false',
        'commit', '-qm', 'baseline')
    git('update-index', '--skip-worktree', 'WORKLOG.md')
    (tmp_path / 'app.cpp').write_text('int main() {}\n', encoding='utf-8')
    assert stop()['decision'] == 'block'

    with ledger.open('a', encoding='utf-8') as stream:
        stream.write('Updated app.cpp\n')
    assert git('status', '--porcelain').splitlines() == ['?? app.cpp']
    assert stop() == {}
    assert git('ls-files', '-v', '--', 'WORKLOG.md').strip() == 'S WORKLOG.md'
