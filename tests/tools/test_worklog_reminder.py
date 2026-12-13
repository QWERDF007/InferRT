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
    docs = tmp_path / '说明'
    docs.mkdir()
    (docs / 'WORKLOG.md').write_text('nested', encoding='utf-8')
    (docs / '中文.md').write_text('docs', encoding='utf-8')
    assert stop() == {}
    git('add', '说明')
    assert stop() == {}
    (tmp_path / 'app.cpp').write_text('int main() {}\n', encoding='utf-8')
    reminder = stop()
    assert 'WORKLOG.md' in reminder['systemMessage']
    assert 'decision' not in reminder

    with ledger.open('a', encoding='utf-8') as stream:
        stream.write('Updated app.cpp\n')
    assert '?? app.cpp' in git('status', '--porcelain').splitlines()
    assert stop() == {}
    assert git('ls-files', '-v', '--', 'WORKLOG.md').strip() == 'S WORKLOG.md'


def test_renamed_source_and_chinese_path(tmp_path):
    def git(*args):
        subprocess.run(['git', *args], cwd=tmp_path, check=True)

    git('init', '-q')
    (tmp_path / '源 文件.cpp').write_text('test')
    git('add', '.')
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.invalid', '-c', 'commit.gpgsign=false',
        'commit', '-qm', 'baseline')
    git('mv', '源 文件.cpp', '说明.md')
    result = subprocess.run([sys.executable, str(HOOK)], cwd=tmp_path, input='{}', capture_output=True,
                            encoding='utf-8', check=True, env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    assert 'WORKLOG.md' in json.loads(result.stdout)['systemMessage']
