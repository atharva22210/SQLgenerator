"""Pinned official sources. Preserve downloads before adapting any records."""
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import tarfile
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

GITHUB = {
    'spiderman': ('cloudera/spiderman', 'fbda7bee4d6201a22806a23c8deb3008a1bb0cfe', 'dataset_mysql/'),
    'logiccat': ('Ffunkytao/LogicCat', '8f0849a3c57fa57f7667e04b17ea1b45ebd80513', 'MySQL/'),
}
HF = {
    'nvidia': ('nvidia/Nemotron-SFT-Competitive-Programming-v2', 'ac78e380564369023cecdbdee77d54bdeb561f70', ['data/text_to_sql.jsonl']),
    'dataframer': ('dataframer/text_to_sql', 'beff2e9175a9607610e98bdd72a635a6f9f8d148', ['dataframer_text_to_sql.jsonl']),
    'bird': ('birdsql/bird_mini_dev', '5b256b5a9c17478f06ed6912612e9a14d17065c8',
             ['data/mini_dev_mysql.jsonl', 'data/manifest.json', 'baseline_inference/schemas/mysql.json', 'README.md']),
}


def digest(path):
    """Incrementally hash large raw files without loading them into RAM."""
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024*1024), b''):
            h.update(part)
    return h.hexdigest()


def save(path, value):
    """Atomically replace a JSON artifact. Volume commits are the caller's job."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.writing')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    tmp.replace(path)


def jsonl(path, rows):
    """Write JSONL without modifying the original source files."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.writing')
    with tmp.open('w') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    tmp.replace(path)


def download(url, path, token=None):
    """Retry network failures, and publish only a complete, hashed download."""
    path = Path(path)
    if path.exists():
        return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path), url=url)
    path.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=4, backoff_factor=1,
                               status_forcelist=[429, 500, 502, 503, 504])))
    headers = {'Authorization': 'Bearer ' + token} if token else {}
    with session.get(url, headers=headers, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        tmp = path.with_suffix(path.suffix + '.partial')
        with tmp.open('wb') as stream:
            for chunk in response.iter_content(1024*1024):
                stream.write(chunk)
        tmp.replace(path)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=digest(path), url=url)


def collect(root, commit=lambda: None):
    """Download only the NVIDIA SQL file, official repository data, and BIRD MySQL.

    DataFramer's access gate is recorded separately. Other errors remain explicit.
    Original archives and files are immutable, with pinned revision and SHA256.
    """
    root = Path(root)
    manifest = {}
    for name, (repo, revision, prefix) in GITHUB.items():
        folder = root / 'raw' / name
        archive = folder / 'source.tar.gz'
        item = download(f'https://codeload.github.com/{repo}/tar.gz/{revision}', archive)
        with tarfile.open(archive) as tar:
            for member in tar:
                relative = Path(*Path(member.name).parts[1:])
                if not member.isfile() or not str(relative).startswith(prefix):
                    continue
                if '..' in relative.parts or relative.is_absolute():
                    raise ValueError('Unsafe archive path')
                target = folder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    with tar.extractfile(member) as source, target.open('wb') as output:
                        for chunk in iter(lambda: source.read(1024*1024), b''):
                            output.write(chunk)
        manifest[name] = dict(repository=repo, revision=revision, files=[item], status='downloaded')
        save(root / 'sources.json', manifest)
        commit()
    for name, (repo, revision, files) in HF.items():
        items = []
        try:
            for file in files:
                items.append(download(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{file}',
                                      root / 'raw' / name / file, os.environ.get('HF_TOKEN')))
            manifest[name] = dict(repository=repo, revision=revision, files=items, status='downloaded')
        except requests.HTTPError as exc:
            if name != 'dataframer' or exc.response.status_code not in (401, 403):
                raise
            manifest[name] = dict(repository=repo, revision=revision, status='access_required',
                                  reason='Accept source access terms using the account attached to HF_TOKEN')
        save(root / 'sources.json', manifest)
        commit()
    return manifest


def rows(path):
    """Stream JSONL or load a bounded official JSON list."""
    path = Path(path)
    if path.suffix == '.jsonl':
        with path.open() as stream:
            for index, line in enumerate(stream):
                if line.strip():
                    yield index, json.loads(line)
    else:
        for index, row in enumerate(json.loads(path.read_text())):
            yield index, row


def record(source, source_id, database, question, schema, sql, split, **extra):
    """Unified source record, before static validation or difficulty estimation."""
    return dict(example_id=f'{source}:{source_id}', source=source, source_id=str(source_id),
                database_id=database, question=question, mysql_schema=schema,
                reference_sql=sql, original_split=split, dialect='mysql', evidence='',
                validation=dict(semantic_status='not_reviewed', execution_status='not_checked'), **extra)


def adapt(root, source_counts=None):
    """Yield source records, preserving official train/test assignments.

    NVIDIA schema/context extraction uses explicit heading boundaries, never
    a guessed SQL substring. Embedded INSERTs remain evidence for the audit.
    """
    root = Path(root) / 'raw'
    source_counts = {} if source_counts is None else source_counts
    folder = root / 'spiderman' / 'dataset_mysql'
    for split in ('train', 'test'):
        with (folder / f'{split}_queries.csv').open(newline='') as stream:
            for row in csv.DictReader(stream):
                db = row['database']
                schema = (folder / 'databases' / db / 'schema.sql').read_text()
                yield record('spiderman', row['id'], db, row['question'], schema, row['sql'], split,
                             fixture_directory=str(folder / 'databases' / db / 'data'))
    folder = root / 'logiccat' / 'MySQL'
    for split in ('train', 'dev', 'test'):
        for index, row in rows(folder / f'{split}.json'):
            db = row['db_id']
            path = folder / 'database' / (db + '.sql')
            yield record('logiccat', f'{split}-{index}', db, row.get('question', ''),
                         path.read_text() if path.exists() else '', row.get('query', row.get('SQL', '')), split,
                         source_difficulty=row.get('difficulty'))
    for index, row in rows(root / 'nvidia' / 'data/text_to_sql.jsonl'):
        source_counts['nvidia/raw_rows'] = source_counts.get('nvidia/raw_rows', 0)+1
        if row.get('dialect', '').casefold() != 'mysql':
            source_counts['nvidia/non_mysql'] = source_counts.get('nvidia/non_mysql', 0)+1
            continue
        users = [m['content'] for m in row['messages'] if m['role'] == 'user']
        assistants = [m['content'] for m in row['messages'] if m['role'] == 'assistant']
        if len(users) != 1 or len(assistants) != 1:
            source_counts['nvidia/unsupported_message_format'] = source_counts.get('nvidia/unsupported_message_format', 0)+1
            continue
        schema = users[0].split('### Database Schema\n', 1)[-1]
        if '### Task\n' not in schema:
            source_counts['nvidia/missing_task_boundary'] = source_counts.get('nvidia/missing_task_boundary', 0)+1
            continue
        context, task = schema.split('### Task\n', 1)
        question = task.split('### SQL Query', 1)[0].strip()
        sql = assistants[0].strip()
        if sql.startswith('```'):
            sql = sql.split('\n', 1)[1].rsplit('```', 1)[0].strip()
        yield record('nvidia', f"{row.get('uuid', 'row')}-{index}", None, question, context, sql, 'train',
                     source_difficulty=row.get('complexity'))
    path = root / 'dataframer/dataframer_text_to_sql.jsonl'
    if path.exists():
        for index, row in rows(path):
            # Explicit supported field aliases. Missing formats are quarantined.
            yield record('dataframer', row.get('id', index), row.get('db_id'),
                         row.get('question', row.get('sql_prompt', row.get('prompt', ''))),
                         row.get('schema', row.get('sql_context', '')),
                         row.get('sql', row.get('query', '')), 'test',
                         source_difficulty=row.get('sql_complexity', row.get('complexity')))
