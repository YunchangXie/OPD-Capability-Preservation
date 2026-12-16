"""Install checksum-verified English Punkt tables from a fixed official revision."""

import hashlib
import io
import os
from pathlib import Path
import uuid
import zipfile

from eval_config import load_config

ENGLISH_FILES = ('collocations.tab', 'sent_starters.txt', 'abbrev_types.txt', 'ortho_context.tab')


def install_punkt_tab(nltk_dir=None, archive_bytes=None, cfg=None):
    """Keep NLTK security checks enabled and install only the required data files."""
    import nltk

    cfg = cfg or load_config()
    nltk_dir = Path(nltk_dir or cfg.path('nltk_dir'))
    if archive_bytes is None:
        import requests
        url = (f'https://raw.githubusercontent.com/nltk/nltk_data/{cfg.settings["nltk"]["revision"]}'
               '/packages/tokenizers/punkt_tab.zip')
        response = requests.get(url, timeout=cfg.download['resource_timeout_seconds'], allow_redirects=False)
        if response.status_code != 200:
            raise RuntimeError(f'Official resource download returned HTTP {response.status_code}')
        archive_bytes = response.content
    if hashlib.sha256(archive_bytes).hexdigest() != cfg.settings['nltk']['sha256']:
        raise ValueError('Punkt resource checksum mismatch; no files were installed.')

    # Extract an explicit file list; do not load pickle models or archive paths.
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as bundle:
        for filename in ENGLISH_FILES:
            relative = 'punkt_tab/english/' + filename
            target = nltk_dir / 'tokenizers' / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + '.partial-' + uuid.uuid4().hex)
            partial.write_bytes(bundle.read(relative))
            partial.replace(target)

    os.environ['NLTK_DATA'] = str(nltk_dir)
    if str(nltk_dir) not in nltk.data.path:
        nltk.data.path.insert(0, str(nltk_dir))
    # Check the same legacy entry point that the official IFEval scorer uses.
    tokenizer = nltk.data.load('nltk:tokenizers/punkt/english.pickle')
    assert tokenizer.tokenize('One sentence. Another sentence.') == [
        'One sentence.', 'Another sentence.']
    print('Scoring dependencies ready:', nltk_dir)
    return nltk_dir


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--runtime-root', type=Path)
    args = parser.parse_args()
    install_punkt_tab(cfg=load_config(args.config, root=args.root, runtime_root=args.runtime_root))
