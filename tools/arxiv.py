"""Assemble the paper and supplement from the current two LaTeX builds."""
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'build' / 'Robust-Reward-Scheduling-v23-arXiv.zip'


def pack():
    docs = [('manuscript', 'main'), ('supplement', 'supplement')]
    files = {}
    config = {'process': {'compiler': 'pdflatex'}, 'sources': []}

    def add(name, path):
        if name in files and files[name] != path:
            raise ValueError(f'Conflicting source files for {name}')
        files[name] = path

    for folder, stem in docs:
        entry = stem + '.tex'
        config['sources'].append({'filename': entry, 'usage': 'toplevel'})
        add(stem + '.bbl', ROOT / 'build' / stem / (stem + '.bbl'))
        todo, done = [entry], set()
        while todo:
            name = todo.pop()
            if name in done:
                continue
            done.add(name)
            path = ROOT / folder / name
            add(name, path)
            tex = path.read_text(encoding='utf-8')
            for dep in re.findall(r'\\input\{([^}]+)\}', tex):
                todo.append(dep if dep.endswith('.tex') else dep + '.tex')
            for fig in re.findall(r'\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}', tex):
                add(fig, ROOT / folder / fig)
    with ZipFile(DEST, 'w', compression=ZIP_DEFLATED) as zipfile:
        zipfile.writestr('00README.json', json.dumps(config, indent=2) + '\n')
        for name, path in sorted(files.items()):
            zipfile.write(path, name)
    print(f'Wrote {DEST.name} with {1 + len(files)} files')


if __name__ == '__main__':
    pack()
