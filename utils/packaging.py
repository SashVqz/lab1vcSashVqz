import zipfile
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

CODE_DIRS = ('core', 'utils')
PROJECT_NAME = 'lab1SashVqz'

def _codeFiles():
    code = [path for folder in CODE_DIRS for path in sorted((PROJECT_DIR / folder).rglob('*.py'))]

    return code + sorted(path for path in (PROJECT_DIR / 'assets').rglob('*') if path.suffix in ('.npz', '.jpg'))

def buildColabZip(zipPath=PROJECT_DIR / f'{PROJECT_NAME}.zip'):
    with zipfile.ZipFile(zipPath, 'w', zipfile.ZIP_DEFLATED) as file:
        for path in [*_codeFiles(), PROJECT_DIR / 'requirements.txt']:
            file.write(path, Path(PROJECT_NAME) / path.relative_to(PROJECT_DIR))

    return zipPath

if __name__ == '__main__':
    print(buildColabZip())
