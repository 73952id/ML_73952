"""Run Lab 08 sections 1-5 and save real notebook outputs."""
import base64
import contextlib
import io
import json
import os
import sys
from pathlib import Path


class Tee(io.StringIO):
    def __init__(self, terminal):
        super().__init__()
        self.terminal = terminal

    def write(self, text):
        self.terminal.write(text)
        self.terminal.flush()
        return super().write(text)

    def flush(self):
        self.terminal.flush()


def main():
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    path = root/'quantization.ipynb'
    notebook = json.loads(path.read_text(encoding='utf-8'))
    namespace = {'__name__':'__main__'}
    count = 0
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        count += 1
        print(f'Executing section {count}/5',flush=True)
        output = Tee(sys.stdout)
        with contextlib.redirect_stdout(output),contextlib.redirect_stderr(output):
            exec(compile(''.join(cell['source']),f'<section {count}>','exec'),namespace)
        cell['execution_count'] = count
        cell['outputs'] = [{'output_type':'stream','name':'stdout','text':output.getvalue().splitlines(True)}]
        if count == 5:
            png = base64.b64encode((root/'results'/'accuracy_tradeoffs.png').read_bytes()).decode('ascii')
            cell['outputs'].append({'output_type':'display_data','data':{'image/png':png},'metadata':{}})
        path.write_text(json.dumps(notebook,indent=1,ensure_ascii=False),encoding='utf-8')
    from lab08.src.report import build_report
    build_report(root)
    print('Sections 1-5 completed; report updated.',flush=True)


if __name__ == '__main__':
    main()
