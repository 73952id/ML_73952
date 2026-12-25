"""Execute the evidence notebook and save rich outputs without retraining."""
import json
import sys
from pathlib import Path
from jupyter_client import KernelManager


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / 'training_pipeline.ipynb'
    nb = json.loads(path.read_text(encoding='utf-8'))
    manager = KernelManager()
    manager.kernel_spec.argv = [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}']
    manager.start_kernel(cwd=str(root.parent))
    client = manager.client()
    client.start_channels()
    client.wait_for_ready(timeout=90)
    try:
        for cell in nb['cells']:
            if cell['cell_type'] != 'code':
                continue
            message_id = client.execute(''.join(cell['source']))
            outputs = []
            while True:
                message = client.get_iopub_msg(timeout=120)
                if message.get('parent_header', {}).get('msg_id') != message_id:
                    continue
                kind, content = message['header']['msg_type'], message['content']
                if kind == 'execute_input':
                    cell['execution_count'] = content['execution_count']
                elif kind == 'stream':
                    outputs.append(dict(output_type='stream', name=content['name'], text=content['text']))
                elif kind in ['display_data', 'execute_result']:
                    output = dict(output_type=kind, data=content['data'], metadata=content.get('metadata', {}))
                    if kind == 'execute_result':
                        output['execution_count'] = content['execution_count']
                    outputs.append(output)
                elif kind == 'error':
                    raise RuntimeError(str(content))
                elif kind == 'status' and content['execution_state'] == 'idle':
                    break
            cell['outputs'] = outputs
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding='utf-8')
        print('Saved executed Lab 06 notebook with tables and plots.')
    finally:
        client.stop_channels()
        manager.shutdown_kernel(now=True)


if __name__ == '__main__':
    main()
