"""Classify existing crops using Gemini; cached results survive reruns in one runtime."""
import csv
import hashlib
import io
import json
import math
import re
import shutil
import stat
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

LABELS = ('ink', 'scratch', 'both')
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
SCHEMA = {
    'type': 'object',
    'properties': {
        'predicted_class': {'type': 'string', 'enum': list(LABELS)},
        'reason': {'type': 'string'},
        'needs_review': {'type': 'boolean'},
    },
    'required': ['predicted_class', 'reason', 'needs_review'],
    'additionalProperties': False,
}
FIELDS = ['source_image', 'box_number', 'ground_truth_raw', 'ground_truth', 'label_status', 'is_correct', 'evaluation_status', 'source_image_folder', 'input_crop', 'relative_crop', 'status',
          'predicted_class', 'reason', 'needs_review', 'output_path', 'error',
          'model_requested', 'model_returned', 'input_sha256', 'width', 'height',
          'prompt_token_count', 'candidates_token_count', 'thoughts_token_count',
          'total_token_count', 'timestamp_utc']


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(1024**2), b''):
            h.update(data)
    return h.hexdigest()


def safe_relative(name):
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name or '\x00' in name:
        raise ValueError(f'Unsupported path inside input: {name!r}')
    return path


def discover(source, upload_dir):
    upload_dir = Path(upload_dir)
    if source is None or not str(source).strip():
        found = sorted(p for p in upload_dir.iterdir() if p.is_file() and p.suffix.lower() == '.zip')
        if len(found) != 1:
            raise ValueError(f'Upload one crop ZIP, or set INPUT_PATH exactly. ZIP files found: {[p.name for p in found]}')
        path = found[0]
    else:
        path = Path(source).expanduser()
        path = path if path.is_absolute() else upload_dir / path
    path = path.resolve()
    if not path.exists():
        raise FileNotFoundError(f'Upload first, then use Files > Copy path: {path}')
    members = []
    if path.is_dir():
        if path == upload_dir.resolve():
            raise ValueError('Select the specific crops folder, not all of /content.')
        for p in sorted(path.rglob('*')):
            if p.is_file() and not any(x.is_symlink() for x in (p, *p.parents)):
                members.append((p.relative_to(path).as_posix(), p.stat().st_size, str(p)))
    else:
        if not zipfile.is_zipfile(path):
            raise ValueError(f'File is not a readable ZIP ({path.stat().st_size:,} bytes). Wait for upload to finish: {path}')
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError('ZIP symlinks are unsupported.')
                members.append((member.filename, member.file_size, None))
    seen, records = set(), []
    for name, size, local in sorted(members):
        rel = safe_relative(name)
        if any(p.startswith('.') or p == '__MACOSX' for p in rel.parts) or rel.suffix.lower() not in EXTENSIONS:
            continue
        cropped_rel = rel
        safe_relative(str(cropped_rel))
        key = str(cropped_rel).casefold()
        if key in seen:
            raise ValueError(f'Duplicate crop path: {cropped_rel}. Upload only one crop tree.')
        seen.add(key)
        if size > 128 * 1024**2:
            raise ValueError(f'Image exceeds 128 MiB: {name}')
        record = {'input_crop': name, 'relative_crop': str(cropped_rel),
                  'source_image_folder': str(cropped_rel.parent),
                  'record_id': hashlib.sha256(name.encode()).hexdigest(),
                  'size': size}
        if local:
            record['local_path'] = local
        else:
            record['zip_path'] = str(path)
        record.update(filename_ground_truth(name))
        records.append(record)
    if not records:
        raise ValueError('No crop images found. Upload real.zip containing the labeled defect crops, including subfolders.')
    # Fingerprint actual bytes: a changed archive/folder gets a separate run.
    if path.is_file():
        digest = sha_file(path)
    else:
        h = hashlib.sha256()
        for r in records:
            r['file_sha256'] = sha_file(r['local_path'])
            h.update((r['input_crop'] + '\0' + r['file_sha256'] + '\0').encode())
        digest = h.hexdigest()
    return {'source_path': str(path), 'source_sha256': digest,
            'input_scope': 'all supported images in the supplied real crop ZIP/folder',
            'input_count': len(records), 'records': records}


def read_crop(record):
    if 'local_path' in record:
        data = Path(record['local_path']).read_bytes()
    else:
        with zipfile.ZipFile(record['zip_path']) as z:
            data = z.read(record['input_crop'])
    if record.get('file_sha256') and hashlib.sha256(data).hexdigest() != record['file_sha256']:
        raise ValueError('Input file changed after Cell 3. Rerun Cell 3 to build a new run.')
    return data


def png_for_api(data):
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Multi-frame image: export a single crop first.')
        image = ImageOps.exif_transpose(image)
        image.load()
        rgba = image.convert('RGBA')
        background = Image.new('RGBA', rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert('RGB')
        stream = io.BytesIO()
        rgb.save(stream, format='PNG')
        payload = stream.getvalue()
        if len(payload) > 12 * 1024**2:
            raise ValueError('PNG exceeds 12 MiB. Reduce this crop before sending; no automatic downscaling was applied.')
        return payload, {'width': rgb.width, 'height': rgb.height}


def parse_prediction(text):
    obj = json.loads(text)
    if not isinstance(obj, dict) or obj.get('predicted_class') not in LABELS:
        raise ValueError('Response did not contain a valid class.')
    if not isinstance(obj.get('reason'), str) or not obj['reason'].strip():
        raise ValueError('Response did not contain a reason.')
    if type(obj.get('needs_review')) is not bool:
        raise ValueError('Response did not contain a boolean needs_review.')
    return {k: obj[k] for k in ('predicted_class', 'reason', 'needs_review')}


def prepare_run(manifest, config, base_dir):
    identity = {'source_sha256': manifest['source_sha256'], 'model': config['model'],
                'prompt': config['prompt'], 'schema': SCHEMA, 'max_output_tokens': config['max_output_tokens'],
                'preprocess': 'native-size-exif-rgb-white-alpha-png-v1', 'version': 2, 'evaluation_version': 'filename-suffix-three-class-v1'}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(base_dir) / key
    out.mkdir(parents=True, exist_ok=True)
    for folder in ('records', 'raw_responses', *LABELS):
        (out / folder).mkdir(exist_ok=True)
    write_json(out / 'config.json', dict(identity, request_interval_seconds=config['request_interval_seconds']))
    write_json(out / 'input_manifest.json', manifest)
    return out


def result_for(record, out):
    p = Path(out) / 'records' / (record['record_id'] + '.json')
    return json.loads(p.read_text()) if p.exists() else None


def error_text(exc):
    # API keys are kept only in Colab Secrets/client memory, not output files.
    message = str(exc)
    message = re.sub(r'AIza[0-9A-Za-z_-]{20,}', '[REDACTED_KEY]', message)
    message = re.sub(r'(?i)([?&]key=)[^&\s]+', r'\1[REDACTED_KEY]', message)
    return (type(exc).__name__ + ': ' + message)[:2000]


def run(manifest, config, out, call_model, sleep_fn=time.sleep):
    interval = config['request_interval_seconds']
    if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval < 0:
        raise ValueError('REQUEST_INTERVAL_SECONDS must be a nonnegative number.')
    cap = config.get('max_new_images')
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError('MAX_NEW_IMAGES must be None or a positive integer.')
    out = Path(out)
    pending = [r for r in manifest['records'] if not (result_for(r, out) or {}).get('status') == 'ok']
    if cap:
        pending = pending[:cap]
    print(f'Total crops: {manifest["input_count"]}; this run: {len(pending)} pending crops.')
    stop = 'finished_selected_images'
    attempted = 0
    try:
        for record in pending:
            row = dict(record, status='error', predicted_class='', reason='', needs_review='', output_path='',
                       error='', model_requested=config['model'], timestamp_utc=datetime.now(timezone.utc).isoformat())
            try:
                original = read_crop(record)
                payload, image_info = png_for_api(original)
                row.update(image_info, input_sha256=hashlib.sha256(original).hexdigest())
            except Exception as exc:
                row['error'] = error_text(exc)
                write_json(out / 'records' / (record['record_id'] + '.json'), evaluate_row(row))
                print('Unreadable crop:', record['input_crop'])
                continue
            if attempted and interval:
                sleep_fn(interval)
            attempted += 1
            try:
                response = call_model(payload)
            except Exception as exc:
                code = getattr(exc, 'code', None)
                row['error'] = error_text(exc)
                write_json(out / 'records' / (record['record_id'] + '.json'), evaluate_row(row))
                stop = 'quota_or_rate_limit' if str(code) == '429' else 'api_error'
                print(f'Stopped: {stop}. {row["error"]}')
                print('Completed crops are saved. Check the quota/key/model, then rerun Cell 4; successes will be skipped.')
                break
            write_json(out / 'raw_responses' / (record['record_id'] + '.json'), response)
            try:
                row.update(parse_prediction(response.get('text') or ''))
                relative = PurePosixPath(row['predicted_class']) / record['relative_crop']
                destination = out.joinpath(*relative.parts)
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(original)
                row.update(status='ok', output_path=str(relative), model_returned=response.get('model_version', ''))
                for k in ('prompt_token_count', 'candidates_token_count', 'thoughts_token_count', 'total_token_count'):
                    row[k] = (response.get('usage_metadata') or {}).get(k)
                print(f'{record["relative_crop"]} -> {row["predicted_class"]}' + (' [review]' if row['needs_review'] else ''))
            except Exception as exc:
                row.update(status='error', predicted_class='', reason='', needs_review='', output_path='', error=error_text(exc))
                stop = 'invalid_response_or_export_error'
                print('Stopped: response/export error; see errors.csv and raw_responses/.')
            write_json(out / 'records' / (record['record_id'] + '.json'), evaluate_row(row))
            if row['status'] != 'ok':
                break
    except KeyboardInterrupt:
        stop = 'interrupted'
        print('Interrupted. Completed crops were saved; run Cell 5 to download partial results.')
    finally:
        return_summary = export_reports(manifest, out, stop, attempted)
    return return_summary


def filename_ground_truth(filename):
    """Local evaluation only. Nothing from this parser is sent to Gemini."""
    stem = PurePosixPath(filename).stem
    raw = stem.rsplit('_', 1)[-1] if '_' in stem else ''
    label = {'ink': 'ink', 'scratch': 'scratch', 'ink+scratch': 'both', 'both': 'both'}.get(raw.lower(), '')
    source = re.match(r'^(.*)_box(\d+)_', stem, flags=re.IGNORECASE)
    return {'ground_truth_raw': raw, 'ground_truth': label,
            'label_status': 'valid' if label else 'missing_or_unknown',
            'source_image': source.group(1) if source else '',
            'box_number': int(source.group(2)) if source else None}


def evaluate_row(row):
    row = dict(row)
    row.update(filename_ground_truth(row['input_crop']))
    row['is_correct'] = None
    if row['status'] != 'ok':
        row['evaluation_status'] = row['status']
    elif row['label_status'] != 'valid':
        row['evaluation_status'] = 'unlabeled'
    elif row.get('predicted_class') not in LABELS:
        raise ValueError('Cached prediction is outside the current three-class taxonomy.')
    else:
        row['is_correct'] = row['ground_truth'] == row['predicted_class']
        row['evaluation_status'] = 'correct' if row['is_correct'] else 'incorrect'
    return row


def export_reports(manifest, out, stop_reason='not_started', attempted=0):
    out = Path(out)
    rows = []
    for record in manifest['records']:
        row = result_for(record, out) or dict(record, status='pending', predicted_class='', error='')
        if row['status'] == 'ok':
            output_file = out / row['output_path']
            if not output_file.is_file() or sha_file(output_file) != row['input_sha256']:
                raise RuntimeError('Cached output missing/changed. Restore it or remove its records/*.json entry to retry.')
        rows.append(evaluate_row(row))
    for name, selection in [('results.csv', rows), ('errors.csv', [r for r in rows if r['status'] == 'error']),
                            ('pending.csv', [r for r in rows if r['status'] == 'pending']),
                            ('incorrect.csv', [r for r in rows if r['is_correct'] is False])]:
        with (out / name).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(selection)
    success = sum(r['status'] == 'ok' for r in rows)
    evaluated = [r for r in rows if r['is_correct'] is not None]
    correct = sum(r['is_correct'] is True for r in evaluated)
    summary = {'total_crops': len(rows), 'classified': success,
               'errors': sum(r['status'] == 'error' for r in rows),
               'pending': sum(r['status'] == 'pending' for r in rows),
               'unlabeled_count': sum(r['label_status'] != 'valid' for r in rows),
               'evaluated_count': len(evaluated), 'correct_count': correct,
               'incorrect_count': len(evaluated) - correct,
               'accuracy': correct / len(evaluated) if evaluated else None,
               'coverage': len(evaluated) / len(rows) if rows else None,
               'all_images_classified': bool(rows) and success == len(rows),
               'all_images_evaluated': bool(rows) and len(evaluated) == len(rows),
               'class_counts': {c: sum(r['status'] == 'ok' and r.get('predicted_class') == c for r in rows) for c in LABELS},
               'needs_review': sum(r['status'] == 'ok' and r.get('needs_review') is True for r in rows),
               'stop_reason': stop_reason, 'api_attempts_this_run': attempted,
               'ground_truth_source': 'filename suffix (_ink, _scratch, _ink+scratch; _both also accepted)',
               'accuracy_definition': 'Exact three-class matches / successful predictions with recognized filename labels',
               'evaluation_scope': 'Defect-crop classification only; not defect detection or false-positive rejection.'}
    write_json(out / 'summary.json', summary)
    write_evaluation_excel(rows, summary, out / 'classification_evaluation.xlsx', labels=LABELS)
    (out / 'README.txt').write_text(
        'Gemini classification of real defect crops into ink, scratch, both (ink+scratch).\n'
        'Ground truth is parsed locally from the final filename suffix, after removing its extension.\n'
        'Neither filenames, paths nor filename labels are sent to Gemini. Only RGB PNG image bytes and a fixed prompt are sent.\n'
        'both requires visible evidence of ink AND scratch; it does not mean uncertainty.\n'
        'classification_evaluation.xlsx contains per-image comparisons and summary metrics.\n'
        'Accuracy = correct / evaluated. Only successful predictions with recognized labels are evaluated.\n'
        'API errors, pending inputs and unknown labels are excluded; coverage shows the evaluated fraction of all inputs.\n'
        'A both->ink or both->scratch result is incorrect under exact three-class matching.\n'
        'needs_review is not calibrated confidence. Ground truth correctness is assumed from your filenames.\n'
        'This measures classification of provided real crops, not detector performance or false-positive rejection.\n'
        'Use tune images to refine prompts; reserve test images for final evaluation. No dataset split is assumed from real.zip.\n'
        'Cached successes are reused only for the same input/model/prompt/workflow while Colab files remain.\n'
        'Download partial results before deleting the runtime. No API key is saved in this output.\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return summary




def gemini_callable(client, config):
    from google.genai import types
    def call(payload):
        response = client.models.generate_content(
            model=config['model'],
            contents=[types.Part.from_bytes(data=payload, mime_type='image/png'), config['prompt']],
            config=types.GenerateContentConfig(response_mime_type='application/json',
                response_json_schema=SCHEMA, max_output_tokens=config['max_output_tokens']))
        usage = response.usage_metadata
        return {'text': response.text, 'model_version': response.model_version,
                'response_id': response.response_id,
                'usage_metadata': usage.model_dump(mode='json') if usage else None,
                'raw_response': response.model_dump(mode='json', exclude_none=True)}
    return call


"""Excel report for image-only Gemini predictions evaluated against filename labels.

Only successful, valid-label predictions contribute to accuracy/confusion metrics.
This module does not call a model or infer ground truth from image contents.
"""
from pathlib import Path
import re


def write_evaluation_excel(rows, summary, out_path, labels=('ink', 'scratch', 'both')):
    """Write Results, Summary, Confusion_Matrix, Per_Class and Errors worksheets.

    Text cells are explicitly stored as literal strings (including '=...' values).
    Metrics are derived from the provided rows; no Excel recalculation is required.
    Returns the output Path. No input files are changed.
    """
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.table import Table, TableStyleInfo

    rows = list(rows)
    labels = tuple(labels)
    if not labels or len(labels) != len(set(labels)):
        raise ValueError('Provide distinct class labels.')
    recognized = set(labels)
    palette = dict(navy='17365D', teal='087E8B', pale='E8F2F6', green='E2F0D9',
                   red='FCE4D6', yellow='FFF2CC', gray='E7E6E6', text='243746')
    thin = Side(style='thin', color='D8E1E8')

    def text_cell(cell, value):
        # XML forbids several control characters, including U+0000.
        value = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F]', '', str(value))[:32767]
        cell.value = value
        cell.data_type = 's'
        cell.number_format = '@'

    def put(ws, row, col, value):
        c = ws.cell(row, col)
        if isinstance(value, str):
            text_cell(c, value)
        elif value is None:
            c.value = None
        else:
            c.value = value
        c.font = Font(name='Calibri', size=11, color=palette['text'])
        c.alignment = Alignment(vertical='top', wrap_text=True)
        return c

    def prepare(ws, title, note, columns):
        ws.sheet_view.showGridLines = False
        width = max(columns, 3)
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=width)
        put(ws, 1, 1, title)
        ws.cell(1, 1).font = Font(name='Calibri', size=18, bold=True, color='FFFFFF')
        ws.cell(1, 1).fill = PatternFill('solid', fgColor=palette['navy'])
        ws.row_dimensions[1].height = 34
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=width)
        put(ws, 2, 1, note)
        ws.cell(2, 1).font = Font(name='Calibri', size=10, color='526879')
        ws.row_dimensions[2].height = 32
        ws.freeze_panes = 'B5'
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.orientation = 'landscape'
        ws.page_setup.paperSize = ws.PAPERSIZE_A4
        ws.page_setup.fitToWidth = 1
        ws.page_setup.fitToHeight = 0
        ws.print_title_rows = '1:4'
        ws.oddFooter.center.text = 'Page &P of &N'

    def heading(ws, headers):
        for col, value in enumerate(headers, 1):
            c = put(ws, 4, col, value)
            c.fill = PatternFill('solid', fgColor=palette['teal'])
            c.font = Font(name='Calibri', bold=True, color='FFFFFF', size=11)
            c.border = Border(bottom=thin)
        ws.row_dimensions[4].height = 32

    def table(ws, name, nrows, ncols):
        ref = f'A4:{get_column_letter(ncols)}{4 + nrows}'
        ws.auto_filter.ref = ref
        if nrows:
            t = Table(displayName=name, ref=ref)
            t.tableStyleInfo = TableStyleInfo(name='TableStyleMedium2',
                showFirstColumn=False, showLastColumn=False,
                showRowStripes=True, showColumnStripes=False)
            ws.add_table(t)
        ws.print_options.horizontalCentered = True
        ws.print_area = f'A1:{get_column_letter(ncols)}{max(4, 4 + nrows)}'

    def evaluation(row):
        status = row.get('status', '')
        if status != 'ok':
            return 'pending' if status == 'pending' else 'error'
        if row.get('label_status') != 'valid' or row.get('ground_truth') not in recognized:
            return 'unlabeled'
        if row.get('predicted_class') not in recognized:
            return 'invalid_prediction'
        return 'correct' if row['ground_truth'] == row['predicted_class'] else 'incorrect'

    evaluated = [r for r in rows if evaluation(r) in ('correct', 'incorrect')]
    correct = sum(evaluation(r) == 'correct' for r in evaluated)
    count = len(evaluated)
    accuracy = correct / count if count else None
    coverage = count / len(rows) if rows else None
    matrix = {actual: {pred: 0 for pred in labels} for actual in labels}
    for row in evaluated:
        matrix[row['ground_truth']][row['predicted_class']] += 1

    wb = Workbook()
    results_ws = wb.active
    results_ws.title = 'Results'
    summary_ws = wb.create_sheet('Summary')
    matrix_ws = wb.create_sheet('Confusion_Matrix')
    class_ws = wb.create_sheet('Per_Class')
    error_ws = wb.create_sheet('Errors')
    wb.properties.title = 'Gemini crop classification and filename ground-truth comparison'
    wb.properties.subject = 'ink / scratch / both classification evaluation'
    wb.properties.creator = 'Gemini crop classification notebook'
    wb.active = 1

    result_columns = [
        ('Crop file', 'relative_crop', 38),
        ('Ground truth', 'ground_truth', 16),
        ('Prediction', 'predicted_class', 16),
        ('Comparison', None, 20),
        ('Correct?', None, 13),
        ('Run status', 'status', 14),
        ('Needs review', 'needs_review', 15),
        ('Model reason', 'reason', 64),
        ('Input path', 'input_crop', 48),
        ('Source image folder', 'source_image_folder', 28),
        ('Filename suffix', 'ground_truth_raw', 20),
        ('Label status', 'label_status', 22),
        ('Error detail', 'error', 60),
        ('Classified file', 'output_path', 48),
        ('Requested model', 'model_requested', 26),
        ('Returned model', 'model_returned', 28),
        ('Timestamp UTC', 'timestamp_utc', 29),
        ('Source image', 'source_image', 28),
        ('Box number', 'box_number', 15),
    ]

    def results_sheet(ws, items, name, title):
        prepare(ws, title,
            'both = ink + scratch. Correct/incorrect is evaluated only for successful predictions with valid filename labels.',
            len(result_columns))
        heading(ws, [c[0] for c in result_columns])
        for col, (_, _, width) in enumerate(result_columns, 1):
            ws.column_dimensions[get_column_letter(col)].width = width
        for index, row in enumerate(items, 5):
            ev = evaluation(row)
            for col, (_, key, _) in enumerate(result_columns, 1):
                value = (ev if col == 4 else (ev == 'correct' if ev in ('correct', 'incorrect') else None)) if key is None else row.get(key, '')
                put(ws, index, col, value)
            fill = palette['green'] if ev == 'correct' else palette['red'] if ev == 'incorrect' else palette['yellow']
            for col in (4, 5):
                ws.cell(index, col).fill = PatternFill('solid', fgColor=fill)
            if row.get('needs_review') is True:
                ws.cell(index, 7).fill = PatternFill('solid', fgColor=palette['yellow'])
            ws.row_dimensions[index].height = 45
        ws.freeze_panes = 'D5'
        table(ws, name, len(items), len(result_columns))

    results_sheet(results_ws, rows, 'CropResults', 'Classification results — all input crops')
    needs_attention = [r for r in rows if evaluation(r) != 'correct' or r.get('needs_review') is True]
    results_sheet(error_ws, needs_attention, 'CropErrors', 'Incorrect, unresolved, or flagged for review')

    prepare(summary_ws, 'Classification evaluation summary',
        'Ground truth comes from filename suffixes. Filenames/ground-truth labels are not part of the model request.', 3)
    heading(summary_ws, ['Metric', 'Value', 'Definition'])
    metrics = [
        ('Total crops', len(rows), 'Every image found in the selected input.'),
        ('Classified successfully', sum(r.get('status') == 'ok' for r in rows), 'Rows whose API classification completed successfully.'),
        ('Errors', sum(r.get('status') == 'error' for r in rows), 'API, response or file errors; excluded from accuracy.'),
        ('Pending', sum(r.get('status') == 'pending' for r in rows), 'Not yet classified; excluded from accuracy.'),
        ('Unknown filename label', sum(r.get('label_status') != 'valid' or r.get('ground_truth') not in recognized for r in rows), 'Ground truth cannot be read as an accepted suffix; excluded from accuracy.'),
        ('Evaluated crops', count, 'Successful predictions with valid ground truth and prediction labels.'),
        ('Correct', correct, 'Prediction exactly matches ground truth; both is a separate class.'),
        ('Incorrect', count - correct, 'Prediction and valid ground truth differ.'),
        ('Accuracy', accuracy if accuracy is not None else 'N/A', 'Correct / Evaluated crops. Errors, pending and unknown labels do not enter this denominator.'),
        ('Evaluation coverage', coverage if coverage is not None else 'N/A', 'Evaluated crops / Total crops. Report alongside accuracy, especially for partial runs.'),
        ('Needs review', sum(r.get('status') == 'ok' and r.get('needs_review') is True for r in rows), 'Model-generated review flag; not calibrated confidence.'),
        ('All images classified', bool(rows) and all(r.get('status') == 'ok' for r in rows), 'False means this is a partial run or some images failed.'),
        ('All images evaluated', bool(rows) and count == len(rows), 'True only when every input has a successful, evaluable prediction.'),
        ('Stop reason', summary.get('stop_reason', ''), 'Run state reported by the notebook.'),
        ('API attempts this run', summary.get('api_attempts_this_run', ''), 'Attempts in the latest invocation; cached results are not resent.'),
        ('Ground-truth mapping', '_ink / _scratch / _ink+scratch (or _both)', 'Suffix is read before the image extension; ink+scratch is normalized to both.'),
        ('Scope', 'Defect-type classification on real crops only', 'This report does not measure real/false rejection or Stage-1 detection quality.'),
    ]
    for index, values in enumerate(metrics, 5):
        for col, value in enumerate(values, 1):
            put(summary_ws, index, col, value)
        if values[0] in ('Accuracy', 'Evaluation coverage'):
            summary_ws.cell(index, 2).number_format = '0.00%'
            for col in (1, 2, 3):
                summary_ws.cell(index, col).fill = PatternFill('solid', fgColor=palette['pale'])
            summary_ws.cell(index, 2).font = Font(name='Calibri', size=14, bold=True, color=palette['navy'])
        summary_ws.row_dimensions[index].height = 32
    for col, width in [('A', 28), ('B', 44), ('C', 100)]:
        summary_ws.column_dimensions[col].width = width
    table(summary_ws, 'EvaluationSummary', len(metrics), 3)

    prepare(matrix_ws, 'Confusion matrix',
        'Rows = actual filename label; columns = predicted class. Only evaluated crops are included. both means ink + scratch.', len(labels) + 2)
    heading(matrix_ws, ['Actual / Predicted', *labels, 'Total'])
    for i, actual in enumerate(labels, 5):
        values = [actual, *[matrix[actual][pred] for pred in labels], sum(matrix[actual].values())]
        for col, value in enumerate(values, 1):
            put(matrix_ws, i, col, value)
        for j, pred in enumerate(labels, 2):
            matrix_ws.cell(i, j).fill = PatternFill('solid', fgColor=palette['green'] if actual == pred else (palette['red'] if matrix[actual][pred] else 'F4F6F8'))
            matrix_ws.cell(i, j).alignment = Alignment(horizontal='center', vertical='center')
        matrix_ws.row_dimensions[i].height = 32
    total_row = 5 + len(labels)
    totals = ['Total', *[sum(matrix[a][p] for a in labels) for p in labels], count]
    for col, value in enumerate(totals, 1):
        c = put(matrix_ws, total_row, col, value)
        c.fill = PatternFill('solid', fgColor=palette['pale'])
        c.font = Font(name='Calibri', bold=True, color=palette['navy'])
    matrix_ws.column_dimensions['A'].width = 27
    for i in range(2, len(labels) + 3):
        matrix_ws.column_dimensions[get_column_letter(i)].width = 18
    matrix_ws.print_area = f'A1:{get_column_letter(len(labels) + 2)}{total_row}'

    prepare(class_ws, 'Per-class performance',
        'Calculated on evaluated crops only. N/A means the denominator is zero. both is treated as a separate class.', 9)
    heading(class_ws, ['Class', 'Support (actual)', 'Predicted count', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'])
    for i, label in enumerate(labels, 5):
        tp = matrix[label][label]
        actual = sum(matrix[label].values())
        predicted = sum(matrix[a][label] for a in labels)
        fp, fn = predicted - tp, actual - tp
        values = [label, actual, predicted, tp, fp, fn,
                  tp / predicted if predicted else 'N/A',
                  tp / actual if actual else 'N/A',
                  2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 'N/A']
        for col, value in enumerate(values, 1):
            c = put(class_ws, i, col, value)
            if col >= 7:
                c.number_format = '0.00%'
        class_ws.row_dimensions[i].height = 30
    for i in range(1, 10):
        class_ws.column_dimensions[get_column_letter(i)].width = 20 if i in (2, 3) else 16
    table(class_ws, 'ClassMetrics', len(labels), 9)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out_path)
    return out_path
