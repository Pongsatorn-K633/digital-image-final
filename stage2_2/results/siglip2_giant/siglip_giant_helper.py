"""SigLIP 2 Giant crop classification. Ground truth is used only for reporting."""
import csv, hashlib, io, json, math, re, shutil, stat, time, zipfile
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
LABELS = ('ink', 'scratch', 'both')
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}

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

def result_for(record, out):
    p = Path(out) / 'records' / (record['record_id'] + '.json')
    return json.loads(p.read_text()) if p.exists() else None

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



FIELDS = ['relative_crop', 'ground_truth', 'predicted_class', 'evaluation_status',
          'is_correct', 'reason', 'status', 'needs_review',
          'ink_score', 'scratch_score', 'both_score',
          'ink_cosine', 'scratch_cosine', 'both_cosine', 'cosine_margin',
          'matched_prompt', 'inference_seconds', 'input_crop', 'source_image',
          'box_number', 'source_image_folder', 'ground_truth_raw', 'label_status',
          'output_path', 'error', 'input_sha256', 'width', 'height',
          'model_requested', 'model_returned', 'timestamp_utc']


def load_rgb(data):
    from PIL import Image, ImageOps
    with Image.open(io.BytesIO(data)) as image:
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Multi-frame image is unsupported; export a single crop.')
        image = ImageOps.exif_transpose(image).convert('RGBA')
        background = Image.new('RGBA', image.size, (255, 255, 255, 255))
        # Fresh pixels remove filenames, EXIF, comments, and other image metadata.
        return Image.alpha_composite(background, image).convert('RGB')


def prepare_run(manifest, config, base_dir):
    import importlib.metadata
    if set(config['class_prompts']) != set(LABELS):
        raise ValueError('CLASS_PROMPTS must have exactly ink, scratch, both.')
    for label in LABELS:
        prompts = config['class_prompts'][label]
        if not isinstance(prompts, list) or not prompts or any(not isinstance(x, str) or not x.strip() for x in prompts):
            raise ValueError(f'Provide a nonempty list of descriptions for {label}.')
    if config['dtype'] not in ('float16', 'float32'):
        raise ValueError('DTYPE must be float16 (T4 default) or float32.')
    if not 0 <= config['review_cosine_margin'] <= 2:
        raise ValueError('REVIEW_COSINE_MARGIN must be between 0 and 2.')
    identity = dict(config)
    identity.pop('max_new_images', None)
    identity.update(source_sha256=manifest['source_sha256'],
                    algorithm='normalized-mean-text-prototypes-v1',
                    workflow_version=1,
                    preprocess='official-384-square-exif-rgb-white-alpha',
                    package_versions={k: importlib.metadata.version(k) for k in ('torch','transformers','Pillow')})
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    out = Path(base_dir) / key
    out.mkdir(parents=True, exist_ok=True)
    for folder in ('records', *LABELS):
        (out / folder).mkdir(exist_ok=True)
    write_json(out / 'config.json', identity)
    write_json(out / 'input_manifest.json', manifest)
    return out


def make_classifier(model, processor, class_prompts, device, dtype, review_margin):
    """Cache text features once. This closure accepts only PIL pixels, never labels."""
    import torch
    import torch.nn.functional as F
    model.eval()
    texts = [p for label in LABELS for p in class_prompts[label]]
    max_length = int(model.config.text_config.max_position_embeddings)
    lengths = [len(x) for x in processor.tokenizer(texts, padding=False, truncation=False)['input_ids']]
    if max(lengths) > max_length:
        raise ValueError(f'A class description has {max(lengths)} tokens; limit is {max_length}. Shorten it; no silent truncation.')
    vectors = []
    with torch.inference_mode():
        # One text at a time to keep memory use small even if prompts are extended.
        for text in texts:
            tokens = processor.tokenizer([text], padding='max_length', max_length=max_length,
                                         truncation=False, return_tensors='pt')
            vector = model.get_text_features(input_ids=tokens['input_ids'].to(device)).float()
            if not torch.isfinite(vector).all():
                raise FloatingPointError('Non-finite text features. Try DTYPE="float32" in a fresh run.')
            vectors.append(F.normalize(vector, dim=-1))
        text_vectors = torch.cat(vectors, dim=0)
        prototypes, ranges = [], []
        start = 0
        for label in LABELS:
            end = start + len(class_prompts[label])
            prototypes.append(F.normalize(text_vectors[start:end].mean(dim=0), dim=-1))
            ranges.append((start, end))
            start = end
        prototypes = torch.stack(prototypes)
        scale = model.logit_scale.detach().float().exp()
        bias = model.logit_bias.detach().float()
        if not torch.isfinite(scale).all() or not torch.isfinite(bias).all():
            raise FloatingPointError('Non-finite SigLIP logit scale/bias.')

    def classify(image):
        inputs = processor.image_processor(images=image, return_tensors='pt')
        pixels = inputs['pixel_values'].to(device=device, dtype=dtype)
        with torch.inference_mode():
            visual = model.get_image_features(pixel_values=pixels).float()
            if not torch.isfinite(visual).all():
                raise FloatingPointError('Non-finite image features. Try DTYPE="float32"; this image was not classified.')
            visual = F.normalize(visual, dim=-1)
            cosines = (visual @ prototypes.T)[0]
            logits = cosines * scale + bias
            if not torch.isfinite(logits).all():
                raise FloatingPointError('Non-finite classification logits.')
            scores = logits.sigmoid()
            # Do not argmax rounded sigmoid scores: saturation can create false ties.
            ranked = torch.argsort(cosines, descending=True, stable=True)
            winner, runnerup = ranked[:2].tolist()
            margin = float(cosines[winner] - cosines[runnerup])
            start, end = ranges[winner]
            local_best = int((visual @ text_vectors[start:end].T)[0].argmax())
        label = LABELS[winner]
        return dict(predicted_class=label, needs_review=margin < review_margin,
                    cosine_margin=margin, matched_prompt=class_prompts[label][local_best],
                    reason=f'Highest image-text cosine similarity: {label}; top-two gap={margin:.6f}. Algorithmic score comparison, not a visual explanation.',
                    **{f'{c}_score': float(scores[i]) for i,c in enumerate(LABELS)},
                    **{f'{c}_cosine': float(cosines[i]) for i,c in enumerate(LABELS)})
    return classify, {'text_token_lengths': lengths, 'text_max_length': max_length,
                      'prompts_per_class': {c: len(class_prompts[c]) for c in LABELS},
                      'logit_scale_exp': float(scale), 'logit_bias': float(bias)}


def export_reports(manifest, out, stop_reason='ready', attempted=0):
    out = Path(out)
    rows = []
    for record in manifest['records']:
        row = result_for(record, out) or dict(record, status='pending', predicted_class='', error='')
        if row['status'] == 'ok':
            output = out / row['output_path']
            if not output.is_file() or sha_file(output) != row['input_sha256']:
                raise RuntimeError('Cached output missing/changed. Restore it or remove its corresponding records/*.json entry before retrying.')
        rows.append(evaluate_row(row))
    for filename, subset in [('results.csv',rows), ('incorrect.csv',[r for r in rows if r['is_correct'] is False]),
                              ('errors.csv',[r for r in rows if r['status']=='error']),
                              ('pending.csv',[r for r in rows if r['status']=='pending'])]:
        with (out / filename).open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=FIELDS,extrasaction='ignore')
            writer.writeheader();writer.writerows(subset)
    evaluated=[r for r in rows if r['is_correct'] is not None]
    correct=sum(r['is_correct'] is True for r in evaluated)
    cm={a:{p:0 for p in LABELS} for a in LABELS}
    for r in evaluated: cm[r['ground_truth']][r['predicted_class']]+=1
    f1s=[]; recalls=[]
    for c in LABELS:
        tp=cm[c][c];actual=sum(cm[c].values());pred=sum(cm[a][c] for a in LABELS)
        f1s.append(2*tp/(actual+pred) if actual+pred else 0.0)
        if actual:recalls.append(tp/actual)
    summary=dict(total_crops=len(rows),classified=sum(r['status']=='ok' for r in rows),
        errors=sum(r['status']=='error' for r in rows),pending=sum(r['status']=='pending' for r in rows),
        unlabeled_count=sum(r['label_status']!='valid' for r in rows),
        evaluated_count=len(evaluated),correct_count=correct,incorrect_count=len(evaluated)-correct,
        accuracy=correct/len(evaluated) if evaluated else None,
        macro_f1=sum(f1s)/3 if evaluated else None,
        balanced_accuracy=sum(recalls)/len(recalls) if recalls else None,
        coverage=len(evaluated)/len(rows) if rows else None,
        all_images_classified=bool(rows) and all(r['status']=='ok' for r in rows),
        all_images_evaluated=bool(rows) and len(evaluated)==len(rows),
        class_counts={c:sum(r.get('predicted_class')==c and r['status']=='ok' for r in rows) for c in LABELS},
        needs_review=sum(r.get('needs_review') is True and r['status']=='ok' for r in rows),
        stop_reason=stop_reason,inference_attempts_this_run=attempted,
        total_saved_inference_seconds=sum(r.get('inference_seconds',0) for r in rows if r['status']=='ok'),
        ground_truth_source='Filename suffix: _ink / _scratch / _ink+scratch / _both',
        accuracy_definition='Exact matches / successful predictions with recognized filename ground truth.',
        macro_f1_definition='Arithmetic mean over ink/scratch/both; undefined per-class F1 contributes zero; no evaluated rows -> null.',
        score_warning='Sigmoid image-text matching scores are not calibrated class probabilities; they need not sum to 1.')
    write_json(out/'summary.json',summary)
    write_evaluation_excel(rows,summary,out/'classification_evaluation.xlsx',labels=LABELS)
    (out/'README.txt').write_text(
        'SigLIP 2 Giant: zero-shot classification of existing crops into ink, scratch, both.\n'
        'No training or anomaly segmentation. Filenames/labels are used for local evaluation only.\n'
        'Predictions use normalized average text embeddings per class and image-text similarity.\n'
        'Original images are copied unchanged; the model uses RGB pixels with official 384x384 preprocessing.\n'
        'Sigmoid scores are not calibrated probabilities. needs_review is only a cosine-margin heuristic.\n'
        'reason is an algorithmic score explanation; SigLIP does not generate visual explanations.\n'
        'Accuracy excludes errors, pending, and unknown labels. Check coverage before reporting results.\n'
        'Both is an exact third class; both->ink or both->scratch is incorrect.\n'
        'Use tune for prompt choices; evaluate a separate test set after fixing prompts.\n'
        'Files support resuming while this Colab runtime retains them. Download before deleting runtime.\n'
        'config.json records the model revision, descriptions, precision, package versions and input checksum.\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))
    return summary


def run(manifest, config, out, classify):
    import torch
    from tqdm.auto import tqdm
    out=Path(out)
    source=Path(manifest['source_path'])
    if source.is_file() and sha_file(source)!=manifest['source_sha256']:
        raise ValueError('Input ZIP changed after Cell 3. Rerun Cells 3–5 to create the correct run.')
    cap=config.get('max_new_images')
    if cap is not None and (type(cap) is not int or cap<1):
        raise ValueError('MAX_NEW_IMAGES must be None or a positive integer.')
    pending=[r for r in manifest['records'] if (result_for(r,out) or {}).get('status')!='ok']
    selected=pending[:cap] if cap else pending
    print(f'Total crops: {manifest["input_count"]}; this run: {len(selected)} pending crops. No API delay.')
    attempted=0;stop='finished_selected_images'
    try:
        for record in tqdm(selected,desc='SigLIP 2 Giant',unit='image'):
            row=dict(record,status='error',predicted_class='',error='',output_path='',
                     model_requested=config['model_id'],model_returned=config['model_revision'],
                     timestamp_utc=datetime.now(timezone.utc).isoformat())
            try:
                data=read_crop(record);image=load_rgb(data)
                row.update(input_sha256=hashlib.sha256(data).hexdigest(),width=image.width,height=image.height)
            except Exception as exc:
                row['error']=f'{type(exc).__name__}: {exc}'[:2000]
                write_json(out/'records'/(record['record_id']+'.json'),evaluate_row(row))
                continue
            attempted+=1
            try:
                start=time.perf_counter()
                prediction=classify(image)
                if prediction.get('predicted_class') not in LABELS:
                    raise ValueError('Invalid class returned by classifier.')
                if any(isinstance(v,float) and not math.isfinite(v) for v in prediction.values()):
                    raise FloatingPointError('Non-finite prediction; no class assigned.')
                row.update(prediction,inference_seconds=time.perf_counter()-start)
                relative=PurePosixPath(row['predicted_class'])/record['relative_crop']
                destination=out.joinpath(*relative.parts);destination.parent.mkdir(parents=True,exist_ok=True)
                destination.write_bytes(data)
                row.update(status='ok',output_path=str(relative))
            except Exception as exc:
                row.update(status='error',predicted_class='',output_path='',error=f'{type(exc).__name__}: {exc}'[:2000])
                if isinstance(exc,torch.cuda.OutOfMemoryError):
                    stop='cuda_out_of_memory';torch.cuda.empty_cache()
                else:stop='inference_error'
                print(f'Stopped: {stop}: {row["error"]}')
            finally:
                image.close()
            write_json(out/'records'/(record['record_id']+'.json'),evaluate_row(row))
            if row['status']!='ok':break
    except KeyboardInterrupt:
        stop='interrupted'
        print('Interrupted. Saved successes will be skipped on rerun; run Cell 6 for partial results.')
    finally:
        summary=export_reports(manifest,out,stop,attempted)
    return summary


"""Excel report for image-only SigLIP 2 Giant predictions evaluated against filename labels.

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

    class_metrics = {}
    for label in labels:
        tp = matrix[label][label]
        actual = sum(matrix[label].values())
        predicted = sum(matrix[a][label] for a in labels)
        fp, fn = predicted - tp, actual - tp
        denominator = 2 * tp + fp + fn
        class_metrics[label] = dict(tp=tp, actual=actual, predicted=predicted, fp=fp, fn=fn,
            precision=tp / predicted if predicted else None,
            recall=tp / actual if actual else None,
            f1=2 * tp / denominator if denominator else (0.0 if count else None))
    macro_f1 = sum(m['f1'] for m in class_metrics.values()) / len(labels) if count else None
    recalls = [m['recall'] for m in class_metrics.values() if m['recall'] is not None]
    balanced_accuracy = sum(recalls) / len(recalls) if recalls else None

    wb = Workbook()
    results_ws = wb.active
    results_ws.title = 'Results'
    summary_ws = wb.create_sheet('Summary')
    matrix_ws = wb.create_sheet('Confusion_Matrix')
    class_ws = wb.create_sheet('Per_Class')
    error_ws = wb.create_sheet('Errors')
    wb.properties.title = 'SigLIP 2 Giant crop classification and filename ground-truth comparison'
    wb.properties.subject = 'ink / scratch / both classification evaluation'
    wb.properties.creator = 'SigLIP 2 Giant crop classification notebook'
    wb.active = 1

    result_columns = [
        ('Crop file', 'relative_crop', 38),
        ('Ground truth', 'ground_truth', 16),
        ('Prediction', 'predicted_class', 16),
        ('Comparison', None, 20),
        ('Correct?', None, 13),
        ('Run status', 'status', 14),
        ('Needs review', 'needs_review', 15),
        ('Score explanation', 'reason', 64),
        ('Input path', 'input_crop', 48),
        ('Source image folder', 'source_image_folder', 28),
        ('Filename suffix', 'ground_truth_raw', 20),
        ('Label status', 'label_status', 22),
        ('Error detail', 'error', 60),
        ('Classified file', 'output_path', 48),
        ('Requested model', 'model_requested', 26),
        ('Model revision', 'model_returned', 28),
        ('Timestamp UTC', 'timestamp_utc', 29),
        ('Source image', 'source_image', 28),
        ('Box number', 'box_number', 15),
        ('Ink sigmoid score', 'ink_score', 22),
        ('Scratch sigmoid score', 'scratch_score', 22),
        ('Both sigmoid score', 'both_score', 22),
        ('Ink cosine', 'ink_cosine', 18),
        ('Scratch cosine', 'scratch_cosine', 18),
        ('Both cosine', 'both_cosine', 18),
        ('Cosine margin', 'cosine_margin', 20),
        ('Inference seconds', 'inference_seconds', 20),
        ('Matched prompt', 'matched_prompt', 72),
    ]

    def results_sheet(ws, items, name, title):
        prepare(ws, title,
            'both = ink + scratch. Sigmoid scores are uncalibrated image-text scores, not accuracy probabilities. Score explanation is computed, not generated by an LLM.',
            len(result_columns))
        heading(ws, [c[0] for c in result_columns])
        for col, (_, _, width) in enumerate(result_columns, 1):
            ws.column_dimensions[get_column_letter(col)].width = width
        for index, row in enumerate(items, 5):
            ev = evaluation(row)
            for col, (_, key, _) in enumerate(result_columns, 1):
                value = (ev if col == 4 else (ev == 'correct' if ev in ('correct', 'incorrect') else None)) if key is None else row.get(key, '')
                cell = put(ws, index, col, value)
                if key in ('ink_score', 'scratch_score', 'both_score'):
                    cell.number_format = '0.000000E+00'
                elif key in ('ink_cosine', 'scratch_cosine', 'both_cosine', 'cosine_margin'):
                    cell.number_format = '0.000000'
                elif key == 'inference_seconds':
                    cell.number_format = '0.000'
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
        ('Classified successfully', sum(r.get('status') == 'ok' for r in rows), 'Rows whose local inference completed successfully.'),
        ('Errors', sum(r.get('status') == 'error' for r in rows), 'Inference or file errors; excluded from accuracy.'),
        ('Pending', sum(r.get('status') == 'pending' for r in rows), 'Not yet classified; excluded from accuracy.'),
        ('Unknown filename label', sum(r.get('label_status') != 'valid' or r.get('ground_truth') not in recognized for r in rows), 'Ground truth cannot be read as an accepted suffix; excluded from accuracy.'),
        ('Evaluated crops', count, 'Successful predictions with valid ground truth and prediction labels.'),
        ('Correct', correct, 'Prediction exactly matches ground truth; both is a separate class.'),
        ('Incorrect', count - correct, 'Prediction and valid ground truth differ.'),
        ('Accuracy', accuracy if accuracy is not None else 'N/A', 'Correct / Evaluated crops. Errors, pending and unknown labels do not enter this denominator.'),
        ('Macro-F1 (all 3 classes)', macro_f1 if macro_f1 is not None else 'N/A', 'Mean F1 over ink, scratch and both. A class with zero F1 denominator contributes 0; N/A when no crops are evaluated.'),
        ('Balanced accuracy', balanced_accuracy if balanced_accuracy is not None else 'N/A', 'Mean recall over classes with at least one evaluated ground-truth example.'),
        ('Evaluation coverage', coverage if coverage is not None else 'N/A', 'Evaluated crops / Total crops. Report alongside accuracy, especially for partial runs.'),
        ('Needs review', sum(r.get('status') == 'ok' and r.get('needs_review') is True for r in rows), 'Heuristic flag based on the gap between the top two cosine scores; not calibrated confidence.'),
        ('All images classified', bool(rows) and all(r.get('status') == 'ok' for r in rows), 'False means this is a partial run or some images failed.'),
        ('All images evaluated', bool(rows) and count == len(rows), 'True only when every input has a successful, evaluable prediction.'),
        ('Stop reason', summary.get('stop_reason', ''), 'Run state reported by the notebook.'),
        ('Inference attempts this run', summary.get('inference_attempts_this_run', ''), 'Inference attempts in the latest invocation; cached successes are reused.'),
        ('Review cosine margin', summary.get('review_cosine_margin', 'See config.json'), 'Configured heuristic gap threshold. It does not change the predicted class or accuracy denominator.'),
        ('Score interpretation', 'Image-text matching, not calibrated probabilities', 'Sigmoid scores need not sum to 1. Predicted class is selected from class matching scores; ground truth is used only after inference.'),
        ('Ground-truth mapping', '_ink / _scratch / _ink+scratch (or _both)', 'Suffix is read before the image extension; ink+scratch is normalized to both.'),
        ('Scope', 'Defect-type classification on real crops only', 'This report does not measure real/false rejection or Stage-1 detection quality.'),
    ]
    for index, values in enumerate(metrics, 5):
        for col, value in enumerate(values, 1):
            put(summary_ws, index, col, value)
        if values[0] in ('Accuracy', 'Macro-F1 (all 3 classes)', 'Balanced accuracy', 'Evaluation coverage'):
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
        'Evaluated crops only. Precision/recall are N/A for zero denominators. F1 is 0 for an absent class when other crops are evaluated; N/A for an empty evaluation.', 9)
    heading(class_ws, ['Class', 'Support (actual)', 'Predicted count', 'TP', 'FP', 'FN', 'Precision', 'Recall', 'F1'])
    for i, label in enumerate(labels, 5):
        m = class_metrics[label]
        values = [label, m['actual'], m['predicted'], m['tp'], m['fp'], m['fn'],
                  m['precision'] if m['precision'] is not None else 'N/A',
                  m['recall'] if m['recall'] is not None else 'N/A',
                  m['f1'] if m['f1'] is not None else 'N/A']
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
