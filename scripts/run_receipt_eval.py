"""Đánh giá phần kiểm tra chứng từ (src/receipt.py) trên bộ hóa đơn có nhãn thật/giả "Find it again" (ICDAR 2023).

Bộ dữ liệu (988 hóa đơn, gốc từ SROIE; 163 hóa đơn bị sửa nội dung bằng phần mềm chỉnh ảnh) tải từ
https://l3i-share.univ-lr.fr/2023Finditagain/findit2.zip và giải nén vào data/external/findit2 (không đưa vào git).

Với mỗi ảnh của tập kiểm tra: LLM đọc ảnh và chép thông tin (src.receipt.extract_receipt), code kiểm tra số học
(src.receipt.assess). So sánh ba cách gắn cờ "cần xem":
- so_hoc: code thấy số học trên chứng từ không khớp (dòng hàng, tạm tính + thuế, số lượng x đơn giá);
- thi_giac: LLM ghi nhận dấu hiệu chỉnh sửa nhìn thấy trên ảnh;
- ket_hop: một trong hai.
Kết quả ghi vào data/processed/llm_runs/receipt_findit_<model>.jsonl; chạy lại sẽ tiếp tục phần còn thiếu.

Chạy:  python scripts/run_receipt_eval.py run [--split test] [--limit 10]
       python scripts/run_receipt_eval.py summary [--split test]
"""
import argparse
import ast
import csv
import json
import sys
import time
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DATA = ROOT / 'data' / 'external' / 'findit2'
OUT = ROOT / 'data' / 'processed' / 'llm_runs'


def load_split(split: str) -> list[dict]:
    rows = []
    for r in csv.DictReader((DATA / f'{split}.txt').open(encoding='utf-8')):
        types = set()
        if r['forged'] == '1':
            try:
                ann = ast.literal_eval(r['forgery annotations'])
                types = {reg['region_attributes'].get('Entity type') for reg in ann['regions']
                         if reg['region_attributes'].get('Original area') == 'no'}
            except (ValueError, SyntaxError):
                pass
        rows.append({'image': r['image'], 'forged': r['forged'] == '1', 'types': sorted(t for t in types if t)})
    return rows


def run(split: str, model: str, limit: int | None):
    from src.llm import get_client
    from src.receipt import assess, extract_receipt

    rows = load_split(split)[:limit]
    path = OUT / f'receipt_findit_{model}.jsonl'
    done = set()
    if path.exists():
        done = {r['image'] for r in map(json.loads, filter(str.strip, path.read_text(encoding='utf-8').splitlines()))
                if 'error' not in r}                             # ảnh lỗi lần trước được đọc lại
    client = get_client('claude')
    todo = [r for r in rows if r['image'] not in done]
    print(f'{split}: {len(rows)} ảnh ({sum(r["forged"] for r in rows)} giả), còn {len(todo)}', flush=True)
    for k, r in enumerate(todo, 1):
        rec = {**r, 'split': split, 'model': model}
        try:
            read = extract_receipt((DATA / split / r['image']).read_bytes(), 'image/png', client=client, model=model)
            rec.update(fields=read['fields'], usage=read['usage'], latency_s=read['latency_s'], result=assess(read['fields']))
        except Exception as e:                                   # ghi nhận lỗi, không dừng cả thí nghiệm
            rec['error'] = f'{type(e).__name__}: {e}'[:300]
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        if k % 10 == 0 or k == len(todo):
            print(f'  {k}/{len(todo)}', flush=True)


def flags(rec: dict, result: dict | None = None) -> dict:
    """Cờ theo kết quả lưu lúc chạy (luật ban đầu) hoặc theo `result` chấm lại bằng luật hiện tại."""
    result = result or rec['result']
    checks = result['kiem_tra']
    arith = any(c['trang_thai'] == 'khong_dat' and c['ma'] in ('tong_dong_hang', 'tam_tinh_thue', 'don_gia') for c in checks)
    visual = bool(result['dau_hieu_chinh_sua'])
    return {'so_hoc': arith, 'thi_giac': visual, 'ket_hop': arith or visual}


def prf(pairs) -> dict:
    tp = sum(1 for y, p in pairs if y and p)
    fp = sum(1 for y, p in pairs if not y and p)
    fn = sum(1 for y, p in pairs if y and not p)
    tn = sum(1 for y, p in pairs if not y and not p)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'precision': round(prec, 3), 'recall': round(rec, 3),
            'f1': round(f1, 3), 'flag_rate': round((tp + fp) / max(1, tp + fp + fn + tn), 3)}


def summary(model: str, split: str):
    """Chấm lại các trường đã đọc bằng luật hiện tại của src.receipt (không gọi lại LLM); in kèm kết quả luật ban đầu."""
    from src.receipt import assess
    recs = [json.loads(l) for l in (OUT / f'receipt_findit_{model}.jsonl').read_text(encoding='utf-8').splitlines() if l]
    recs = [r for r in recs if r.get('split', 'test') == split]
    ok = [r for r in recs if 'result' in r]
    for r in ok:
        r['now'] = assess(r['fields'])
    print(f'[{split}] {len(recs)} ảnh, đọc được {len(ok)}, lỗi {len(recs) - len(ok)}; giả {sum(r["forged"] for r in ok)}')
    readable = sum(r['fields'].get('doc_duoc') == 'ro' for r in ok)
    has_total = sum(bool(r['fields'].get('tong_tien')) for r in ok)
    has_lines = sum(bool(r['fields'].get('dong_hang')) for r in ok)
    print(f'đọc rõ {readable}, có tổng tiền {has_total}, có dòng hàng {has_lines}')
    out = {'ban_dau': {}, 'hien_tai': {}}
    for ver, pick in (('ban_dau', lambda r: flags(r)), ('hien_tai', lambda r: flags(r, r['now']))):
        print(f'luật {ver}:')
        for name in ('so_hoc', 'thi_giac', 'ket_hop'):
            out[ver][name] = prf([(r['forged'], pick(r)[name]) for r in ok])
            print(' ', name, out[ver][name])
    print('\nTỷ lệ bắt được hóa đơn giả theo loại thông tin bị sửa (ket_hop / so_hoc / thi_giac):')
    for t in ('Total/payment', 'Product', 'Metadata', 'Company', 'Other'):
        sub = [r for r in ok if r['forged'] and t in r['types']]
        if sub:
            rates = [sum(flags(r, r['now'])[n] for r in sub) / len(sub) for n in ('ket_hop', 'so_hoc', 'thi_giac')]
            print(f'  {t:14s} n={len(sub):3d}  ' + '  '.join(f'{x:.0%}' for x in rates))
    tokens = [(r['usage'].get('prompt_tokens') or 0) + (r['usage'].get('completion_tokens') or 0) for r in ok]
    print(f'token trung bình {sum(tokens) / max(1, len(tokens)):.0f}, thời gian trung bình '
          f'{sum(r["latency_s"] for r in ok) / max(1, len(ok)):.1f} giây')
    (OUT / f'receipt_findit_{model}_{split}_summary.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')


# ================================================================== hóa đơn tiếng Việt: đo phần đọc
VN = ROOT / 'data' / 'external' / 'vn_receipts'
VN_DATASET = 'Tuan1704/vietnam_receipt_combined'     # phần hóa đơn tiếng Việt là ảnh DỰNG CHỮ từ nhãn, không phải ảnh chụp


def fetch_vn(n: int, seed: int = 7):
    """Lấy n hóa đơn ngẫu nhiên qua API xem trước của Hugging Face (không tải cả 1,6 GB)."""
    import random
    import urllib.request

    VN.mkdir(parents=True, exist_ok=True)
    gt_path = VN / 'gt.jsonl'
    have = {json.loads(l)['idx'] for l in gt_path.read_text(encoding='utf-8').splitlines()} if gt_path.exists() else set()
    for idx in sorted(random.Random(seed).sample(range(4077), n)):
        if idx in have:
            continue
        url = (f'https://datasets-server.huggingface.co/rows?dataset={VN_DATASET}&config=default&split=train'
               f'&offset={idx}&length=1')

        def get(u):
            for wait in (5, 15, 30, 60, 120):                 # API xem trước giới hạn tốc độ (429): chờ rồi thử lại
                try:
                    return urllib.request.urlopen(u, timeout=60).read()
                except urllib.error.HTTPError as e:
                    if e.code != 429:
                        raise
                    time.sleep(wait)
            raise RuntimeError('bị giới hạn tốc độ quá lâu')
        row = json.loads(get(url))['rows'][0]['row']
        img = get(row['image']['src'])
        time.sleep(2)
        (VN / f'{idx}.jpg').write_bytes(img)
        with gt_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps({'idx': idx, 'label': row['combined_data']}, ensure_ascii=False) + '\n')
    print('đã có', len(gt_path.read_text(encoding='utf-8').splitlines()), 'hóa đơn')


def _label(lab, *keys):
    """Lấy giá trị nhãn theo tên khóa (bộ dữ liệu dùng nhiều cách đặt tên khóa khác nhau)."""
    d = ast.literal_eval(lab) if isinstance(lab, str) else lab
    for k in keys:
        for name, v in d.items():
            if name.lower().startswith(k):
                return v
    return None


def run_vn(model: str):
    from src.llm import get_client
    from src.receipt import extract_receipt

    path = OUT / f'receipt_vn_{model}.jsonl'
    done = {json.loads(l)['idx'] for l in path.read_text(encoding='utf-8').splitlines()} if path.exists() else set()
    client = get_client('claude')
    for l in (VN / 'gt.jsonl').read_text(encoding='utf-8').splitlines():
        g = json.loads(l)
        if g['idx'] in done:
            continue
        rec = {'idx': g['idx'], 'label': g['label'], 'model': model}
        try:
            read = extract_receipt((VN / f'{g["idx"]}.jpg').read_bytes(), 'image/jpeg', client=client, model=model)
            rec.update(fields=read['fields'], usage=read['usage'], latency_s=read['latency_s'])
        except Exception as e:
            rec['error'] = f'{type(e).__name__}: {e}'[:300]
        with path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def summary_vn(model: str):
    from src.receipt import parse_amount, parse_date, seller_similarity

    recs = [json.loads(l) for l in (OUT / f'receipt_vn_{model}.jsonl').read_text(encoding='utf-8').splitlines() if l]
    ok = [r for r in recs if 'fields' in r]
    res = {'ten_cua_hang': [], 'ngay': [], 'tong_tien': []}
    rows = []
    for r in ok:
        f, lab = r['fields'], r['label']
        store = _label(lab, 'tên cửa hàng', 'tên siêu thị', 'cửa hàng')
        day = _label(lab, 'ngày')
        total = _label(lab, 'tổng tiền thanh toán', 'tổng thanh toán', 'tổng cộng', 'tổng tiền')
        row = {'idx': r['idx']}
        if store:
            row['ten_cua_hang'] = seller_similarity(store, f['nguoi_ban']) >= 0.5
        if day and parse_date(day):
            row['ngay'] = parse_date(day) == parse_date(f['ngay'])
        if total and parse_amount(total) is not None:
            row['tong_tien'] = parse_amount(total) == parse_amount(f['tong_tien'])
        for k in res:
            if k in row:
                res[k].append(row[k])
        rows.append({**row, 'label_store': store, 'read_store': f['nguoi_ban'], 'label_date': day, 'read_date': f['ngay'],
                     'label_total': total, 'read_total': f['tong_tien']})
    print(f'{len(recs)} hóa đơn, đọc được {len(ok)}')
    for k, v in res.items():
        print(f'  {k:13s} khớp nhãn {sum(v)}/{len(v)} = {sum(v) / max(1, len(v)):.0%}')
    (OUT / f'receipt_vn_{model}_compare.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['run', 'summary', 'fetch-vn', 'run-vn', 'summary-vn'])
    ap.add_argument('--split', default='test')
    ap.add_argument('--model', default='claude-sonnet-5-5')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--n', type=int, default=60)
    a = ap.parse_args()
    {'run': lambda: run(a.split, a.model, a.limit), 'summary': lambda: summary(a.model, a.split),
     'fetch-vn': lambda: fetch_vn(a.n), 'run-vn': lambda: run_vn(a.model), 'summary-vn': lambda: summary_vn(a.model)}[a.cmd]()
