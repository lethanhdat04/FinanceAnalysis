"""Tạo phiếu chấm mù so sánh agent điều tra với giải thích một bước: data/labeling/agent_rating.xlsx.

Chọn 20 hồ sơ thật theo 7 loại cảnh báo, chạy cả hai cách trên máy chủ đang triển khai (đúng đường đi của ứng dụng,
Claude Sonnet 5.5), rồi xáo thứ tự A/B cho từng hồ sơ. Khóa giải mã lưu riêng ở agent_rating_key.csv; người chấm chỉ
nhận file xlsx. Kết quả giải thích và điều tra được lưu trên máy chủ nên xem lại được trong ứng dụng.

Hai phương án được trình bày cùng một khuôn (tóm tắt, các ý, việc cần kiểm tra); mã giao dịch làm bằng chứng của agent
không được in riêng, để người chấm không nhận ra phương án nào là agent.

Chạy:  THESIS_URL=https://... THESIS_AUTH=user:pass python scripts/make_agent_rating.py [--force]
"""
import argparse
import os
import sys
import time
from pathlib import Path
from urllib.parse import quote

import httpx
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'labeling' / 'agent_rating.xlsx'
KEY = ROOT / 'data' / 'labeling' / 'agent_rating_key.csv'
SEED = 2026
HIGH = 'Cảnh báo cao'
# loại cảnh báo, bộ lọc của /api/cases, số hồ sơ, hồ sơ demo đưa vào trước (đã có giải thích sẵn)
STRATA = [
    ('Chia nhỏ giao dịch (R04)', {'rule': 'R04', 'kind': 'giao_dich'}, 4, ['T|202608-009044', 'T|202608-017161']),
    ('Mua dồn trong ngày', {'kind': 'cum_mua_don'}, 4, ['B|13100|Baudendistel|D|2026-08-06']),
    ('Vượt ngân sách (R05)', {'rule': 'R05', 'kind': 'giao_dich'}, 3, ['T|202507-009051']),
    ('Thiếu chứng từ, mô tả chung chung (R01)', {'rule': 'R01', 'kind': 'giao_dich'}, 3, []),
    ('Trùng hóa đơn (R03)', {'rule': 'R03', 'kind': 'giao_dich'}, 2, []),
    ('Nhà cung cấp chưa duyệt (R07)', {'rule': 'R07', 'kind': 'giao_dich'}, 2, []),
    ('Bất thường theo mô hình', {'kind': 'giao_dich', 'level': 'Cần review'}, 2, []),
]


def client() -> httpx.Client:
    url, auth = os.environ.get('THESIS_URL'), os.environ.get('THESIS_AUTH')
    if not url or not auth:
        sys.exit('Cần THESIS_URL và THESIS_AUTH (user:pass) của máy chủ ứng dụng')
    user, pw = auth.split(':', 1)
    return httpx.Client(base_url=url.rstrip('/'), auth=(user, pw), timeout=200)


def pick(c: httpx.Client, rng) -> list[tuple[str, str]]:
    chosen, seen = [], set()
    for label, flt, n, fixed in STRATA:
        got = [cid for cid in fixed][:n]
        # lấy ngẫu nhiên vài trang trên TOÀN BỘ danh sách (danh sách sắp theo ngày mới nhất, trang đầu toàn tháng gần nhất)
        total = c.get('/api/cases', params={**flt, 'size': 1}).json()['total']
        pages = max(1, -(-total // 200))
        items = []
        for page in sorted({int(x) for x in rng.integers(1, pages + 1, size=min(4, pages))}):
            items += c.get('/api/cases', params={**flt, 'size': 200, 'page': page}).json()['items']
        if label == 'Bất thường theo mô hình':
            items = [x for x in items if x['has_anomaly'] and not x['rules']]
        elif label != 'Mua dồn trong ngày':
            # loại chính phải có trong hồ sơ, và tránh hồ sơ đã thuộc loại khác
            items = [x for x in items if flt['rule'] in x['rules']]
        pool = [x['id'] for x in items if x['id'] not in seen and x['id'] not in got]
        k = min(n - len(got), len(pool))
        extra = list(rng.choice(pool, size=k, replace=False)) if k > 0 else []
        for cid in got + extra:
            seen.add(cid)
            chosen.append((label, str(cid)))
    return chosen


def run_case(c: httpx.Client, cid: str) -> dict:
    path = '/api/cases/' + quote(cid, safe='')
    r = c.post(path + '/explain', json={'user': 'ke_toan_1', 'force': False})
    r.raise_for_status()
    d = c.get(path + '/detail', params={'role': 'ke_toan'}).json()
    if not any(e['kind'] == 'dieu_tra' for e in d['explanations']):
        job = c.post(path + '/investigate', json={'user': 'ke_toan_1', 'role': 'ke_toan'}).json()['job_id']
        t0 = time.time()
        while time.time() - t0 < 600:
            time.sleep(8)
            st = c.get(f'/api/jobs/{job}')
            if st.status_code != 200 or st.json()['status'] != 'dang_chay':
                break
        d = c.get(path + '/detail', params={'role': 'ke_toan'}).json()
    return d


def latest(d: dict, kind: str):
    xs = [e for e in d['explanations'] if e['kind'] == kind]
    return max(xs, key=lambda e: e['created_at']) if xs else None


def case_text(d: dict) -> str:
    c = d['case']
    lines = [f"{c['title']}", f"Mức: {c['level']} | Ngày: {c['tx_date']} | Tổng tiền: {c['total_amount']:,.2f} USD | "
             f"{c['n_txn']} giao dịch | Đơn vị: {c['agency']}"]
    hits = {}
    for t in d['transactions']:
        for h in t.get('rule_hits', []):
            hits.setdefault(h['rule_id'], f"{h['rule_id']} {h.get('rule_name', '')}: {h.get('message', '')}")
    lines += ['- ' + v for v in hits.values()]
    an = (d.get('analysis') or {}).get('anomaly') or {}
    reasons = [r if isinstance(r, str) else r.get('text', str(r)) for r in (an.get('reasons') or [])][:3]
    if an.get('flag') and reasons:
        lines.append('- Mô hình bất thường: ' + '; '.join(reasons))
    burst = an.get('burst_day')
    if burst:
        lines.append('- Mua dồn trong ngày: ' + (burst.get('description', '') if isinstance(burst, dict) else str(burst)))
    return '\n'.join(lines)


def single_text(e: dict) -> str:
    x = e['explanation']
    return (x['summary'] + '\n' + '\n'.join('- ' + r['text'] for r in x['reasons'])
            + '\nCần kiểm tra:\n' + '\n'.join('- ' + i for i in x['items_to_verify']))


def agent_text(e: dict) -> str:
    rep = e['report']
    return (rep['summary'] + '\n'
            + '\n'.join(f"- {f['text']}" for f in rep['findings'])
            + '\nCần kiểm tra:\n' + '\n'.join('- ' + i for i in rep['items_to_verify']))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--force', action='store_true', help='ghi đè phiếu đã có')
    a = ap.parse_args()
    if OUT.exists() and not a.force:
        sys.exit(f'{OUT} đã tồn tại; dùng --force để tạo lại (phiếu cũ sẽ mất nếu đã có điểm).')
    rng = np.random.default_rng(SEED)
    c = client()
    chosen = pick(c, rng)
    print(f'{len(chosen)} hồ sơ', flush=True)
    sheet, key = [], []
    for i, (label, cid) in enumerate(chosen, 1):
        d = run_case(c, cid)
        e1, e2 = latest(d, 'giai_thich'), latest(d, 'dieu_tra')
        if not e1 or not e2:
            print(f'  {cid}: thiếu kết quả, bỏ qua', flush=True)
            continue
        flip = bool(rng.integers(2))
        A, B = (agent_text(e2), single_text(e1)) if flip else (single_text(e1), agent_text(e2))
        key.append({'stt': len(sheet) + 1, 'case_id': cid, 'A_la': 'agent' if flip else 'mot_buoc',
                    'model_agent': e2.get('model'), 'model_mot_buoc': e1.get('model')})
        sheet.append({'STT': len(sheet) + 1, 'Loại cảnh báo': label, 'Hồ sơ (do hệ thống tính)': case_text(d),
                      'Phương án A': A, 'Phương án B': B,
                      'A – đúng với hồ sơ (1-5)': None, 'A – hữu ích (1-5)': None,
                      'B – đúng với hồ sơ (1-5)': None, 'B – hữu ích (1-5)': None,
                      'Chọn A hay B': None, 'Nhận xét': None})
        print(f'  {i}/{len(chosen)} {cid}', flush=True)
    pd.DataFrame(sheet).to_excel(OUT, index=False, sheet_name='Chấm điểm')
    pd.DataFrame(key).to_csv(KEY, index=False, encoding='utf-8')
    style(OUT, len(sheet))
    print('Đã tạo', OUT, '| khóa giải mã:', KEY)


def style(path: Path, n: int):
    wb = load_workbook(path)
    ws = wb['Chấm điểm']
    head, inp = PatternFill('solid', fgColor='DCE6F2'), PatternFill('solid', fgColor='FFF7E0')
    for cell in ws[1]:
        cell.font, cell.fill = Font(bold=True), head
        cell.alignment = Alignment(wrap_text=True, vertical='center')
    for col, w in zip('ABCDEFGHIJK', [5, 18, 45, 70, 70, 11, 11, 11, 11, 10, 30]):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')
        for cell in row[5:]:
            cell.fill = inp
    score = DataValidation(type='whole', operator='between', formula1='1', formula2='5', allow_blank=True)
    pick_ab = DataValidation(type='list', formula1='"A,B,Ngang nhau"', allow_blank=True)
    ws.add_data_validation(score)
    ws.add_data_validation(pick_ab)
    score.add(f'F2:I{n + 1}')
    pick_ab.add(f'J2:J{n + 1}')
    ws.freeze_panes = 'D2'
    g = wb.create_sheet('Hướng dẫn', 0)
    for text, bold in [
            ('Phiếu chấm hồ sơ giải thích của AI', True), ('', False),
            (f'Có {n} hồ sơ thật. Mỗi hồ sơ có hai phương án do hai cách khác nhau tạo ra; thứ tự A/B đã được xáo ngẫu nhiên.', False),
            ('Cột "Hồ sơ" là phần hệ thống tính bằng code (quy tắc vi phạm, số tiền, mô hình), dùng để đối chiếu.', False), ('', False),
            ('Đúng với hồ sơ (1-5): các ý, số liệu, mã giao dịch có khớp với hồ sơ không; có suy diễn sai hay bịa không.', False),
            ('   1 = có sai nghiêm trọng, 3 = có lỗi nhỏ, 5 = hoàn toàn đúng.', False),
            ('Hữu ích (1-5): nếu là kế toán, phương án này giúp quyết định xử lý hồ sơ tới đâu (lý do rõ, việc cần kiểm tra cụ thể).', False),
            ('   1 = không giúp gì, 3 = giúp một phần, 5 = đủ để ra quyết định hoặc biết chính xác cần yêu cầu gì.', False),
            ('Chọn A hay B: phương án anh/chị muốn dùng hơn (hoặc "Ngang nhau").', False),
            ('Nhận xét: ghi ngắn lỗi sai hoặc điểm nổi bật nếu có.', False), ('', False),
            ('Xin chấm độc lập, không trao đổi kết quả với người chấm khác. Cảm ơn anh/chị.', False)]:
        g.append([text])
        g.cell(row=g.max_row, column=1).font = Font(bold=bold, size=13 if bold else 11)
    g.column_dimensions['A'].width = 120
    wb.save(path)


if __name__ == '__main__':
    main()
