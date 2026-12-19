"""Gợi ý nhãn nhóm chi phí cho bộ 300 giao dịch Amazon (data/labeling/amazon_eval_set.xlsx) để người duyệt lại.

Claude đọc mô tả mặt hàng và chọn một nhóm trong danh sách thả xuống của file, kèm độ chắc chắn và lý do ngắn. Gợi ý
được ghi vào ba cột mới (Gợi ý AI, Độ chắc AI, Lý do AI) và điền sẵn vào "Nhóm chi phí" nếu ô đó còn trống; các dòng
AI không chắc chắn được tô màu để duyệt trước. Claude không phải mô hình được đánh giá (TF-IDF + hồi quy logistic),
nhưng người duyệt vẫn phải xem lại TẤT CẢ các dòng: tập đánh giá chỉ có giá trị sau khi người xác nhận.

Chạy:  python scripts/prelabel_amazon.py [--batch 30]
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.styles import PatternFill

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from make_amazon_eval_set import CANNOT_TELL, EXAMPLES  # noqa: E402
from src.labels import GROUPS  # noqa: E402

PATH = ROOT / 'data' / 'labeling' / 'amazon_eval_set.xlsx'
COLS = ['Gợi ý AI', 'Độ chắc AI', 'Lý do AI', 'Đã duyệt (x)']     # người duyệt đánh x; chỉ dòng có x được dùng để đánh giá
CONF = {'cao': 'cao', 'trung_binh': 'trung bình', 'thap': 'thấp'}
FILL = {'trung_binh': PatternFill('solid', fgColor='FCE9C8'), 'thap': PatternFill('solid', fgColor='F6D3D3')}

SYSTEM = """Bạn gán nhóm chi phí cho giao dịch mua hàng trên Amazon bằng thẻ mua sắm của cơ quan nhà nước và trường đại học
bang Oklahoma. Mô tả mặt hàng thường bị cắt ngắn; đuôi PCE, EA, CS, PK là đơn vị tính; nhiều mặt hàng cách nhau bởi "|".
- Chọn ĐÚNG MỘT nhóm trong danh sách cho phép, theo mục đích sử dụng của món hàng (găng tay y tế: Y tế; găng tay lao động: Vật tư).
- Nhiều món khác nhóm: chọn nhóm của món có vẻ đắt nhất hoặc chiếm phần lớn đơn hàng.
- Không đoán khi mô tả không đủ để biết là gì: chọn "{cannot}".
- do_chac: "cao" khi gần như chắc chắn, "trung_binh" khi phân vân giữa hai nhóm, "thap" khi chủ yếu là đoán.
- ly_do: tối đa 12 từ, tiếng Việt, nêu món hàng là gì.

Các nhóm và ví dụ:
{groups}"""


def schema(choices: list[str], ids: list[str]) -> dict:
    return {'type': 'object', 'properties': {'items': {'type': 'array', 'items': {
        'type': 'object', 'properties': {'txn_id': {'type': 'string', 'enum': ids},
                                         'nhom': {'type': 'string', 'enum': choices},
                                         'do_chac': {'type': 'string', 'enum': list(CONF)},
                                         'ly_do': {'type': 'string'}},
        'required': ['txn_id', 'nhom', 'do_chac', 'ly_do'], 'additionalProperties': False}}},
        'required': ['items'], 'additionalProperties': False}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=30)
    a = ap.parse_args()
    from src.llm import chat, get_client
    from src.llm_router import CLAUDE_MODEL

    wb = load_workbook(PATH)
    ws = wb['Gán nhãn']
    choices = [c.value for c in wb['Danh sách nhóm']['A'] if c.value]
    head = [c.value for c in ws[1]]
    for name in COLS:
        if name not in head:
            ws.cell(row=1, column=len(head) + 1, value=name)
            head.append(name)
    col = {name: head.index(name) + 1 for name in head}
    rows = [r for r in range(2, ws.max_row + 1) if ws.cell(r, 1).value and not ws.cell(r, col['Gợi ý AI']).value]
    print(f'{len(rows)} dòng cần gợi ý', flush=True)
    if not rows:
        return
    backup = PATH.with_name(PATH.stem + '_truoc_goi_y.xlsx')
    if not backup.exists():
        shutil.copy(PATH, backup)
    name_of = {code: name for code, name in GROUPS.items()}
    groups = '\n'.join(f'- {name_of[c]}: {ex}' for c, ex in EXAMPLES.items() if name_of.get(c) in choices)
    system = SYSTEM.format(cannot=CANNOT_TELL, groups=groups + f'\n- {CANNOT_TELL}: mô tả không đủ để biết là gì')
    client = get_client('claude')
    usage = [0, 0]
    for i in range(0, len(rows), a.batch):
        part = rows[i:i + a.batch]
        ids = [str(ws.cell(r, 1).value) for r in part]
        lines = [f"{ws.cell(r, 1).value} | {ws.cell(r, col['Mô tả mặt hàng']).value} | {ws.cell(r, col['Số tiền ($)']).value} USD | "
                 f"{ws.cell(r, col['Đơn vị']).value}" for r in part]
        resp = chat(client, model=CLAUDE_MODEL, temperature=0,
                    messages=[{'role': 'system', 'content': system},
                              {'role': 'user', 'content': 'Gán nhóm cho từng giao dịch (mã | mô tả | số tiền | đơn vị):\n'
                                                          + '\n'.join(lines)}],
                    response_format={'type': 'json_schema', 'json_schema': {'name': 'nhan', 'strict': True,
                                                                             'schema': schema(choices, ids)}})
        got = {x['txn_id']: x for x in json.loads(resp.choices[0].message.content)['items']}
        u = getattr(resp, 'usage', None)
        usage[0] += getattr(u, 'prompt_tokens', 0) or 0
        usage[1] += getattr(u, 'completion_tokens', 0) or 0
        for r, tid in zip(part, ids):
            x = got.get(tid)
            if not x:
                continue
            ws.cell(r, col['Gợi ý AI'], x['nhom'])
            ws.cell(r, col['Độ chắc AI'], CONF[x['do_chac']])
            ws.cell(r, col['Lý do AI'], x['ly_do'])
            if not ws.cell(r, col['Nhóm chi phí']).value:
                ws.cell(r, col['Nhóm chi phí'], x['nhom'])
            if x['do_chac'] in FILL:
                for c in range(1, col['Lý do AI'] + 1):
                    if c not in (col['Nhóm chi phí'], col['Không chắc (x)'], col['Ghi chú']):
                        ws.cell(r, c).fill = FILL[x['do_chac']]
        wb.save(PATH)
        print(f'  {min(i + a.batch, len(rows))}/{len(rows)}', flush=True)
    for name, w in zip(COLS, (34, 11, 40, 12)):
        ws.column_dimensions[ws.cell(1, col[name]).column_letter].width = w
    wb.save(PATH)
    print(f'token vào {usage[0]:,}, ra {usage[1]:,}; khoảng {usage[0] * 3e-6 + usage[1] * 15e-6:.2f} USD')


if __name__ == '__main__':
    main()
