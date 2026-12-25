"""Kiểm thử phần kiểm tra chứng từ bằng code (src/receipt.py); phần đọc ảnh dùng client giả lập."""
import json
from datetime import date
from io import BytesIO
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from src.receipt import MAX_SIDE, assess, extract_receipt, fit_image, parse_amount, parse_date, seller_similarity


@pytest.mark.parametrize('raw, value', [
    ('1.234.567 đ', 1234567), ('1,234.56', 1234.56), ('RM 12.30', 12.30), ('12,30', 12.30), ('12,000', 12000),
    ('$4,614.99', 4614.99), ('-5.00', -5.0), ('', None), ('không có', None), ('1.234,50', 1234.50),
])
def test_parse_amount_handles_vietnamese_and_english_formats(raw, value):
    assert parse_amount(raw) == value


@pytest.mark.parametrize('raw, value', [
    ('25/03/2018 10:21', date(2018, 3, 25)), ('2026-06-29', date(2026, 6, 29)), ('03/25/2018', date(2018, 3, 25)),
    ('25-03-18', date(2018, 3, 25)), ('25 MAR 2018', date(2018, 3, 25)), ('Ngày 05.07.2026', date(2026, 7, 5)), ('', None),
])
def test_parse_date(raw, value):
    assert parse_date(raw) == value


def receipt(**kw):
    f = {'nguoi_ban': 'STAPLES #123', 'dia_chi': '', 'ma_so_thue': '', 'so_hoa_don': '', 'ngay': '29/06/2026',
         'don_vi_tien': 'USD', 'dong_hang': [
             {'mo_ta': 'COPY PAPER 10 REAM', 'so_luong': '2', 'don_gia': '45.00', 'thanh_tien': '90.00'},
             {'mo_ta': 'TONER HP 26A', 'so_luong': '1', 'don_gia': '110.00', 'thanh_tien': '110.00'}],
         'tam_tinh': '200.00', 'thue': '16.00', 'giam_gia': '', 'tong_tien': '216.00', 'dau_hieu_chinh_sua': [],
         'doc_duoc': 'ro'}
    f.update(kw)
    return f


TXN = {'amount': 216.0, 'tx_date': '2026-06-28', 'merchant': 'STAPLES'}


def test_consistent_receipt_matching_the_transaction_passes():
    out = assess(receipt(), TXN)
    assert out['ket_luan'] == 'khop'
    assert {c['ma'] for c in out['kiem_tra']} >= {'tong_dong_hang', 'tam_tinh_thue', 'mo_ta', 'so_tien', 'ngay', 'nguoi_ban'}


def test_edited_total_breaks_the_arithmetic():
    out = assess(receipt(tong_tien='316.00'))                     # tổng bị sửa, các dòng hàng giữ nguyên
    failed = {c['ma'] for c in out['kiem_tra'] if c['trang_thai'] == 'khong_dat'}
    assert out['ket_luan'] == 'can_xem' and 'tam_tinh_thue' in failed   # dòng hàng vẫn khớp tạm tính


def test_edited_total_is_caught_even_without_tax():
    # thuế = 0, không giảm giá: tổng tiền bị sửa vẫn phải lệch với tạm tính (trước đây phép kiểm này bị bỏ qua)
    out = assess(receipt(thue='0.00', tam_tinh='200.00', tong_tien='260.00'))
    failed = {c['ma'] for c in out['kiem_tra'] if c['trang_thai'] == 'khong_dat'}
    assert 'tam_tinh_thue' in failed and out['ket_luan'] == 'can_xem'


def test_tax_inclusive_prices_are_consistent():
    # tạm tính đã gồm thuế, thuế in ra để tham khảo; đơn giá chưa gồm thuế 6%
    f = receipt(dong_hang=[{'mo_ta': 'PVC CONDUIT PIPE 20MM', 'so_luong': '2', 'don_gia': '50.00', 'thanh_tien': '106.00'}],
                tam_tinh='106.00', thue='6.00', tong_tien='106.00')
    out = assess(f)
    assert out['ket_luan'] == 'khop', out['kiem_tra']
    assert assess({**f, 'tong_tien': '160.00'})['ket_luan'] == 'can_xem'


def test_receipt_for_another_amount_date_or_seller_is_flagged():
    out = assess(receipt(), {'amount': 2160.0, 'tx_date': '2026-05-01', 'merchant': 'HOME DEPOT'})
    failed = {c['ma'] for c in out['kiem_tra'] if c['trang_thai'] == 'khong_dat'}
    assert failed == {'so_tien', 'ngay', 'nguoi_ban'}


def test_generic_lines_do_not_clear_r01_and_unreadable_receipt_is_missing_info():
    generic = receipt(dong_hang=[{'mo_ta': 'GENERAL PURCHASE', 'so_luong': '', 'don_gia': '', 'thanh_tien': '200.00'}])
    assert next(c for c in assess(generic)['kiem_tra'] if c['ma'] == 'mo_ta')['trang_thai'] == 'khong_dat'
    assert assess(receipt(doc_duoc='khong'))['ket_luan'] == 'thieu_thong_tin'


def test_seller_similarity_ignores_store_numbers_and_suffixes():
    assert seller_similarity('STAPLES #0123 INC', 'STAPLES') >= 0.5
    assert seller_similarity('HOME DEPOT', 'STAPLES') < 0.5


def png(w: int, h: int) -> bytes:
    buf = BytesIO()
    Image.new('L', (w, h), 255).save(buf, 'PNG')
    return buf.getvalue()


def test_large_scans_are_shrunk_before_sending_and_small_images_kept():
    small = png(40, 60)
    assert fit_image(small, 'image/png') == (small, 'image/png')
    data, media = fit_image(png(4961, 7016), 'image/png')
    assert media == 'image/jpeg' and max(Image.open(BytesIO(data)).size) == MAX_SIDE


def test_amounts_take_the_money_figure_not_every_digit():
    assert parse_amount('GST @6%: $0.46') == 0.46 and parse_amount('(13%= 2.91)') == 2.91
    assert parse_amount('0.434') == 0.434 and parse_amount('12.30-') == -12.3 and parse_amount('Rp 15.000,-') == 15000


def test_ambiguous_dates_pick_the_reading_closest_to_the_transaction():
    assert parse_date('03/04/2026') == date(2026, 4, 3)
    assert parse_date('03/04/2026', near=date(2026, 3, 5)) == date(2026, 3, 4)


def test_brand_must_match_not_just_a_shared_word():
    assert seller_similarity('HOME DEPOT', 'OFFICE DEPOT') < 0.5
    assert seller_similarity('WAL-MART #12', 'WALMART SUPERCENTER') >= 0.5


def test_missing_total_or_empty_reading_is_not_a_match():
    assert assess(receipt(tong_tien='', tam_tinh='', thue=''), TXN)['ket_luan'] == 'thieu_thong_tin'
    empty = {k: '' for k in ('nguoi_ban', 'tam_tinh', 'thue', 'giam_gia', 'tong_tien', 'ngay')}
    empty.update(dong_hang=[], doc_duoc='mot_phan', dau_hieu_chinh_sua=[])
    assert assess(empty, TXN)['ket_luan'] == 'thieu_thong_tin'


def test_images_are_normalised_before_sending():
    clear = BytesIO()
    Image.new('RGBA', (30, 30), (0, 0, 0, 0)).save(clear, 'PNG')
    data, media = fit_image(clear.getvalue(), 'image/png')
    assert Image.open(BytesIO(data)).convert('RGB').getpixel((0, 0)) != (0, 0, 0)    # nền trong suốt không thành đen
    webp = BytesIO()
    Image.new('RGB', (30, 30), 'white').save(webp, 'WEBP')
    assert fit_image(webp.getvalue(), 'image/png')[1] == 'image/webp'               # đuôi tệp sai: lấy định dạng thật
    noisy = BytesIO()
    Image.effect_noise((1900, 1900), 120).convert('RGB').save(noisy, 'PNG')
    assert len(fit_image(noisy.getvalue(), 'image/png')[0]) <= 3_700_000           # dưới giới hạn ảnh của API


def test_visible_tampering_needs_review_even_when_numbers_match():
    out = assess(receipt(dau_hieu_chinh_sua=['ô tổng tiền khác phông chữ']), TXN)
    assert out['ket_luan'] == 'can_xem'


def test_extract_sends_the_image_and_parses_json():
    sent = []

    def create(**kw):
        sent.append(kw)
        return NS(choices=[NS(message=NS(content=json.dumps(receipt())))], usage=NS(prompt_tokens=10, completion_tokens=5),
                  model='claude-test')
    client = NS(chat=NS(completions=NS(create=create)))
    out = extract_receipt(png(40, 60), 'image/png', client=client, model='claude-test')
    parts = sent[0]['messages'][1]['content']
    assert parts[1]['image_url']['url'].startswith('data:image/png;base64,')
    assert out['fields']['tong_tien'] == '216.00' and out['model'] == 'claude-test'


@pytest.mark.parametrize('field', ['ngay', 'nguoi_ban', 'don_vi_tien'])
def test_missing_match_field(field):
    assert assess(receipt(**{field: ''}), TXN)['ket_luan'] == 'thieu_thong_tin'


@pytest.mark.parametrize('currency,expected', [('VND','can_xem'),('$','thieu_thong_tin'),('US$','khop')])
def test_receipt_currency(currency, expected):
    assert assess(receipt(don_vi_tien=currency), TXN)['ket_luan'] == expected


@pytest.mark.parametrize('amount, ok', [(216.00, True), (216.01, True), (216.02, False), (214.50, False), (217.90, False)])
def test_receipt_total_must_equal_the_card_amount(amount, ok):
    """Lệch dưới 1% vẫn là lệch: 216,00 so với 214,50 không được báo khớp."""
    total = {c['ma']: c for c in assess(receipt(), {**TXN, 'amount': amount})['kiem_tra']}['so_tien']
    assert (total['trang_thai'] == 'dat') is ok


def test_reused_receipt_is_flagged():
    from src.receipt import reuse_check
    f = receipt(so_hoa_don='INV-00 123')
    old = {'txn_id': 'khac', 'sha256': 'a', 'fields': receipt(so_hoa_don='inv00123')}
    check = lambda sha, tid='t1', **kw: reuse_check(f, sha, tid, [{**old, **kw}])['trang_thai']  # noqa: E731
    assert check('a') == 'khong_dat'                                        # cùng tệp ảnh
    assert check('b') == 'khong_dat'                                        # ảnh chụp lại, cùng số hóa đơn
    assert check('b', fields=receipt(so_hoa_don='999')) == 'dat'
    assert check('b', fields=receipt(so_hoa_don='INV00123', nguoi_ban='OFFICE DEPOT')) == 'dat'   # người bán khác
    assert check('a', tid='khac') == 'dat'                                  # nộp lại cho đúng giao dịch
    assert reuse_check(receipt(so_hoa_don=''), 'b', 't1', [{**old, 'fields': receipt(so_hoa_don='')}])['trang_thai'] == 'dat'
    assert assess(f, TXN, extra=[reuse_check(f, 'a', 't1', [old])])['ket_luan'] == 'can_xem'
