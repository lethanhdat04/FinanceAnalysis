"""Vietnamese contrast pairs. Outcomes describe screen behaviour, not accounting truth."""
import unicodedata

import pytest

from src.reconciliation import reasoning_flags


def credit(note, summary='', action=''):
    return dict(summary=summary, recommendation_reason=action, findings=[
        dict(role='support', text='Cùng cửa hàng và số tiền trùng với khoản thu trước.'),
        dict(role='credit', text=note)])


@pytest.mark.parametrize('note', [
    'Chưa xác nhận đã hoàn. Đã hoàn thành kiểm tra khoản âm.',
    'Khoản âm chưa rõ. Hãy đối chiếu xem đã hoàn tiền vào thẻ hay chưa.',
    'Có khoản hoàn nhưng chưa xem là hoàn đủ đúng đơn.',
    'Khoản âm chỉ là ứng viên, chưa xác nhận đã hoàn.',
    'Không đủ căn cứ để xác nhận đã hoàn cho đơn này.',
    'Chưa có căn cứ liên kết để xác nhận đã hoàn.',
    'Không thể khẳng định đã hoàn đủ.',
    'Chưa đủ cơ sở kết luận đã hoàn toàn bộ.',
    'Cần xác minh liệu đã hoàn tiền cho giao dịch này.',
    'Khoản âm chưa có mã nên chưa thể xem là hoàn đủ.',
    'Chưa có căn cứ xác nhận đã hoàn.',
    unicodedata.normalize('NFD', 'CHƯA ĐỦ CĂN CỨ XÁC NHẬN ĐÃ HOÀN.'),
])
def test_denied_claims(note):
    assert not reasoning_flags(credit(note), ['R03'], True)


@pytest.mark.parametrize('claim', [
    'Tiền đã về tài khoản.', 'Khoản chi được hoàn lại.', 'Đã hoàn đủ.', 'Người bán đã hoàn toàn bộ.', 'Chắc chắn cùng đơn.',
    'Không có mã đơn nhưng đã hoàn tiền.', 'Không có mã đơn, đã hoàn.',
    'Không có mã đơn nên đã hoàn đủ.', 'Đã được hoàn trả đầy đủ.',
    'Đã khớp đúng đơn.', 'Khoản thứ hai đã ghi có.',
    'Chưa thể xác nhận đã hoàn, tuy nhiên người bán đã hoàn đủ.',
    'Chưa đủ căn cứ xác nhận đã hoàn. Đã hoàn đủ.',
    'Chưa có hóa đơn; đã hoàn đủ.', 'Đã hoàn tiền dù thiếu mã đơn.',
])
def test_contradiction_in_any_field(claim):
    note = 'Có khoản âm ứng viên chưa xác minh.'
    for r in [credit(note+' '+claim), credit(note, summary=claim), credit(note, action=claim)]:
        assert any('Không xác nhận' in flag for flag in reasoning_flags(r, ['R03'], True))


@pytest.mark.parametrize('statement,ok', [
    ('Mỗi khoản đều dưới hạn mức nhưng tổng theo quy tắc vượt ngưỡng.', True),
    ('Hai giao dịch đều dưới hạn mức 5.000 USD, nhưng tổng 5.413,34 USD vượt hạn mức.', True),
    ('Có dấu hiệu chia nhỏ khoản thanh toán vượt hạn mức phê duyệt.', True),
    ('Có dấu hiệu chia nhỏ nhưng tổng không vượt hạn mức.', False),
    ('Từng khoản dưới ngưỡng nhưng tổng vẫn dưới hạn mức cho phép.', False),
    ('Cùng cửa hàng, nên kiểm tra thêm thông tin trên chứng từ.', False),
    ('Chia nhỏ giao dịch nhưng tổng dưới hạn mức phê duyệt.', False),
    ('Cần kiểm tra.', False),
])
def test_split_requires_substantive_explanation(statement, ok):
    r = dict(summary='Nghi chia nhỏ vượt hạn mức.', findings=[dict(text=statement)])
    assert (not reasoning_flags(r, ['R04'])) == ok


def test_unrelated_uncertainty_does_not_qualify_credit():
    report = credit('Khoản âm bằng đúng số tiền giao dịch.')
    report['findings'][0]['text'] += ' Chưa có thông tin nhà cung cấp.'
    assert reasoning_flags(report, ['R03'], True)


def test_contradictory_price():
    report = dict(summary='Giá không tăng.', findings=[
        dict(text='Nhà cung cấp chưa được duyệt và giá tăng gấp ba.')])
    assert reasoning_flags(report, ['R07'], surge=True)
