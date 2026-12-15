import { useMutation, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import Markdown from 'react-markdown'
import { api, type ChatReply } from '../api'
import { ErrorNote, Skeleton } from '../components'
import { useUser } from '../user'

const TOOL_LABEL: Record<string, string> = {
  lookup_transaction: 'Tra cứu hồ sơ giao dịch',
  get_cardholder_history: 'Xem lịch sử người chi',
  check_budget: 'Kiểm tra ngân sách',
  search_policy: 'Tìm trong quy chế',
  propose_review_request: 'Soạn đề xuất yêu cầu review',
}

const EXAMPLES = [
  'Giao dịch 202608-020997 bị cảnh báo vì sao?',
  'Mua hàng trên Amazon thì xác định loại chi phí thế nào theo quy chế?',
  'Người chi của giao dịch 202605-010177 thường mua gì?',
]
// gợi ý cho ô nhập: Tab điền câu gợi ý, mũi tên xuống / lên đổi câu
const SUGGESTIONS = [
  'Ngân sách văn phòng phẩm của đơn vị 01000 tháng 8/2026 còn bao nhiêu?',
  ...EXAMPLES,
  'Quy chế yêu cầu chứng từ gì với khoản chi lớn có mô tả chung chung?',
]

/** Tab: ô trống thì điền gợi ý đang hiện, gõ dở đầu một gợi ý thì điền nốt. Ô đã là một câu gợi ý hoặc câu tự gõ thì
 *  trả null để Tab chuyển focus như bình thường (không nhốt người dùng bàn phím trong ô hỏi). */
function tabSuggestion(text: string, idx: number): number | null {
  const t = text.trim().toLowerCase()
  if (!t) return idx
  if (SUGGESTIONS.some((s) => s.toLowerCase() === t)) return null
  const hit = SUGGESTIONS.findIndex((s) => s.toLowerCase().startsWith(t))
  return hit >= 0 ? hit : null
}

type Turn = { q: string; reply?: ChatReply; error?: unknown }

// crypto.randomUUID chỉ có trên https / localhost; mở bằng IP trong mạng nội bộ thì dùng cách khác
const newSessionId = () =>
  typeof crypto !== 'undefined' && 'randomUUID' in crypto
    ? crypto.randomUUID()
    : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`

export default function Assistant() {
  const { user } = useUser()
  const [sessionId] = useState(newSessionId)
  const qc = useQueryClient()
  const [turns, setTurns] = useState<Turn[]>([])
  const [text, setText] = useState('')
  const [hint, setHint] = useState(0)                 // gợi ý đang hiện ở placeholder
  const [confirmed, setConfirmed] = useState<Record<string, number>>({})

  const ask = useMutation({
    mutationFn: (q: string) => api.chat(sessionId, q, user.id),
    onMutate: (q) => setTurns((t) => [...t, { q }]),
    onSuccess: (reply) => setTurns((t) => t.map((x, i) => (i === t.length - 1 ? { ...x, reply } : x))),
    onError: (error) => setTurns((t) => t.map((x, i) => (i === t.length - 1 ? { ...x, error } : x))),
  })
  const confirm = useMutation({
    mutationFn: (pid: string) => api.confirmProposal(pid, sessionId, user.id),
    onSuccess: (r, pid) => {
      setConfirmed((c) => ({ ...c, [pid]: r.id }))
      qc.invalidateQueries({ queryKey: ['review-requests'] })
      qc.invalidateQueries({ queryKey: ['case'] })
    },
  })

  const submit = (q: string) => {
    if (!q.trim() || ask.isPending) return
    ask.mutate(q.trim())
    setText('')
  }

  return (
    <>
      <header className="page-head">
        <h1>Trợ lý tra cứu</h1>
        <p className="lede">
          Hỏi về giao dịch, người chi, ngân sách hoặc quy chế. Số liệu trong câu trả lời được lấy từ hệ thống; trợ lý chỉ đề xuất
          yêu cầu review, bạn xác nhận mới được tạo.
        </p>
      </header>

      <div className="chat">
        {turns.length === 0 && (
          <div className="examples">
            <p>Thử hỏi:</p>
            {EXAMPLES.map((e) => (
              <button key={e} type="button" className="btn chip" onClick={() => submit(e)}>
                {e}
              </button>
            ))}
          </div>
        )}
        {turns.map((t, i) => (
          <article key={i} className="turn">
            <p className="q">{t.q}</p>
            {!t.reply && !t.error && <Skeleton lines={3} label="Trợ lý đang tra cứu" />}
            {t.error !== undefined && <ErrorNote error={t.error} />}
            {t.reply && (
              <div className="a">
                {t.reply.tool_calls.length > 0 && (
                  <p className="trace">
                    Đã dùng: {[...new Set(t.reply.tool_calls.map((c) => TOOL_LABEL[c.tool] ?? c.tool))].join(', ')}
                  </p>
                )}
                <Markdown>{t.reply.answer}</Markdown>
                {t.reply.pending_reviews.map((p) => (
                  <div key={p.proposal_id} className="proposal">
                    <h3>Đề xuất yêu cầu review</h3>
                    <dl className="minor">
                      <div>
                        <dt>Giao dịch</dt>
                        <dd>{p.txn_id}</dd>
                      </div>
                      <div>
                        <dt>Gửi tới</dt>
                        <dd>{p.route_to === 'quan_ly' ? 'Quản lý' : 'Kế toán'}</dd>
                      </div>
                      <div>
                        <dt>Lý do</dt>
                        <dd>{p.reason}</dd>
                      </div>
                      <div>
                        <dt>Chứng từ cần bổ sung</dt>
                        <dd>{p.required_documents.join(', ') || 'Không'}</dd>
                      </div>
                    </dl>
                    {confirmed[p.proposal_id] ? (
                      <p className="ok">Đã tạo yêu cầu review số {confirmed[p.proposal_id]}.</p>
                    ) : (
                      <button
                        type="button"
                        className="btn-primary"
                        disabled={confirm.isPending}
                        onClick={() => confirm.mutate(p.proposal_id)}
                      >
                        Tạo yêu cầu review
                      </button>
                    )}
                  </div>
                ))}
              </div>
            )}
          </article>
        ))}
        {confirm.error && <ErrorNote error={confirm.error} />}
      </div>

      <form
        className="ask"
        onSubmit={(e) => {
          e.preventDefault()
          submit(text)
        }}
      >
        <label className="sr-only" htmlFor="ask-input">
          Câu hỏi
        </label>
        <textarea
          id="ask-input"
          rows={2}
          value={text}
          placeholder={`Ví dụ: ${SUGGESTIONS[hint]}`}
          aria-describedby="ask-hint"
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Tab' && !e.shiftKey && !e.altKey && !e.ctrlKey && !e.metaKey) {
              const i = tabSuggestion(text, hint)
              if (i === null) return                    // Tab chuyển focus như bình thường
              e.preventDefault()
              setText(SUGGESTIONS[i])
              setHint(i)
              return
            }
            const cur = SUGGESTIONS.indexOf(text)
            if ((e.key === 'ArrowDown' || e.key === 'ArrowUp') && cur >= 0) {   // ô đang là câu gợi ý: đổi câu
              e.preventDefault()
              const i = (cur + (e.key === 'ArrowDown' ? 1 : SUGGESTIONS.length - 1)) % SUGGESTIONS.length
              setText(SUGGESTIONS[i])
              setHint(i)
              return
            }
            if (e.key === 'Escape' && text) {
              e.preventDefault()
              setText('')
              return
            }
            if (e.key === 'Enter' && !e.shiftKey) {
              e.preventDefault()
              submit(text)
            }
          }}
        />
        <button type="submit" className="btn-primary" disabled={ask.isPending || !text.trim()}>
          Gửi câu hỏi
        </button>
        <p className="ask-hint" id="ask-hint">
          <span>
            <kbd>Tab</kbd> điền câu gợi ý, <kbd>↓</kbd> <kbd>↑</kbd> đổi câu
          </span>
          <span>
            <kbd>Esc</kbd> xóa
          </span>
          <span>
            <kbd>Enter</kbd> gửi
          </span>
          <span>
            <kbd>Shift</kbd> + <kbd>Enter</kbd> xuống dòng
          </span>
        </p>
      </form>
    </>
  )
}
