import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import { api, fmtDate, fmtMonth, fmtTime, money, type CaseDetail as Detail, type Explanation, type Meta, type ReceiptResult, type RuleHit } from '../api'
import { ErrorNote, LevelTag, PolicyNotes, RuleCodes, Section, Skeleton, StatusText } from '../components'
import { useUser } from '../user'
import AgentPanel from './AgentPanel'

const SEVERITY_RANK = { Cao: 0, 'Trung bình': 1, Thấp: 2 } as const
const CLOSED = ['Chấp nhận', 'Đã duyệt', 'Từ chối']
const SOURCE_LABEL = { rule: 'Quy tắc', mo_hinh: 'Mô hình', phan_loai: 'Phân loại', quy_che: 'Quy chế' } as const

export default function CaseDetail() {
  const id = useParams().id ?? ''          // react-router đã giải mã tham số
  const { user } = useUser()
  const meta = useQuery({ queryKey: ['meta'], queryFn: api.meta })
  const detail = useQuery({ queryKey: ['case', id, user.role], queryFn: () => api.caseDetail(id, user.role) })
  const [params] = useSearchParams()
  // ?tab=agent | receipt | txn mở thẳng một thẻ (dùng cho liên kết gửi người khác)
  const [tab, setTab] = useState<TabId>(TABS.some((t) => t.id === params.get('tab')) ? (params.get('tab') as TabId) : 'ai')

  // tải lại ngầm bị lỗi thì giữ dữ liệu đang có, không thay cả trang bằng ô lỗi
  const error = (!detail.data && detail.error) || (!meta.data && meta.error)
  if (error) return <ErrorNote error={error} />
  if (!detail.data || !meta.data) return <Skeleton lines={10} label="Đang tải hồ sơ" />
  const d = detail.data
  const c = d.case

  return (
    <>
      <Link to="/" className="back">
        Quay lại danh sách
      </Link>
      <header className="case-head">
        <div className="case-title">
          <LevelTag level={c.level} />
          <h1>{c.title.split(' · ')[0]}</h1>
          {c.title.includes(' · ') && <p className="item-desc">{c.title.split(' · ').slice(1).join(' ')}</p>}
        </div>
        <dl className="facts">
          <div>
            <dt>Người chi</dt>
            <dd>{c.cardholder_id.split('|').slice(1).join(' ')}</dd>
          </div>
          <div>
            <dt>Đơn vị</dt>
            <dd>{c.agency}</dd>
          </div>
          <div>
            <dt>Ngày giao dịch</dt>
            <dd>{fmtDate(c.tx_date)}</dd>
          </div>
          <div>
            <dt>{c.n_txn > 1 ? `Tổng ${c.n_txn} giao dịch` : 'Số tiền'}</dt>
            <dd className="num">{money(c.total_amount)}</dd>
          </div>
          <div>
            <dt>Trạng thái</dt>
            <dd>
              <StatusText status={c.status} />
              {c.assignee && <span className="muted"> ({c.assignee})</span>}
            </dd>
          </div>
        </dl>
      </header>

      <div className="case-grid">
        <div className="case-main">
          <Findings d={d} meta={meta.data} />
          <Tabs tab={tab} setTab={setTab} d={d} />
          {/* giữ các tab đã mở trong DOM (ẩn bằng hidden) để job agent đang chạy không bị ngắt khi chuyển tab */}
          <div role="tabpanel" tabIndex={0} id="panel-ai" aria-labelledby="tab-ai" hidden={tab !== 'ai'}>
            <AiMemo d={d} />
          </div>
          <div role="tabpanel" tabIndex={0} id="panel-agent" aria-labelledby="tab-agent" hidden={tab !== 'agent'}>
            <AgentPanel key={c.id} d={d} meta={meta.data} />
          </div>
          <div role="tabpanel" tabIndex={0} id="panel-receipt" aria-labelledby="tab-receipt" hidden={tab !== 'receipt'}>
            <Receipts key={`r${c.id}`} d={d} />
          </div>
          <div role="tabpanel" tabIndex={0} id="panel-txn" aria-labelledby="tab-txn" hidden={tab !== 'txn'}>
            <Transactions d={d} meta={meta.data} />
          </div>
        </div>
        <aside className="case-side">
          <ActionPanel key={`${c.id}|${user.id}`} d={d} meta={meta.data} />
          <History d={d} meta={meta.data} />
        </aside>
      </div>
    </>
  )
}

// ---------------------------------------------------------------- các tab nội dung
const TABS = [
  { id: 'ai', label: 'Giải thích AI' },
  { id: 'agent', label: 'Agent điều tra' },
  { id: 'receipt', label: 'Chứng từ' },
  { id: 'txn', label: 'Giao dịch' },
] as const
type TabId = (typeof TABS)[number]['id']

function Tabs({ tab, setTab, d }: { tab: TabId; setTab: (t: TabId) => void; d: Detail }) {
  const count: Record<TabId, string> = {
    ai: d.explanations.some((e) => e.kind === 'giai_thich') ? '✓' : '',
    agent: d.explanations.some((e) => e.kind === 'dieu_tra') ? '✓' : '',
    receipt: String(d.explanations.filter((e) => e.kind === 'chung_tu').length || ''),
    txn: String(d.transactions.length),
  }
  const move = (dir: number) => {
    const i = (TABS.findIndex((t) => t.id === tab) + dir + TABS.length) % TABS.length
    setTab(TABS[i].id)
    document.getElementById(`tab-${TABS[i].id}`)?.focus()
  }
  return (
    <div
      className="tabs"
      role="tablist"
      aria-label="Nội dung hồ sơ"
      onKeyDown={(e) => {
        if (e.key === 'ArrowRight') move(1)
        if (e.key === 'ArrowLeft') move(-1)
        if (e.key === 'Home' || e.key === 'End') {
          e.preventDefault()
          const t = TABS[e.key === 'Home' ? 0 : TABS.length - 1].id
          setTab(t)
          document.getElementById(`tab-${t}`)?.focus()
        }
      }}
    >
      {TABS.map((t) => (
        <button
          key={t.id}
          id={`tab-${t.id}`}
          type="button"
          role="tab"
          className="tab"
          aria-selected={tab === t.id}
          aria-controls={`panel-${t.id}`}
          tabIndex={tab === t.id ? 0 : -1}
          onClick={() => setTab(t.id)}
        >
          {t.label}
          {count[t.id] && <span className="tab-count">{count[t.id]}</span>}
        </button>
      ))}
    </div>
  )
}

// ---------------------------------------------------------------- hệ thống phát hiện gì
function Findings({ d, meta }: { d: Detail; meta: Meta }) {
  // Gộp theo (quy tắc, mức độ): một dòng đại diện + số giao dịch cùng loại, tránh lặp lại trong cụm mua dồn
  const groups = new Map<string, { hit: RuleHit & { txn_id: string }; n: number }>()
  for (const t of d.transactions) {
    for (const h of t.rule_hits) {
      const key = `${h.rule_id}|${h.severity}`
      const g = groups.get(key)
      if (g) g.n += 1
      else groups.set(key, { hit: { ...h, txn_id: t.txn_id }, n: 1 })
    }
  }
  const shown = [...groups.values()].sort(
    (a, b) => SEVERITY_RANK[a.hit.severity] - SEVERITY_RANK[b.hit.severity] || a.hit.rule_id.localeCompare(b.hit.rule_id),
  )
  const a = d.analysis
  return (
    <Section title="Hệ thống phát hiện gì">
      <p className="hint">Các kết luận dưới đây do quy tắc và mô hình tính ra, không phải do AI tạo văn bản.</p>
      {shown.length > 0 && (
        <ul className="findings">
          {shown.map(({ hit: h, n }) => (
            <li key={`${h.rule_id}|${h.severity}`} className={`sev sev-${SEVERITY_RANK[h.severity]}`}>
              <span className="finding-code">
                {h.rule_id} {meta.rules[h.rule_id]}
              </span>
              <span className="finding-sev">Mức {h.severity.toLowerCase()}</span>
              <p>{h.message}</p>
              {d.transactions.length > 1 && (
                <span className="sub">
                  Giao dịch {h.txn_id}
                  {n > 1 && ` và ${n - 1} giao dịch khác cùng loại trong cụm`}
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
      {a?.anomaly.burst_day && (
        <div className="signal">
          <span className="finding-code">Mô hình cụm mua dồn</span>
          <p>{a.anomaly.burst_day.description}</p>
        </div>
      )}
      {a && a.anomaly.reasons.length > 0 && (
        <div className="signal">
          <span className="finding-code">Mô hình bất thường (so với thói quen chi tiêu)</span>
          <ul>
            {a.anomaly.reasons.map((r) => <li key={r}>{r}</li>)}
          </ul>
        </div>
      )}
      {d.document_checks?.filter((x) => x.late).map((x) => (
        <div key={x.txn_id} className="signal">
          <span className="finding-code">Ghi sổ chậm hơn 30 ngày (Điều 9)</span>
          <p>Giao dịch {x.txn_id} mua ngày {fmtDate(x.date)}, ghi sổ ngày {fmtDate(x.posted)}.</p>
        </div>
      ))}
      {d.calibrations.length > 0 && (
        <div className="signal signal-lowered">
          <span className="finding-code">Đã hạ mức theo hiệu chỉnh quản lý đã duyệt</span>
          <ul>
            {d.calibrations.map((c) => (
              <li key={c.key}>
                {c.title}{' '}
                <span className="muted">(duyệt bởi {c.decided_by})</span>
              </li>
            ))}
          </ul>
          <p className="hint">Tín hiệu vẫn được ghi lại ở trên nhưng không còn làm tăng mức rủi ro của hồ sơ.</p>
        </div>
      )}
      {a && (
        <dl className="minor">
          <div>
            <dt>Nhóm chi phí</dt>
            <dd>
              {a.expense_group.name}
              {a.expense_group.source === 'model' && (
                <span className="muted"> (mô hình gợi ý, độ tin cậy {Math.round(a.expense_group.confidence * 100)}%)</span>
              )}
            </dd>
          </div>
          {a.budget && (
            <div>
              <dt>Ngân sách {a.budget.group_name.toLowerCase()} tháng này</dt>
              <dd className={a.budget.remaining < 0 ? 'over' : ''}>
                Đã chi {money(a.budget.spent)} / {money(a.budget.budget)} ({Math.round(a.budget.ratio * 100)}%)
                {a.budget.remaining < 0 ? `, vượt ${money(-a.budget.remaining)}` : `, còn ${money(a.budget.remaining)}`}
              </dd>
            </div>
          )}
        </dl>
      )}
      {!a && <p className="muted">Phân tích chi tiết sẽ hiện khi máy chủ nạp xong mô hình.</p>}
    </Section>
  )
}

// ---------------------------------------------------------------- giải thích của AI, trích dẫn ở lề
function AiMemo({ d }: { d: Detail }) {
  const qc = useQueryClient()
  const { user } = useUser()
  const latest = d.explanations.find((e) => e.kind === 'giai_thich')
  const mut = useMutation({
    mutationFn: (force: boolean) => api.explain(d.case.id, user.id, force),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['case', d.case.id] }),
  })
  const e: Explanation | undefined = mut.data ?? latest
  return (
    <Section
      title="Giải thích của AI"
      aside={
        <button type="button" className="btn" disabled={mut.isPending} aria-busy={mut.isPending} onClick={() => mut.mutate(Boolean(e))}>
          {mut.isPending ? 'Đang tạo giải thích…' : e ? 'Tạo lại giải thích' : 'Tạo giải thích'}
        </button>
      }
    >
      {mut.error && <ErrorNote error={mut.error} />}
      {mut.isPending && <Skeleton lines={6} label="AI đang viết giải thích, thường mất 10–30 giây" />}
      {!e && !mut.isPending && (
        <p className="empty">
          Chưa có giải thích. AI sẽ đọc kết quả ở trên cùng các điều quy chế liên quan, rồi nêu lý do, thông tin cần kiểm tra và
          bước xử lý. AI không thay đổi mức rủi ro.
        </p>
      )}
      {e && (
        <div className="memo">
          <div className="memo-body">
            <p className="memo-summary">{e.explanation.summary}</p>
            <h3>Lý do</h3>
            <ul>
              {e.explanation.reasons.map((r, i) => (
                <li key={i}>
                  <span className="src">
                    {SOURCE_LABEL[r.source]}
                    {r.ref && ` ${r.ref}`}
                  </span>
                  {r.text}
                </li>
              ))}
            </ul>
            <h3>Cần kiểm tra</h3>
            <ul className="checklist">
              {e.explanation.items_to_verify.map((x, i) => <li key={i}>{x}</li>)}
            </ul>
            <h3>Bước tiếp theo</h3>
            <ol>
              {e.explanation.next_steps.map((x, i) => <li key={i}>{x}</li>)}
            </ol>
          </div>
          <PolicyNotes citations={e.explanation.citations} articles={e.articles} />
          <footer className="memo-foot">
            <span>
              {e.model}, {e.latency_s.toLocaleString('vi-VN')} giây
            </span>
            {e.warnings.length > 0 && (
              <details>
                <summary>{e.warnings.length} cảnh báo kiểm chứng</summary>
                <ul>
                  {e.warnings.map((w, i) => <li key={i}>{w}</li>)}
                </ul>
              </details>
            )}
          </footer>
        </div>
      )}
    </Section>
  )
}

// ---------------------------------------------------------------- giao dịch
function Transactions({ d, meta }: { d: Detail; meta: Meta }) {
  return (
    <Section title={d.transactions.length > 1 ? `Giao dịch trong hồ sơ (${d.transactions.length})` : 'Giao dịch'}>
      <div className="scroll-x">
        <table className="ledger compact">
          <thead>
            <tr>
              <th scope="col">Mã</th>
              <th scope="col">Ngày mua</th>
              <th scope="col">Cửa hàng và mặt hàng</th>
              <th scope="col">Nhóm chi phí</th>
              <th scope="col" className="r">
                Số tiền
              </th>
              <th scope="col">Quy tắc</th>
            </tr>
          </thead>
          <tbody>
            {d.transactions.map((t) => (
              <tr key={t.txn_id}>
                <td className="nowrap">{t.txn_id}</td>
                <td className="nowrap">{fmtDate(t.tx_date)}</td>
                <td className="case-cell">
                  {t.merchant}
                  <span className="sub">{t.item_desc}</span>
                </td>
                <td>{meta.groups[t.expense_group] ?? t.expense_group}</td>
                <td className="r num">{money(t.amount)}</td>
                <td>
                  <RuleCodes codes={[...new Set(t.rule_hits.map((h) => h.rule_id))]} names={meta.rules} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Section>
  )
}

// ---------------------------------------------------------------- xử lý hồ sơ
function ActionPanel({ d, meta }: { d: Detail; meta: Meta }) {
  const qc = useQueryClient()
  const { user } = useUser()
  const [action, setAction] = useState<string | null>(null)
  const [note, setNote] = useState('')
  const [feedback, setFeedback] = useState<Record<string, string>>({})
  const signals = [...d.case.rules, ...(d.case.has_anomaly ? ['mo_hinh'] : [])]
  const asksFeedback = action === 'chap_nhan' || action === 'chuyen_phe_duyet' || action === 'phe_duyet' || action === 'tu_choi'
  const mut = useMutation({
    // chỉ gửi đánh giá tín hiệu khi thao tác có hỏi; đánh giá còn sót từ thao tác khác không được lưu
    mutationFn: () =>
      api.action(d.case.id, { action: action!, user: user.id, role: user.role, note, signal_feedback: asksFeedback ? feedback : {} }),
    onSuccess: () => {
      setAction(null)
      setNote('')
      setFeedback({})
      qc.invalidateQueries({ queryKey: ['case', d.case.id] })
      qc.invalidateQueries({ queryKey: ['cases'] })
      qc.invalidateQueries({ queryKey: ['stats'] })
      qc.invalidateQueries({ queryKey: ['calibration'] })
    },
  })

  return (
    <section className="panel">
      <h2>Xử lý hồ sơ</h2>
      {!CLOSED.includes(d.case.status) && d.document_checks?.some((x) => !x.verification) && (
        <p className="over">Kế toán cần xác minh từng khoản trong thẻ Chứng từ trước khi chấp nhận hoặc phê duyệt.</p>
      )}
      {d.allowed_actions.length === 0 && (
        <p className="muted">
          {user.role === 'ke_toan' && d.case.status === 'Chờ phê duyệt'
            ? 'Hồ sơ đang chờ quản lý phê duyệt.'
            : 'Vai trò hiện tại không có thao tác nào ở trạng thái này.'}
        </p>
      )}
      {d.case.level === 'Cảnh báo cao' && d.case.status === 'Đang review' && user.role === 'ke_toan' && (
        <p className="hint">Hồ sơ cảnh báo cao phải chuyển quản lý phê duyệt (Điều 6 quy chế).</p>
      )}
      <div className="actions">
        {d.allowed_actions.map((a) => (
          <button
            key={a}
            type="button"
            className={action === a ? 'btn-primary' : 'btn'}
            disabled={['chap_nhan', 'phe_duyet'].includes(a) && d.document_checks?.some((x) => !x.verification)}
            aria-pressed={action === a}
            onClick={() => {
              setAction(action === a ? null : a)
              setFeedback({})
            }}
          >
            {meta.actions[a].label}
          </button>
        ))}
      </div>
      {action && (
        <form
          className="action-form"
          onSubmit={(e) => {
            e.preventDefault()
            mut.mutate()
          }}
        >
          {asksFeedback && signals.length > 0 && (
            <fieldset>
              <legend>Cảnh báo nào là đúng?</legend>
              <p className="hint">Đánh giá này giúp hệ thống giảm cảnh báo giả về sau.</p>
              {signals.map((s) => (
                <div key={s} className="verdict">
                  <span>{s === 'mo_hinh' ? 'Dấu hiệu từ mô hình' : `${s} ${meta.rules[s]}`}</span>
                  {Object.entries(meta.signal_verdicts).map(([k, label]) => (
                    <label key={k}>
                      <input
                        type="radio"
                        name={`fb-${s}`}
                        checked={feedback[s] === k}
                        onChange={() => setFeedback({ ...feedback, [s]: k })}
                      />
                      {label}
                    </label>
                  ))}
                </div>
              ))}
            </fieldset>
          )}
          <label className="block">
            Ghi chú{action === 'tu_choi' ? ' (bắt buộc: lý do từ chối)' : ''}
            <textarea rows={3} value={note} onChange={(e) => setNote(e.target.value)} required={action === 'tu_choi'} />
          </label>
          {mut.error && <ErrorNote error={mut.error} />}
          <button type="submit" className="btn-primary" disabled={mut.isPending}>
            {mut.isPending ? 'Đang lưu…' : meta.actions[action].label}
          </button>
        </form>
      )}
    </section>
  )
}

function History({ d, meta }: { d: Detail; meta: Meta }) {
  if (!d.decisions.length && !d.review_requests.length) return null
  return (
    <section className="panel">
      <h2>Lịch sử xử lý</h2>
      <ol className="timeline">
        {d.decisions.map((x, i) => (
          <li key={i}>
            <strong>{x.action === 'phan_hoi_mo_phong' ? 'Phản hồi mô phỏng' : (meta.actions[x.action]?.label ?? x.action)}</strong>
            <span className="sub">
              {x.user}, {fmtTime(x.created_at)}
            </span>
            {x.from !== x.to && (
              <span className="sub">
                {x.from} sang {x.to}
                {x.conclusion && `; kết luận: ${meta.conclusions[x.conclusion]}`}
              </span>
            )}
            {Object.keys(x.signal_feedback).length > 0 && (
              <span className="sub">
                {Object.entries(x.signal_feedback)
                  .map(([k, v]) => `${k === 'mo_hinh' ? 'Mô hình' : k}: ${(meta.signal_verdicts[v] ?? v).toLowerCase()}`)
                  .join('; ')}
              </span>
            )}
            {x.note && <p>{x.note}</p>}
          </li>
        ))}
      </ol>
      {d.review_requests.length > 0 && (
        <>
          <h3>Yêu cầu review</h3>
          <ul className="plain">
            {d.review_requests.map((r) => (
              <li key={r.id}>
                {r.reason} <span className="sub">Gửi {r.route_to === 'quan_ly' ? 'quản lý' : 'kế toán'}, {r.status}</span>
              </li>
            ))}
          </ul>
        </>
      )}
    </section>
  )
}

// ---------------------------------------------------------------- chứng từ (R01): LLM chép thông tin, code kiểm tra
const VERDICT = {
  khop: { label: 'Khớp', cls: 'tag-ok' },
  can_xem: { label: 'Cần xem', cls: 'tag-review' },
  thieu_thong_tin: { label: 'Thiếu thông tin', cls: 'tag-muted' },
} as const
const CHECK_MARK = { dat: '✓', khong_dat: '✗', khong_xac_dinh: '?' } as const

function readBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader()
    r.onload = () => resolve(String(r.result).split(',')[1] ?? '')
    r.onerror = () => reject(new Error('Không đọc được tệp ảnh'))
    r.readAsDataURL(file)
  })
}

const MAX_RECEIPT_MB = 8   // khớp MAX_RECEIPT_BYTES ở app/main.py

function Receipts({ d }: { d: Detail }) {
  const qc = useQueryClient()
  const { user } = useUser()
  const [txnId, setTxnId] = useState(d.transactions[0]?.txn_id ?? '')
  const [file, setFile] = useState<File | null>(null)
  const [inputKey, setInputKey] = useState(0)           // đổi key để xóa tên tệp cũ trong ô chọn sau khi nộp
  const done = d.explanations.filter((e) => e.kind === 'chung_tu') as unknown as ReceiptResult[]
  const mut = useMutation({
    mutationFn: async () => {
      if (!file) throw new Error('Chọn ảnh chứng từ trước')
      return api.uploadReceipt(d.case.id, {
        user: user.id, txn_id: txnId, filename: file.name, media_type: file.type, data_base64: await readBase64(file),
      })
    },
    onSuccess: () => {
      setFile(null)
      setInputKey((k) => k + 1)
      qc.invalidateQueries({ queryKey: ['case', d.case.id] })
    },
  })
  const tooBig = file !== null && file.size > MAX_RECEIPT_MB * 1024 * 1024
  return (
    <Section title="Chứng từ">
      <p className="muted">
        Nộp ảnh hóa đơn cho một giao dịch: AI chỉ chép thông tin trên ảnh, hệ thống tự đối chiếu số tiền, ngày, người bán,
        phép cộng các dòng hàng, mô tả mặt hàng và kiểm tra hóa đơn đã dùng cho giao dịch khác hay chưa.
      </p>
      <div className="receipt-form">
        {d.transactions.length > 1 && (
          <label>
            Giao dịch
            <select value={txnId} onChange={(e) => setTxnId(e.target.value)}>
              {d.transactions.map((t) => (
                <option key={t.txn_id} value={t.txn_id}>
                  {t.txn_id} · {t.merchant} · {money(t.amount)}
                </option>
              ))}
            </select>
          </label>
        )}
        <label>
          Ảnh chứng từ (JPG, PNG, WEBP)
          <input
            key={inputKey}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            onChange={(e) => {
              mut.reset()
              setFile(e.target.files?.[0] ?? null)
            }}
          />
        </label>
        <button type="button" className="btn-primary" disabled={!file || tooBig || mut.isPending} aria-busy={mut.isPending} onClick={() => mut.mutate()}>
          {mut.isPending ? 'Đang đọc chứng từ…' : 'Kiểm tra chứng từ'}
        </button>
      </div>
      {tooBig && (
        <p className="warn-text" role="alert">
          Ảnh lớn hơn {MAX_RECEIPT_MB} MB. Hãy chụp lại với độ phân giải thấp hơn hoặc nén ảnh trước khi nộp.
        </p>
      )}
      {mut.error && <ErrorNote error={mut.error} />}
      {done.map((r, i) => (
        <article key={r.id ?? i} className="receipt">
          <header>
            <span className={`tag ${VERDICT[r.ket_luan].cls}`}>{VERDICT[r.ket_luan].label}</span>
            <span>
              Giao dịch {r.txn_id}
              {r.filename && <span className="muted"> · {r.filename}</span>}
            </span>
          </header>
          <p className="muted">
            Đọc được: {r.fields.nguoi_ban || 'không rõ người bán'} · {r.fields.ngay || 'không rõ ngày'} · tổng{' '}
            {r.fields.tong_tien || '?'} {r.fields.don_vi_tien} · {r.fields.dong_hang.length} dòng hàng
          </p>
          <ul className="checks">
            {r.kiem_tra.map((c) => (
              <li key={c.ma} className={c.trang_thai}>
                <span className="mark">{CHECK_MARK[c.trang_thai]}</span>
                <div>
                  <strong>{c.ten}</strong>
                  <span className="sub">{c.chi_tiet}</span>
                </div>
              </li>
            ))}
          </ul>
          {r.dau_hieu_chinh_sua.length > 0 && (
            <p className="warn-text">Dấu hiệu chỉnh sửa AI nhìn thấy: {r.dau_hieu_chinh_sua.join('; ')}</p>
          )}
          <footer className="muted">
            {r.model}, {r.latency_s.toLocaleString('vi-VN')} giây. Chứng từ cần xem không có nghĩa là gian lận.
          </footer>
        </article>
      ))}
      {Boolean(d.document_checks?.length) && (
        <>
          <h3 className="doc-title">Xác minh của kế toán</h3>
          <p className="muted">{CLOSED.includes(d.case.status) ? 'Hồ sơ đã kết thúc, không cần xác minh thêm.' : 'Các giao dịch dưới đây phải có chứng từ được kế toán xác minh trước khi chấp nhận hoặc phê duyệt hồ sơ.'}</p>
          {d.document_checks?.map((x) => <ConfirmDocument key={x.txn_id + user.id} d={d} check={x} receipts={done} />)}
        </>
      )}
    </Section>
  )
}

function ConfirmDocument({ d, check, receipts }: {
  d: Detail
  check: NonNullable<Detail['document_checks']>[number]
  receipts: ReceiptResult[]
}) {
  const { user } = useUser()
  const qc = useQueryClient()
  const [kind, setKind] = useState('hoa_don')
  const v = check.verification
  const mut = useMutation({
    mutationFn: (form: FormData) => api.verifyDocument(d.case.id, {
      user: user.id, role: user.role, txn_id: check.txn_id, kind,
      reference: String(form.get('reference') ?? ''), note: String(form.get('note') ?? ''),
      approver: String(form.get('approver') ?? ''), period: String(form.get('period') ?? ''),
      confirmed: form.has('confirmed'), original_checked: form.has('original'),
      receipt_id: Number(form.get('receipt_id')) || null,
    }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ['case', d.case.id] }),
  })
  const editable = user.role === 'ke_toan' && !CLOSED.includes(d.case.status)
  const matched = receipts.filter((r) => r.txn_id === check.txn_id && r.id && r.ket_luan === 'khop')
  const why = [check.r01 && 'mô tả chung chung (Điều 7)', check.late && 'ghi sổ chậm hơn 30 ngày (Điều 9)'].filter(Boolean).join(' và ')
  return (
    <section className="doc-check" aria-label={`Xác minh chứng từ giao dịch ${check.txn_id}`}>
      <header>
        <span className={`tag ${v ? 'tag-ok' : 'tag-review'}`}>{v ? 'Đã xác minh' : 'Chưa xác minh'}</span>
        <strong>Giao dịch {check.txn_id}</strong>
      </header>
      <p className="muted">
        Cần chứng từ vì {why}. Mua ngày {fmtDate(check.date)}, ghi sổ ngày {fmtDate(check.posted)}.
      </p>
      {v && (
        <dl className="doc-proof">
          <div><dt>Người xác minh</dt><dd>{v.user}, {fmtTime(v.at)}</dd></div>
          <div><dt>Số chứng từ</dt><dd>{v.reference}</dd></div>
          {v.period && <div><dt>Kỳ hạch toán</dt><dd>{fmtMonth(v.period)}</dd></div>}
          {v.approver && <div><dt>Người xác nhận</dt><dd>{v.approver}</dd></div>}
          <div><dt>Kết quả đối chiếu</dt><dd>{v.note}</dd></div>
        </dl>
      )}
      {editable && (
        <details open={!v}>
          <summary>{v ? 'Cập nhật xác minh' : 'Ghi kết quả xác minh'}</summary>
          <form
            className="doc-form"
            onSubmit={(e) => {
              e.preventDefault()
              mut.mutate(new FormData(e.currentTarget))
            }}
          >
            <label className="field">
              Loại chứng từ
              <select value={kind} onChange={(e) => setKind(e.target.value)}>
                <option value="hoa_don">Hóa đơn chi tiết</option>
                {!check.late && <option value="bang_ke">Bản kê mặt hàng</option>}
                {!check.late && <option value="giai_trinh">Giải trình mất hóa đơn có xác nhận</option>}
              </select>
            </label>
            {kind === 'hoa_don' && (
              <label className="field">
                Nơi lưu
                <select name="receipt_id">
                  <option value="">Hồ sơ giấy hoặc nơi khác</option>
                  {matched.map((r) => <option key={r.id} value={r.id}>Ảnh đã nộp: {r.filename}</option>)}
                </select>
              </label>
            )}
            <label className="field">
              Số chứng từ hoặc mã lưu trữ
              <input name="reference" required maxLength={180} />
            </label>
            {kind === 'giai_trinh' && (
              <label className="field">
                Thủ trưởng đã xác nhận
                <input name="approver" required maxLength={150} />
              </label>
            )}
            {check.late && (
              <label className="field">
                Kỳ hạch toán
                <input
                  name="period"
                  type="month"
                  required
                  placeholder="2026-08"
                  pattern="[0-9]{4}-(0[1-9]|1[0-2])"
                  title="Nhập theo dạng năm-tháng, ví dụ 2026-08"
                />
              </label>
            )}
            <label className="field wide">
              Kết quả đối chiếu
              <textarea name="note" rows={3} required maxLength={2000} />
            </label>
            {check.late && (
              <label className="check wide">
                <input type="checkbox" name="original" required />
                Đã đối chiếu ngày phát sinh với hóa đơn gốc
              </label>
            )}
            <label className="check wide">
              <input name="confirmed" type="checkbox" required />
              Tôi đã kiểm tra chứng từ của giao dịch này
            </label>
            {mut.error && <div className="wide"><ErrorNote error={mut.error} /></div>}
            <button type="submit" className="btn-primary" disabled={mut.isPending}>
              {mut.isPending ? 'Đang lưu…' : 'Lưu xác minh'}
            </button>
          </form>
        </details>
      )}
    </section>
  )
}
