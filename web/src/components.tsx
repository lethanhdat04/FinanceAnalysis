import { Component, type ReactNode } from 'react'
import { ApiError } from './api'

/** Icon SVG trong public/icons, tô bằng màu chữ (CSS mask). */
export function Icon({ name }: { name: string }) {
  return <span className="icon" style={{ ['--icon' as string]: `url(/icons/${name}.svg)` }} aria-hidden="true" />
}

/** Khung xương giữ chỗ khi dữ liệu đang tải (tránh trang bị nhảy bố cục). */
export function Skeleton({ lines = 3, label }: { lines?: number; label: string }) {
  return (
    <div className="skeleton" role="status" aria-label={label}>
      {Array.from({ length: lines }, (_, i) => (
        <span key={i} className="skeleton-line" style={{ width: `${92 - ((i * 17) % 35)}%` }} />
      ))}
    </div>
  )
}

type Cite = { article_id: string; quote: string }

/** Lề "Căn cứ quy chế": mỗi điều hiện một lần, các câu trích của cùng điều xếp dưới nhau. */
export function PolicyNotes({ citations, articles }: { citations: Cite[]; articles?: Record<string, { title: string }> }) {
  const byArticle = new Map<string, string[]>()
  for (const c of citations) {
    const quotes = byArticle.get(c.article_id) ?? []
    if (!quotes.includes(c.quote)) quotes.push(c.quote)
    byArticle.set(c.article_id, quotes)
  }
  return (
    <aside className="memo-margin" aria-label="Căn cứ quy chế">
      <p className="margin-title">Căn cứ quy chế</p>
      {[...byArticle].map(([id, quotes]) => (
        <figure key={id} className="note">
          <figcaption>
            Điều {Number(id.slice(1))}
            {articles?.[id] && <span>{articles[id].title.replace(/^Điều \d+\.\s*/, '')}</span>}
          </figcaption>
          {quotes.map((q) => (
            <blockquote key={q}>{q}</blockquote>
          ))}
        </figure>
      ))}
      {byArticle.size === 0 && <p className="muted">Không có trích dẫn hợp lệ.</p>}
    </aside>
  )
}

export function LevelTag({ level }: { level: string }) {
  const cls = level === 'Cảnh báo cao' ? 'tag tag-high' : level === 'Cần review' ? 'tag tag-review' : 'tag'
  return <span className={cls}>{level}</span>
}

const FINAL = new Set(['Chấp nhận', 'Đã duyệt', 'Từ chối'])
export function StatusText({ status }: { status: string }) {
  const cls = status === 'Từ chối' ? 'status status-rejected' : FINAL.has(status) ? 'status status-done' : 'status'
  return <span className={cls}>{status}</span>
}

export function RuleCodes({ codes, names }: { codes: string[]; names?: Record<string, string> }) {
  if (!codes.length) return null
  return (
    <span className="codes">
      {codes.map((c) => (
        <abbr key={c} title={names?.[c]}>
          {c}
        </abbr>
      ))}
    </span>
  )
}

export function ErrorNote({ error }: { error: unknown }) {
  const offline = error instanceof TypeError || !(error instanceof Error)       // fetch ném TypeError khi mất mạng
  const msg = offline ? 'Không kết nối được tới máy chủ' : error.message
  const hint =
    error instanceof ApiError && error.status === 503
      ? msg.startsWith('Hệ thống đang nạp')
        ? 'Thử lại sau ít giây.'
        : 'Dịch vụ AI chưa dùng được. Bạn vẫn xem được các kết quả đã lưu.'
      : offline
        ? 'Kiểm tra kết nối mạng rồi tải lại trang.'
        : null
  return (
    <div className="error" role="alert">
      <strong>{msg}</strong>
      {hint && <p>{hint}</p>}
    </div>
  )
}

export function Section({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  return (
    <section className="section">
      <header className="section-head">
        <h2>{title}</h2>
        {aside}
      </header>
      {children}
    </section>
  )
}

/** Lỗi khi hiển thị một trang chỉ làm hỏng trang đó (khung, menu vẫn dùng được); chuyển trang thì thử lại. */
export class PageErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null }
  static getDerivedStateFromError(error: Error) {
    return { error }
  }
  render() {
    if (!this.state.error) return this.props.children
    return (
      <div className="error" role="alert">
        <strong>Trang này gặp lỗi khi hiển thị: {this.state.error.message}</strong>
        <p>Chọn trang khác ở menu bên trái hoặc tải lại trang. Dữ liệu đã lưu không bị ảnh hưởng.</p>
      </div>
    )
  }
}
