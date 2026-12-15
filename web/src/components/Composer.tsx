import { useEffect, useRef, useState } from 'react'
import { SendIcon, StopIcon } from './Icons'

interface Props {
  sending: boolean
  onSend: (text: string) => void
  onSendImage?: (file: File, text: string) => void
  onStop: () => void
}

const MAX_MB = 5
const OK_TYPES = ['image/jpeg', 'image/png', 'image/webp']

export function Composer({ sending, onSend, onSendImage, onStop }: Props) {
  const [text, setText] = useState('')
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [tip, setTip] = useState('')
  const ref = useRef<HTMLTextAreaElement>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const el = ref.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 168)}px`
  }, [text])

  useEffect(() => {
    if (!sending) ref.current?.focus()
  }, [sending])

  useEffect(() => {
    if (!file) {
      setPreview('')
      return
    }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  const pick = (f: File | null) => {
    setTip('')
    if (!f) return
    if (!OK_TYPES.includes(f.type)) {
      setTip('只支持 jpg / png / webp')
      return
    }
    if (f.size > MAX_MB * 1024 * 1024) {
      setTip(`图片不能超过 ${MAX_MB} MB`)
      return
    }
    setFile(f)
  }

  const submit = () => {
    const t = text.trim()
    if (sending) return
    if (file && onSendImage) {
      onSendImage(file, t)
      setFile(null)
      setText('')
      return
    }
    if (!t) return
    onSend(t)
    setText('')
  }

  return (
    <div className="composer">
      {(preview || tip) && (
        <div className="composer-attach">
          {preview && (
            <div className="attach-chip">
              <img src={preview} alt="待发送图片" />
              <button type="button" onClick={() => setFile(null)} aria-label="移除图片">
                ×
              </button>
            </div>
          )}
          {tip && <span className="attach-tip">{tip}</span>}
        </div>
      )}
      <div className="composer-box">
        <input
          ref={fileRef}
          type="file"
          accept="image/jpeg,image/png,image/webp"
          hidden
          onChange={(e) => pick(e.target.files?.[0] ?? null)}
        />
        <button
          type="button"
          className="attach-btn"
          onClick={() => fileRef.current?.click()}
          title="发张图，我看看是什么菜"
          aria-label="上传图片"
        >
          <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8">
            <rect x="3" y="4" width="18" height="16" rx="3" />
            <circle cx="9" cy="10" r="1.6" />
            <path d="M4 17l5-4 4 3 3-2 4 3" strokeLinecap="round" strokeLinejoin="round" />
          </svg>
        </button>
        <textarea
          ref={ref}
          value={text}
          rows={1}
          maxLength={2000}
          placeholder={
            file ? '可以补一句要求，比如「两个人吃、少油」' : '问点什么，比如「红烧肉怎么做」「有鸡蛋和西红柿能做什么」'
          }
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault()
              submit()
            }
          }}
          aria-label="输入问题"
        />
        {sending ? (
          <button type="button" className="send-btn stop" onClick={onStop} aria-label="停止生成">
            <StopIcon />
          </button>
        ) : (
          <button
            type="button"
            className="send-btn"
            onClick={submit}
            disabled={!text.trim() && !file}
            aria-label="发送"
          >
            <SendIcon />
          </button>
        )}
      </div>
      <div className="composer-hint">
        <span>
          Enter 发送 · Shift + Enter 换行 · 可发图（jpg/png/webp，≤{MAX_MB}MB）
        </span>
        <span className={text.length > 1800 ? 'count warn' : 'count'}>{text.length}/2000</span>
      </div>
    </div>
  )
}